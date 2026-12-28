#include "cpu/cpu_kernels.h"
#include "runtime/kv_quant.h"
#include "smoothinfer/quant.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define SI_X86_64 1
#else
#define SI_X86_64 0
#endif

namespace si::cpu {

CpuFeatures detect_cpu_features() {
    CpuFeatures f{};
#if SI_X86_64 && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    f.has_avx2 = __builtin_cpu_supports("avx2") != 0;
    f.has_fma = __builtin_cpu_supports("fma") != 0;
    f.has_avx512f = __builtin_cpu_supports("avx512f") != 0;
    f.has_avx512_bf16 = __builtin_cpu_supports("avx512bf16") != 0;
    f.has_avx512_vnni = __builtin_cpu_supports("avx512vnni") != 0;
#if (defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 12) || (defined(__clang__) && __clang_major__ >= 12)
    f.has_avx_vnni = __builtin_cpu_supports("avxvnni") != 0;
#endif

    if (f.has_avx512f && f.has_fma) {
        f.simd = SimdLevel::Avx512F;
        f.arch_name = "x86_avx512";
    } else if (f.has_avx2 && f.has_fma) {
        f.simd = SimdLevel::Avx2Fma;
        f.arch_name = "x86_avx2";
    } else {
        f.simd = SimdLevel::Scalar;
        f.arch_name = "x86_scalar";
    }

    auto append = [&](const char* s) {
        if (!f.flags_summary.empty()) f.flags_summary += ",";
        f.flags_summary += s;
    };
    if (f.has_avx512f) append("avx512f");
    if (f.has_avx512_bf16) append("avx512_bf16");
    if (f.has_avx512_vnni) append("avx512_vnni");
    if (f.has_avx2) append("avx2");
    if (f.has_avx_vnni) append("avx_vnni");
    if (f.has_fma) append("fma");
    if (f.flags_summary.empty()) f.flags_summary = "scalar";
#else
    f.simd = SimdLevel::Scalar;
    f.arch_name = "generic_scalar";
    f.flags_summary = "scalar";
#endif
    return f;
}

namespace {

inline float dot_scalar(const float* a, const float* b, uint32_t n) noexcept {
    float acc = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

inline float sum_sq_scalar(const float* x, uint32_t n) noexcept {
    float acc = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        acc += x[i] * x[i];
    }
    return acc;
}

#if SI_X86_64
__attribute__((target("avx2,fma")))
inline float hsum256_ps(__m256 v) noexcept {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 sum = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum);
    __m128 sums = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

__attribute__((target("avx2,fma")))
float dot_avx2(const float* a, const float* b, uint32_t n) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float res = hsum256_ps(acc0);
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
}

__attribute__((target("avx512f,fma")))
float dot_avx512(const float* a, const float* b, uint32_t n) noexcept {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    uint32_t i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
    }
    acc0 = _mm512_add_ps(acc0, acc1);
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
    }
    float res = _mm512_reduce_add_ps(acc0);
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
}

__attribute__((target("avx2,fma")))
float sum_sq_avx2(const float* x, uint32_t n) noexcept {
    __m256 acc = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(v, v, acc);
    }
    float res = hsum256_ps(acc);
    for (; i < n; ++i) res += x[i] * x[i];
    return res;
}

__attribute__((target("avx512f,fma")))
float sum_sq_avx512(const float* x, uint32_t n) noexcept {
    __m512 acc = _mm512_setzero_ps();
    uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 v = _mm512_loadu_ps(x + i);
        acc = _mm512_fmadd_ps(v, v, acc);
    }
    float res = _mm512_reduce_add_ps(acc);
    for (; i < n; ++i) res += x[i] * x[i];
    return res;
}

__attribute__((target("avx2,fma")))
void scale_mul_avx2(const float* x, const float* w, float* y, float inv_rms, uint32_t n, bool add_one) noexcept {
    __m256 vs = _mm256_set1_ps(inv_rms);
    __m256 vone = _mm256_set1_ps(1.0f);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vw = _mm256_loadu_ps(w + i);
        if (add_one) vw = _mm256_add_ps(vw, vone);
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_mul_ps(vx, vs), vw));
    }
    for (; i < n; ++i) y[i] = x[i] * inv_rms * (add_one ? (1.0f + w[i]) : w[i]);
}

__attribute__((target("avx512f,fma")))
void scale_mul_avx512(const float* x, const float* w, float* y, float inv_rms, uint32_t n, bool add_one) noexcept {
    __m512 vs = _mm512_set1_ps(inv_rms);
    __m512 vone = _mm512_set1_ps(1.0f);
    uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 vx = _mm512_loadu_ps(x + i);
        __m512 vw = _mm512_loadu_ps(w + i);
        if (add_one) vw = _mm512_add_ps(vw, vone);
        _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_mul_ps(vx, vs), vw));
    }
    for (; i < n; ++i) y[i] = x[i] * inv_rms * (add_one ? (1.0f + w[i]) : w[i]);
}

__attribute__((target("avx2,fma")))
void add_avx2(const float* a, const float* b, float* y, uint32_t n) noexcept {
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    for (; i < n; ++i) y[i] = a[i] + b[i];
}

__attribute__((target("avx512f,fma")))
void add_avx512(const float* a, const float* b, float* y, uint32_t n) noexcept {
    uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(y + i, _mm512_add_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)));
    }
    for (; i < n; ++i) y[i] = a[i] + b[i];
}

__attribute__((target("avx512f,fma")))
void gemm_notrans_row_avx512(const float* a_row, const float* b, float* c_row,
                             uint32_t N, uint32_t K, float alpha, float beta) noexcept {
    if (beta == 0.0f) {
        std::fill_n(c_row, N, 0.0f);
    } else if (beta != 1.0f) {
        for (uint32_t j = 0; j < N; ++j) c_row[j] *= beta;
    }
    for (uint32_t k = 0; k < K; ++k) {
        const float aik = alpha * a_row[k];
        const float* bk = b + static_cast<std::size_t>(k) * N;
        __m512 va = _mm512_set1_ps(aik);
        uint32_t j = 0;
        for (; j + 16 <= N; j += 16) {
            __m512 vc = _mm512_loadu_ps(c_row + j);
            __m512 vb = _mm512_loadu_ps(bk + j);
            _mm512_storeu_ps(c_row + j, _mm512_fmadd_ps(va, vb, vc));
        }
        for (; j < N; ++j) c_row[j] += aik * bk[j];
    }
}

__attribute__((target("avx2,fma")))
void gemm_notrans_row_avx2(const float* a_row, const float* b, float* c_row,
                           uint32_t N, uint32_t K, float alpha, float beta) noexcept {
    if (beta == 0.0f) {
        std::fill_n(c_row, N, 0.0f);
    } else if (beta != 1.0f) {
        for (uint32_t j = 0; j < N; ++j) c_row[j] *= beta;
    }
    for (uint32_t k = 0; k < K; ++k) {
        const float aik = alpha * a_row[k];
        const float* bk = b + static_cast<std::size_t>(k) * N;
        __m256 va = _mm256_set1_ps(aik);
        uint32_t j = 0;
        for (; j + 8 <= N; j += 8) {
            __m256 vc = _mm256_loadu_ps(c_row + j);
            __m256 vb = _mm256_loadu_ps(bk + j);
            _mm256_storeu_ps(c_row + j, _mm256_fmadd_ps(va, vb, vc));
        }
        for (; j < N; ++j) c_row[j] += aik * bk[j];
    }
}
#endif

#if SI_X86_64
__attribute__((target("avx2,fma")))
void dot_x4_avx2(const float* a, const float* b0, const float* b1,
                 const float* b2, const float* b3, uint32_t n, float out[4]) noexcept {
    __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
    __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        const __m256 va = _mm256_loadu_ps(a + i);
        c0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b0 + i), c0);
        c1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b1 + i), c1);
        c2 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b2 + i), c2);
        c3 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b3 + i), c3);
    }
    out[0] = hsum256_ps(c0); out[1] = hsum256_ps(c1);
    out[2] = hsum256_ps(c2); out[3] = hsum256_ps(c3);
    for (; i < n; ++i) {
        const float ai = a[i];
        out[0] += ai * b0[i]; out[1] += ai * b1[i];
        out[2] += ai * b2[i]; out[3] += ai * b3[i];
    }
}

__attribute__((target("avx512f,fma")))
void dot_x4_avx512(const float* a, const float* b0, const float* b1,
                   const float* b2, const float* b3, uint32_t n, float out[4]) noexcept {
    __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps();
    __m512 c2 = _mm512_setzero_ps(), c3 = _mm512_setzero_ps();
    uint32_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        const __m512 va = _mm512_loadu_ps(a + i);
        c0 = _mm512_fmadd_ps(va, _mm512_loadu_ps(b0 + i), c0);
        c1 = _mm512_fmadd_ps(va, _mm512_loadu_ps(b1 + i), c1);
        c2 = _mm512_fmadd_ps(va, _mm512_loadu_ps(b2 + i), c2);
        c3 = _mm512_fmadd_ps(va, _mm512_loadu_ps(b3 + i), c3);
    }
    out[0] = _mm512_reduce_add_ps(c0); out[1] = _mm512_reduce_add_ps(c1);
    out[2] = _mm512_reduce_add_ps(c2); out[3] = _mm512_reduce_add_ps(c3);
    for (; i < n; ++i) {
        const float ai = a[i];
        out[0] += ai * b0[i]; out[1] += ai * b1[i];
        out[2] += ai * b2[i]; out[3] += ai * b3[i];
    }
}
#endif

inline float dispatch_dot(SimdLevel simd, const float* a, const float* b, uint32_t n) noexcept {
#if SI_X86_64
    if (simd == SimdLevel::Avx512F) return dot_avx512(a, b, n);
    if (simd == SimdLevel::Avx2Fma) return dot_avx2(a, b, n);
#else
    (void)simd;
#endif
    return dot_scalar(a, b, n);
}

inline void dispatch_dot_x4(SimdLevel simd, const float* a, const float* b0,
                            const float* b1, const float* b2, const float* b3,
                            uint32_t n, float out[4]) noexcept {
#if SI_X86_64
    if (simd == SimdLevel::Avx512F) { dot_x4_avx512(a, b0, b1, b2, b3, n, out); return; }
    if (simd == SimdLevel::Avx2Fma) { dot_x4_avx2(a, b0, b1, b2, b3, n, out); return; }
#else
    (void)simd;
#endif
    out[0] = dot_scalar(a, b0, n); out[1] = dot_scalar(a, b1, n);
    out[2] = dot_scalar(a, b2, n); out[3] = dot_scalar(a, b3, n);
}

} // namespace

void gemm_f32(ThreadPool& pool, SimdLevel simd,
              const float* a, const float* b, float* c, const GemmParams& p) {
    if (p.M == 0 || p.N == 0 || p.K == 0) return;

    if (p.trans_b) {
        // C[i, j] = alpha * dot(A[i, :], B[j, :]) + beta * C[i, j]
        // Uses 4-row SIMD dot_x4 (4x fewer A loads) and parallelizes across (M, N-tiles) for small M!
        const std::size_t out_ldc = (p.ldc > 0u) ? p.ldc : p.N;
        const std::size_t K_sz = p.K;
        auto run_n_range = [&](const float* ai, float* ci, uint32_t j0, uint32_t j1) {
            uint32_t j = j0;
            for (; j + 4u <= j1; j += 4u) {
                const float* b0 = b + static_cast<std::size_t>(j) * K_sz;
                float d4[4];
                dispatch_dot_x4(simd, ai, b0, b0 + K_sz, b0 + 2u * K_sz, b0 + 3u * K_sz, p.K, d4);
                if (p.beta == 0.0f) {
                    ci[j + 0u] = p.alpha * d4[0]; ci[j + 1u] = p.alpha * d4[1];
                    ci[j + 2u] = p.alpha * d4[2]; ci[j + 3u] = p.alpha * d4[3];
                } else {
                    ci[j + 0u] = p.alpha * d4[0] + p.beta * ci[j + 0u];
                    ci[j + 1u] = p.alpha * d4[1] + p.beta * ci[j + 1u];
                    ci[j + 2u] = p.alpha * d4[2] + p.beta * ci[j + 2u];
                    ci[j + 3u] = p.alpha * d4[3] + p.beta * ci[j + 3u];
                }
            }
            for (; j < j1; ++j) {
                const float prod = p.alpha * dispatch_dot(simd, ai, b + static_cast<std::size_t>(j) * K_sz, p.K);
                ci[j] = (p.beta == 0.0f) ? prod : (prod + p.beta * ci[j]);
            }
        };
        if (p.M < 16u && p.N >= 32u) {
            const uint32_t tile_n = (p.N <= 128u) ? 4u : 16u;
            const std::size_t n_tiles = (p.N + tile_n - 1u) / tile_n;
            pool.parallel_for_capped(static_cast<std::size_t>(p.M) * n_tiles, p.max_threads,
                                     [&](std::size_t tb, std::size_t te) {
                for (std::size_t task = tb; task < te; ++task) {
                    const std::size_t i = task / n_tiles;
                    const uint32_t j0 = static_cast<uint32_t>((task % n_tiles) * tile_n);
                    const uint32_t j1 = std::min<uint32_t>(p.N, j0 + tile_n);
                    run_n_range(a + i * K_sz, c + i * out_ldc + p.c_col_offset, j0, j1);
                }
            });
        } else {
            pool.parallel_for_capped(p.M, p.max_threads, [&](std::size_t m_begin, std::size_t m_end) {
                for (std::size_t i = m_begin; i < m_end; ++i) {
                    run_n_range(a + i * K_sz, c + i * out_ldc + p.c_col_offset, 0u, p.N);
                }
            });
        }
    } else {
        // C[i, j] = alpha * sum_k A[i, k] * B[k, j] + beta * C[i, j]
        pool.parallel_for(p.M, [&](std::size_t m_begin, std::size_t m_end) {
            for (std::size_t i = m_begin; i < m_end; ++i) {
                const float* ai = a + i * p.K;
                float* ci = c + i * p.N;
#if SI_X86_64
                if (simd == SimdLevel::Avx512F) {
                    gemm_notrans_row_avx512(ai, b, ci, p.N, p.K, p.alpha, p.beta);
                    continue;
                }
                if (simd == SimdLevel::Avx2Fma) {
                    gemm_notrans_row_avx2(ai, b, ci, p.N, p.K, p.alpha, p.beta);
                    continue;
                }
#endif
                if (p.beta == 0.0f) {
                    std::fill_n(ci, p.N, 0.0f);
                } else if (p.beta != 1.0f) {
                    for (uint32_t j = 0; j < p.N; ++j) ci[j] *= p.beta;
                }
                for (uint32_t k = 0; k < p.K; ++k) {
                    const float aik = p.alpha * ai[k];
                    const float* bk = b + static_cast<std::size_t>(k) * p.N;
                    for (uint32_t j = 0; j < p.N; ++j) ci[j] += aik * bk[j];
                }
            }
        });
    }
}

static inline void rmsnorm_row_f32(SimdLevel simd, const float* xr, const float* wr,
                                   float* yr, uint32_t cols, float eps, bool add_one) noexcept {
    float ss = 0.0f;
#if SI_X86_64
    if (simd == SimdLevel::Avx512F)      ss = sum_sq_avx512(xr, cols);
    else if (simd == SimdLevel::Avx2Fma) ss = sum_sq_avx2(xr, cols);
    else                                 ss = sum_sq_scalar(xr, cols);
#else
    (void)simd;
    ss = sum_sq_scalar(xr, cols);
#endif
    const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(cols) + eps);
#if SI_X86_64
    if (simd == SimdLevel::Avx512F) {
        scale_mul_avx512(xr, wr, yr, inv_rms, cols, add_one);
        return;
    }
    if (simd == SimdLevel::Avx2Fma) {
        scale_mul_avx2(xr, wr, yr, inv_rms, cols, add_one);
        return;
    }
#endif
    for (uint32_t c = 0; c < cols; ++c) {
        yr[c] = xr[c] * inv_rms * (add_one ? (1.0f + wr[c]) : wr[c]);
    }
}

void rmsnorm_f32(ThreadPool& pool, SimdLevel simd,
                 const float* x, const float* w, float* y, const RmsNormParams& p) {
    if (p.rows == 0 || p.cols == 0) return;
    pool.parallel_for(p.rows, [&](std::size_t r_begin, std::size_t r_end) {
        for (std::size_t r = r_begin; r < r_end; ++r) {
            rmsnorm_row_f32(simd, x + r * p.cols, w, y + r * p.cols, p.cols, p.eps, p.add_one);
        }
    });
}

#if SI_X86_64
__attribute__((target("avx2,fma")))
static float add_sum_sq_avx2(const float* a, const float* b, float* h, uint32_t n) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 v0 = _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        const __m256 v1 = _mm256_add_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        _mm256_storeu_ps(h + i, v0);
        _mm256_storeu_ps(h + i + 8, v1);
        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
        acc1 = _mm256_fmadd_ps(v1, v1, acc1);
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        _mm256_storeu_ps(h + i, v);
        acc = _mm256_fmadd_ps(v, v, acc);
    }
    const __m128 hi = _mm256_extractf128_ps(acc, 1);
    const __m128 lo = _mm256_castps256_ps128(acc);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
    float res = _mm_cvtss_f32(sum);
    for (; i < n; ++i) {
        const float v = a[i] + b[i];
        h[i] = v;
        res += v * v;
    }
    return res;
}

__attribute__((target("avx512f")))
static float add_sum_sq_avx512(const float* a, const float* b, float* h, uint32_t n) noexcept {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    uint32_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m512 v0 = _mm512_add_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        const __m512 v1 = _mm512_add_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16));
        _mm512_storeu_ps(h + i, v0);
        _mm512_storeu_ps(h + i + 16, v1);
        acc0 = _mm512_fmadd_ps(v0, v0, acc0);
        acc1 = _mm512_fmadd_ps(v1, v1, acc1);
    }
    __m512 acc = _mm512_add_ps(acc0, acc1);
    for (; i + 16 <= n; i += 16) {
        const __m512 v = _mm512_add_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        _mm512_storeu_ps(h + i, v);
        acc = _mm512_fmadd_ps(v, v, acc);
    }
    float res = _mm512_reduce_add_ps(acc);
    for (; i < n; ++i) {
        const float v = a[i] + b[i];
        h[i] = v;
        res += v * v;
    }
    return res;
}
#endif

void add_rmsnorm_f32(ThreadPool& pool, SimdLevel simd,
                     const float* a, const float* b, const float* w,
                     float* h_out, float* y, const RmsNormParams& p) {
    if (p.rows == 0 || p.cols == 0) return;
    const float inv_cols = 1.0f / static_cast<float>(p.cols);
    pool.parallel_for(p.rows, [&](std::size_t r_begin, std::size_t r_end) {
        for (std::size_t r = r_begin; r < r_end; ++r) {
            const float* ar = a + r * p.cols;
            const float* br = b + r * p.cols;
            float* hr = h_out + r * p.cols;
            float* yr = y + r * p.cols;
            float ss = 0.0f;
#if SI_X86_64
            if (simd == SimdLevel::Avx512F) {
                ss = add_sum_sq_avx512(ar, br, hr, p.cols);
            } else if (simd == SimdLevel::Avx2Fma) {
                ss = add_sum_sq_avx2(ar, br, hr, p.cols);
            } else {
                for (uint32_t c = 0; c < p.cols; ++c) {
                    const float v = ar[c] + br[c];
                    hr[c] = v;
                    ss += v * v;
                }
            }
            const float inv = 1.0f / std::sqrt(ss * inv_cols + p.eps);
            if (simd == SimdLevel::Avx512F) {
                scale_mul_avx512(hr, w, yr, inv, p.cols, p.add_one);
            } else if (simd == SimdLevel::Avx2Fma) {
                scale_mul_avx2(hr, w, yr, inv, p.cols, p.add_one);
            } else {
                for (uint32_t c = 0; c < p.cols; ++c) {
                    yr[c] = hr[c] * inv * (p.add_one ? (1.0f + w[c]) : w[c]);
                }
            }
#else
            for (uint32_t c = 0; c < p.cols; ++c) {
                const float v = ar[c] + br[c];
                hr[c] = v;
                ss += v * v;
            }
            const float inv = 1.0f / std::sqrt(ss * inv_cols + p.eps);
            for (uint32_t c = 0; c < p.cols; ++c) {
                yr[c] = hr[c] * inv * (p.add_one ? (1.0f + w[c]) : w[c]);
            }
#endif
        }
    });
}

#if SI_X86_64
__attribute__((target("avx2,fma")))
static void rope_neox_avx2(const float* x0, const float* x1, float* y0, float* y1,
                           const float* cs, const float* sn, uint32_t half) noexcept {
    uint32_t i = 0;
    for (; i + 8u <= half; i += 8u) {
        const __m256 a = _mm256_loadu_ps(x0 + i);
        const __m256 b = _mm256_loadu_ps(x1 + i);
        const __m256 c = _mm256_loadu_ps(cs + i);
        const __m256 s = _mm256_loadu_ps(sn + i);
        _mm256_storeu_ps(y0 + i, _mm256_fmsub_ps(a, c, _mm256_mul_ps(b, s)));
        _mm256_storeu_ps(y1 + i, _mm256_fmadd_ps(a, s, _mm256_mul_ps(b, c)));
    }
    for (; i < half; ++i) {
        const float a = x0[i], b = x1[i], c = cs[i], s = sn[i];
        y0[i] = a * c - b * s;
        y1[i] = a * s + b * c;
    }
}

__attribute__((target("avx512f,fma")))
static void rope_neox_avx512(const float* x0, const float* x1, float* y0, float* y1,
                             const float* cs, const float* sn, uint32_t half) noexcept {
    uint32_t i = 0;
    for (; i + 16u <= half; i += 16u) {
        const __m512 a = _mm512_loadu_ps(x0 + i);
        const __m512 b = _mm512_loadu_ps(x1 + i);
        const __m512 c = _mm512_loadu_ps(cs + i);
        const __m512 s = _mm512_loadu_ps(sn + i);
        _mm512_storeu_ps(y0 + i, _mm512_fmsub_ps(a, c, _mm512_mul_ps(b, s)));
        _mm512_storeu_ps(y1 + i, _mm512_fmadd_ps(a, s, _mm512_mul_ps(b, c)));
    }
    for (; i < half; ++i) {
        const float a = x0[i], b = x1[i], c = cs[i], s = sn[i];
        y0[i] = a * c - b * s;
        y1[i] = a * s + b * c;
    }
}
#endif

static inline void precompute_rope_tables(uint32_t tokens, uint32_t pos_offset, uint32_t half,
                                          uint32_t freq_denom, float theta,
                                          std::vector<float>& cos_tab, std::vector<float>& sin_tab) {
    const std::size_t n = static_cast<std::size_t>(tokens) * half;
    if (cos_tab.size() < n) cos_tab.resize(n);
    if (sin_tab.size() < n) sin_tab.resize(n);
    thread_local std::vector<float> inv_freq;
    if (inv_freq.size() < half) inv_freq.resize(half);
    const float inv_denom = -2.0f / static_cast<float>(freq_denom);
    for (uint32_t i = 0; i < half; ++i) {
        inv_freq[i] = std::pow(theta, inv_denom * static_cast<float>(i));
    }
    for (uint32_t t = 0; t < tokens; ++t) {
        const float pos = static_cast<float>(pos_offset + t);
        float* cp = cos_tab.data() + static_cast<std::size_t>(t) * half;
        float* sp = sin_tab.data() + static_cast<std::size_t>(t) * half;
        for (uint32_t i = 0; i < half; ++i) {
            const float ang = pos * inv_freq[i];
            cp[i] = std::cos(ang);
            sp[i] = std::sin(ang);
        }
    }
}

void rope_f32(ThreadPool& pool, SimdLevel simd,
              const float* x, float* y, const RopeParams& p) {
    if (p.tokens == 0 || p.n_heads == 0 || p.head_dim == 0) return;
    const uint32_t rot = (p.rope_dim > 0 && p.rope_dim <= p.head_dim) ? p.rope_dim : p.head_dim;
    const uint32_t half = rot / 2;
    const bool prop = p.rope_proportional && (rot < p.head_dim);
    const uint32_t freq_denom = prop ? p.head_dim : rot;
    const uint32_t pair_stride = (prop && p.neox_style) ? (p.head_dim / 2) : half;
    const std::size_t total_heads = static_cast<std::size_t>(p.tokens) * p.n_heads;

    thread_local std::vector<float> cos_tab, sin_tab;
    precompute_rope_tables(p.tokens, p.pos_offset, half, freq_denom, p.theta, cos_tab, sin_tab);
    const float* const cos_ptr = cos_tab.data();
    const float* const sin_ptr = sin_tab.data();

    pool.parallel_for(total_heads, [&](std::size_t h_begin, std::size_t h_end) {
        for (std::size_t idx = h_begin; idx < h_end; ++idx) {
            const uint32_t t = static_cast<uint32_t>(idx / p.n_heads);
            const float* cs = cos_ptr + static_cast<std::size_t>(t) * half;
            const float* sn = sin_ptr + static_cast<std::size_t>(t) * half;
            const float* xh = x + idx * p.head_dim;
            float* yh = y + idx * p.head_dim;

            if (p.neox_style) {
#if SI_X86_64
                if (simd == SimdLevel::Avx512F) {
                    rope_neox_avx512(xh, xh + pair_stride, yh, yh + pair_stride, cs, sn, half);
                } else if (simd == SimdLevel::Avx2Fma) {
                    rope_neox_avx2(xh, xh + pair_stride, yh, yh + pair_stride, cs, sn, half);
                } else
#else
                (void)simd;
#endif
                {
                    for (uint32_t i = 0; i < half; ++i) {
                        const float x0 = xh[i], x1 = xh[i + pair_stride];
                        yh[i] = x0 * cs[i] - x1 * sn[i];
                        yh[i + pair_stride] = x0 * sn[i] + x1 * cs[i];
                    }
                }
                if (prop && yh != xh) {
                    std::memcpy(yh + half, xh + half, static_cast<std::size_t>(pair_stride - half) * sizeof(float));
                    std::memcpy(yh + pair_stride + half, xh + pair_stride + half, static_cast<std::size_t>(p.head_dim - pair_stride - half) * sizeof(float));
                } else if (rot < p.head_dim && yh != xh) {
                    std::memcpy(yh + rot, xh + rot, static_cast<std::size_t>(p.head_dim - rot) * sizeof(float));
                }
            } else {
                for (uint32_t i = 0; i < half; ++i) {
                    const float x0 = xh[2 * i], x1 = xh[2 * i + 1];
                    yh[2 * i] = x0 * cs[i] - x1 * sn[i];
                    yh[2 * i + 1] = x0 * sn[i] + x1 * cs[i];
                }
                if (rot < p.head_dim && yh != xh) {
                    std::memcpy(yh + rot, xh + rot, static_cast<std::size_t>(p.head_dim - rot) * sizeof(float));
                }
            }
        }
    });
}

static inline float activate_gate_mul(float g, float u, bool gelu) noexcept {
    const float a = gelu
        ? (0.5f * g * (1.0f + std::tanh(0.7978845608028654f * (g + 0.044715f * g * g * g))))
        : (g / (1.0f + std::exp(-g)));
    return a * u;
}

#if SI_X86_64
__attribute__((target("avx2,fma")))
static inline __m256 fast_exp_avx2(__m256 x) noexcept {
    x = _mm256_max_ps(_mm256_set1_ps(-87.33654475f), _mm256_min_ps(x, _mm256_set1_ps(88.37626266f)));
    const __m256 kf = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_fmadd_ps(r, _mm256_set1_ps(1.9875691500e-4f), _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    const __m256i pow2k = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(kf), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(pow2k));
}

__attribute__((target("avx512f,fma")))
static inline __m512 fast_exp_avx512(__m512 x) noexcept {
    x = _mm512_max_ps(_mm512_set1_ps(-87.33654475f), _mm512_min_ps(x, _mm512_set1_ps(88.37626266f)));
    const __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)),
                                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(0.693359375f), x);
    r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 p = _mm512_fmadd_ps(r, _mm512_set1_ps(1.9875691500e-4f), _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    const __m512i pow2k = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(kf), _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(pow2k));
}

__attribute__((target("avx2,fma")))
static void silu_mul_chunk_avx2(const float* gate, const float* up, float* y, std::size_t n, bool gelu) noexcept {
    const __m256 one = _mm256_set1_ps(1.0f), neg1 = _mm256_set1_ps(-1.0f);
    const __m256 c_k = _mm256_set1_ps(-1.5957691216057308f), c_a = _mm256_set1_ps(0.044715f);
    const __m256 c_lo = _mm256_set1_ps(-20.0f), c_hi = _mm256_set1_ps(20.0f);
    std::size_t i = 0;
    if (gelu) {
        for (; i + 8u <= n; i += 8u) {
            const __m256 g = _mm256_loadu_ps(gate + i);
            const __m256 gc = _mm256_max_ps(c_lo, _mm256_min_ps(g, c_hi));
            const __m256 z = _mm256_mul_ps(_mm256_mul_ps(c_k, gc), _mm256_fmadd_ps(c_a, _mm256_mul_ps(gc, gc), one));
            const __m256 sig = _mm256_div_ps(g, _mm256_add_ps(one, fast_exp_avx2(z)));
            _mm256_storeu_ps(y + i, _mm256_mul_ps(sig, _mm256_loadu_ps(up + i)));
        }
    } else {
        for (; i + 8u <= n; i += 8u) {
            const __m256 g = _mm256_loadu_ps(gate + i);
            const __m256 sig = _mm256_div_ps(g, _mm256_add_ps(one, fast_exp_avx2(_mm256_mul_ps(g, neg1))));
            _mm256_storeu_ps(y + i, _mm256_mul_ps(sig, _mm256_loadu_ps(up + i)));
        }
    }
    for (; i < n; ++i) y[i] = activate_gate_mul(gate[i], up[i], gelu);
}

__attribute__((target("avx512f,fma")))
static void silu_mul_chunk_avx512(const float* gate, const float* up, float* y, std::size_t n, bool gelu) noexcept {
    const __m512 one = _mm512_set1_ps(1.0f), neg1 = _mm512_set1_ps(-1.0f);
    const __m512 c_k = _mm512_set1_ps(-1.5957691216057308f), c_a = _mm512_set1_ps(0.044715f);
    const __m512 c_lo = _mm512_set1_ps(-20.0f), c_hi = _mm512_set1_ps(20.0f);
    std::size_t i = 0;
    if (gelu) {
        for (; i + 16u <= n; i += 16u) {
            const __m512 g = _mm512_loadu_ps(gate + i);
            const __m512 gc = _mm512_max_ps(c_lo, _mm512_min_ps(g, c_hi));
            const __m512 z = _mm512_mul_ps(_mm512_mul_ps(c_k, gc), _mm512_fmadd_ps(c_a, _mm512_mul_ps(gc, gc), one));
            const __m512 sig = _mm512_div_ps(g, _mm512_add_ps(one, fast_exp_avx512(z)));
            _mm512_storeu_ps(y + i, _mm512_mul_ps(sig, _mm512_loadu_ps(up + i)));
        }
    } else {
        for (; i + 16u <= n; i += 16u) {
            const __m512 g = _mm512_loadu_ps(gate + i);
            const __m512 sig = _mm512_div_ps(g, _mm512_add_ps(one, fast_exp_avx512(_mm512_mul_ps(g, neg1))));
            _mm512_storeu_ps(y + i, _mm512_mul_ps(sig, _mm512_loadu_ps(up + i)));
        }
    }
    for (; i < n; ++i) y[i] = activate_gate_mul(gate[i], up[i], gelu);
}

__attribute__((target("avx2,fma")))
static void mul_scalar_avx2(float* y, float inv, uint32_t n) noexcept {
    const __m256 vi = _mm256_set1_ps(inv);
    uint32_t i = 0;
    for (; i + 8u <= n; i += 8u) _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(y + i), vi));
    for (; i < n; ++i) y[i] *= inv;
}

__attribute__((target("avx2,fma")))
static float exp_sum_sub_avx2(const float* x, float* y, uint32_t n, float max_v) noexcept {
    const __m256 vmax = _mm256_set1_ps(max_v);
    __m256 vsum = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        const __m256 e = fast_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(x + i), vmax));
        _mm256_storeu_ps(y + i, e);
        vsum = _mm256_add_ps(vsum, e);
    }
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    float sum = _mm_cvtss_f32(s);
    for (; i < n; ++i) { const float e = std::exp(x[i] - max_v); y[i] = e; sum += e; }
    return sum;
}

__attribute__((target("avx2,fma")))
static void softmax_row_avx2(const float* x, float* y, uint32_t n) noexcept {
    uint32_t i = 0;
    __m256 vm = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    for (; i + 8u <= n; i += 8u) vm = _mm256_max_ps(vm, _mm256_loadu_ps(x + i));
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(vm), _mm256_extractf128_ps(vm, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    float max_v = _mm_cvtss_f32(m);
    for (; i < n; ++i) if (x[i] > max_v) max_v = x[i];
    mul_scalar_avx2(y, 1.0f / exp_sum_sub_avx2(x, y, n, max_v), n);
}

__attribute__((target("avx512f,fma")))
static void mul_scalar_avx512(float* y, float inv, uint32_t n) noexcept {
    const __m512 vi = _mm512_set1_ps(inv);
    uint32_t i = 0;
    for (; i + 16u <= n; i += 16u) _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_loadu_ps(y + i), vi));
    for (; i < n; ++i) y[i] *= inv;
}

__attribute__((target("avx512f,fma")))
static float exp_sum_sub_avx512(const float* x, float* y, uint32_t n, float max_v) noexcept {
    const __m512 vmax = _mm512_set1_ps(max_v);
    __m512 vsum = _mm512_setzero_ps();
    uint32_t i = 0;
    for (; i + 16u <= n; i += 16u) {
        const __m512 e = fast_exp_avx512(_mm512_sub_ps(_mm512_loadu_ps(x + i), vmax));
        _mm512_storeu_ps(y + i, e);
        vsum = _mm512_add_ps(vsum, e);
    }
    float sum = _mm512_reduce_add_ps(vsum);
    for (; i < n; ++i) { const float e = std::exp(x[i] - max_v); y[i] = e; sum += e; }
    return sum;
}

__attribute__((target("avx512f,fma")))
static void softmax_row_avx512(const float* x, float* y, uint32_t n) noexcept {
    uint32_t i = 0;
    __m512 vm = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
    for (; i + 16u <= n; i += 16u) vm = _mm512_max_ps(vm, _mm512_loadu_ps(x + i));
    float max_v = _mm512_reduce_max_ps(vm);
    for (; i < n; ++i) if (x[i] > max_v) max_v = x[i];
    mul_scalar_avx512(y, 1.0f / exp_sum_sub_avx512(x, y, n, max_v), n);
}
#endif

void silu_mul_f32(ThreadPool& pool, SimdLevel simd,
                  const float* gate, const float* up, float* y, const SiluMulParams& p) {
    if (p.count == 0) return;
    pool.parallel_for(p.count, [&](std::size_t begin, std::size_t end) {
        const std::size_t len = end - begin;
#if SI_X86_64
        if (simd == SimdLevel::Avx512F)      { silu_mul_chunk_avx512(gate + begin, up + begin, y + begin, len, p.gelu); return; }
        if (simd == SimdLevel::Avx2Fma)      { silu_mul_chunk_avx2  (gate + begin, up + begin, y + begin, len, p.gelu); return; }
#else
        (void)simd;
#endif
        for (std::size_t i = begin; i < end; ++i) y[i] = activate_gate_mul(gate[i], up[i], p.gelu);
    });
}

void softmax_f32(ThreadPool& pool, SimdLevel simd,
                 const float* x, float* y, const SoftmaxParams& p) {
    if (p.rows == 0 || p.cols == 0) return;
    pool.parallel_for(p.rows, [&](std::size_t r_begin, std::size_t r_end) {
        for (std::size_t r = r_begin; r < r_end; ++r) {
            const float* xr = x + r * p.cols;
            float* yr = y + r * p.cols;
#if SI_X86_64
            if (simd == SimdLevel::Avx512F)      { softmax_row_avx512(xr, yr, p.cols); continue; }
            if (simd == SimdLevel::Avx2Fma)      { softmax_row_avx2  (xr, yr, p.cols); continue; }
#else
            (void)simd;
#endif
            float max_v = -std::numeric_limits<float>::infinity();
            for (uint32_t c = 0; c < p.cols; ++c) if (xr[c] > max_v) max_v = xr[c];
            float sum = 0.0f;
            for (uint32_t c = 0; c < p.cols; ++c) {
                const float e = std::exp(xr[c] - max_v);
                yr[c] = e;
                sum += e;
            }
            const float inv = 1.0f / sum;
            for (uint32_t c = 0; c < p.cols; ++c) yr[c] *= inv;
        }
    });
}

static inline float dispatch_exp_sum_inplace(SimdLevel simd, float* s, uint32_t n, float max_s) noexcept {
#if SI_X86_64
    if (simd == SimdLevel::Avx512F) return exp_sum_sub_avx512(s, s, n, max_s);
    if (simd == SimdLevel::Avx2Fma) return exp_sum_sub_avx2  (s, s, n, max_s);
#else
    (void)simd;
#endif
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; ++i) { const float e = std::exp(s[i] - max_s); s[i] = e; sum += e; }
    return sum;
}

#if SI_X86_64
__attribute__((target("avx512f,fma")))
static inline void axpy_f32_avx512(float* __restrict dst, const float* __restrict src,
                                   float w, uint32_t n) noexcept {
    const __m512 vw = _mm512_set1_ps(w);
    uint32_t d = 0;
    for (; d + 32 <= n; d += 32) {
        _mm512_storeu_ps(dst + d,      _mm512_fmadd_ps(vw, _mm512_loadu_ps(src + d),      _mm512_loadu_ps(dst + d)));
        _mm512_storeu_ps(dst + d + 16, _mm512_fmadd_ps(vw, _mm512_loadu_ps(src + d + 16), _mm512_loadu_ps(dst + d + 16)));
    }
    for (; d + 16 <= n; d += 16) {
        _mm512_storeu_ps(dst + d, _mm512_fmadd_ps(vw, _mm512_loadu_ps(src + d), _mm512_loadu_ps(dst + d)));
    }
    for (; d < n; ++d) dst[d] += w * src[d];
}

__attribute__((target("avx512f,fma")))
static inline float attention_scores_f32_avx512(const float* __restrict q,
                                                const uint8_t* __restrict k_bytes,
                                                std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                uint32_t min_kv, uint32_t max_kv, uint32_t hd,
                                                float scale, float softcap, float* __restrict scores) noexcept {
    float max_s = -std::numeric_limits<float>::infinity();
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* kp = k_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    uint32_t tk = min_kv;
    if (softcap <= 0.0f && (hd & 15u) == 0u) {
        for (; tk + 4 <= max_kv; tk += 4) {
            const float* k0 = reinterpret_cast<const float*>(kp);
            const float* k1 = reinterpret_cast<const float*>(kp + tok_step);
            const float* k2 = reinterpret_cast<const float*>(kp + tok_step * 2);
            const float* k3 = reinterpret_cast<const float*>(kp + tok_step * 3);
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            for (uint32_t d = 0; d < hd; d += 16) {
                const __m512 qv = _mm512_loadu_ps(q + d);
                a0 = _mm512_fmadd_ps(qv, _mm512_loadu_ps(k0 + d), a0);
                a1 = _mm512_fmadd_ps(qv, _mm512_loadu_ps(k1 + d), a1);
                a2 = _mm512_fmadd_ps(qv, _mm512_loadu_ps(k2 + d), a2);
                a3 = _mm512_fmadd_ps(qv, _mm512_loadu_ps(k3 + d), a3);
            }
            const float s0 = _mm512_reduce_add_ps(a0) * scale;
            const float s1 = _mm512_reduce_add_ps(a1) * scale;
            const float s2 = _mm512_reduce_add_ps(a2) * scale;
            const float s3 = _mm512_reduce_add_ps(a3) * scale;
            scores[tk + 0] = s0; scores[tk + 1] = s1;
            scores[tk + 2] = s2; scores[tk + 3] = s3;
            max_s = std::max(max_s, std::max(std::max(s0, s1), std::max(s2, s3)));
            kp += tok_step * 4;
        }
    }
    for (; tk < max_kv; ++tk) {
        const float* k0 = reinterpret_cast<const float*>(kp);
        __m512 a0 = _mm512_setzero_ps();
        uint32_t d = 0;
        for (; d + 16 <= hd; d += 16) {
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + d), _mm512_loadu_ps(k0 + d), a0);
        }
        float sum = _mm512_reduce_add_ps(a0);
        for (; d < hd; ++d) sum += q[d] * k0[d];
        float sc = sum * scale;
        if (softcap > 0.0f) sc = softcap * std::tanh(sc / softcap);
        scores[tk] = sc;
        if (sc > max_s) max_s = sc;
        kp += tok_step;
    }
    return max_s;
}

__attribute__((target("avx512f,fma")))
static inline void attention_accum_v_f32_avx512(float* __restrict o_vec,
                                                const float* __restrict scores, float inv,
                                                const uint8_t* __restrict v_bytes,
                                                std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                uint32_t min_kv, uint32_t max_kv, uint32_t hd) noexcept {
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    if (hd == 128u) {
        __m512 o0 = _mm512_setzero_ps(), o1 = _mm512_setzero_ps(), o2 = _mm512_setzero_ps(), o3 = _mm512_setzero_ps();
        __m512 o4 = _mm512_setzero_ps(), o5 = _mm512_setzero_ps(), o6 = _mm512_setzero_ps(), o7 = _mm512_setzero_ps();
        for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
            const __m512 vw = _mm512_set1_ps(scores[tk] * inv);
            const float* vf = reinterpret_cast<const float*>(vp);
            o0 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vf +   0), o0);
            o1 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vf +  16), o1);
            o2 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vf +  32), o2);
            o3 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vf +  48), o3);
            o4 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vf +  64), o4);
            o5 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vf +  80), o5);
            o6 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vf +  96), o6);
            o7 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vf + 112), o7);
            vp += tok_step;
        }
        _mm512_storeu_ps(o_vec +   0, o0); _mm512_storeu_ps(o_vec +  16, o1);
        _mm512_storeu_ps(o_vec +  32, o2); _mm512_storeu_ps(o_vec +  48, o3);
        _mm512_storeu_ps(o_vec +  64, o4); _mm512_storeu_ps(o_vec +  80, o5);
        _mm512_storeu_ps(o_vec +  96, o6); _mm512_storeu_ps(o_vec + 112, o7);
        return;
    }
    std::fill_n(o_vec, hd, 0.0f);
    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        axpy_f32_avx512(o_vec, reinterpret_cast<const float*>(vp), scores[tk] * inv, hd);
        vp += tok_step;
    }
}

__attribute__((target("avx512f,fma,f16c")))
static inline float attention_scores_f16_avx512(const float* __restrict q,
                                                const uint8_t* __restrict k_bytes,
                                                std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                uint32_t min_kv, uint32_t max_kv, uint32_t hd,
                                                float scale, float softcap, float* __restrict scores) noexcept {
    float max_s = -std::numeric_limits<float>::infinity();
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* kp = k_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    uint32_t tk = min_kv;
    if (softcap <= 0.0f && (hd & 15u) == 0u) {
        for (; tk + 4 <= max_kv; tk += 4) {
            const uint16_t* k0 = reinterpret_cast<const uint16_t*>(kp);
            const uint16_t* k1 = reinterpret_cast<const uint16_t*>(kp + tok_step);
            const uint16_t* k2 = reinterpret_cast<const uint16_t*>(kp + tok_step * 2);
            const uint16_t* k3 = reinterpret_cast<const uint16_t*>(kp + tok_step * 3);
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            for (uint32_t d = 0; d < hd; d += 16) {
                const __m512 qv = _mm512_loadu_ps(q + d);
                a0 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k0 + d))), a0);
                a1 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k1 + d))), a1);
                a2 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k2 + d))), a2);
                a3 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k3 + d))), a3);
            }
            const float s0 = _mm512_reduce_add_ps(a0) * scale;
            const float s1 = _mm512_reduce_add_ps(a1) * scale;
            const float s2 = _mm512_reduce_add_ps(a2) * scale;
            const float s3 = _mm512_reduce_add_ps(a3) * scale;
            scores[tk + 0] = s0; scores[tk + 1] = s1;
            scores[tk + 2] = s2; scores[tk + 3] = s3;
            max_s = std::max(max_s, std::max(std::max(s0, s1), std::max(s2, s3)));
            kp += tok_step * 4;
        }
    }
    for (; tk < max_kv; ++tk) {
        const uint16_t* k0 = reinterpret_cast<const uint16_t*>(kp);
        __m512 a0 = _mm512_setzero_ps();
        uint32_t d = 0;
        for (; d + 16 <= hd; d += 16) {
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + d),
                                 _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k0 + d))), a0);
        }
        float sum = _mm512_reduce_add_ps(a0);
        for (; d < hd; ++d) sum += q[d] * _cvtsh_ss(k0[d]);
        float sc = sum * scale;
        if (softcap > 0.0f) sc = softcap * std::tanh(sc / softcap);
        scores[tk] = sc;
        if (sc > max_s) max_s = sc;
        kp += tok_step;
    }
    return max_s;
}

__attribute__((target("avx512f,fma,f16c")))
static inline void attention_accum_v_f16_avx512(float* __restrict o_vec,
                                                const float* __restrict scores, float inv,
                                                const uint8_t* __restrict v_bytes,
                                                std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                uint32_t min_kv, uint32_t max_kv, uint32_t hd) noexcept {
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    if (hd == 128u) {
        __m512 o0 = _mm512_setzero_ps(), o1 = _mm512_setzero_ps(), o2 = _mm512_setzero_ps(), o3 = _mm512_setzero_ps();
        __m512 o4 = _mm512_setzero_ps(), o5 = _mm512_setzero_ps(), o6 = _mm512_setzero_ps(), o7 = _mm512_setzero_ps();
        for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
            const __m512 vw = _mm512_set1_ps(scores[tk] * inv);
            const auto* vh = reinterpret_cast<const uint16_t*>(vp);
            o0 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vh +   0))), o0);
            o1 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vh +  16))), o1);
            o2 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vh +  32))), o2);
            o3 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vh +  48))), o3);
            o4 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vh +  64))), o4);
            o5 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vh +  80))), o5);
            o6 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vh +  96))), o6);
            o7 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vh + 112))), o7);
            vp += tok_step;
        }
        _mm512_storeu_ps(o_vec +   0, o0); _mm512_storeu_ps(o_vec +  16, o1);
        _mm512_storeu_ps(o_vec +  32, o2); _mm512_storeu_ps(o_vec +  48, o3);
        _mm512_storeu_ps(o_vec +  64, o4); _mm512_storeu_ps(o_vec +  80, o5);
        _mm512_storeu_ps(o_vec +  96, o6); _mm512_storeu_ps(o_vec + 112, o7);
        return;
    }
    std::fill_n(o_vec, hd, 0.0f);
    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        const float w = scores[tk] * inv;
        const __m512 vw = _mm512_set1_ps(w);
        const auto* vh = reinterpret_cast<const uint16_t*>(vp);
        uint32_t d = 0;
        for (; d + 16 <= hd; d += 16) {
            const __m512 fv = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vh + d)));
            _mm512_storeu_ps(o_vec + d, _mm512_fmadd_ps(vw, fv, _mm512_loadu_ps(o_vec + d)));
        }
        for (; d < hd; ++d) o_vec[d] += w * _cvtsh_ss(vh[d]);
        vp += tok_step;
    }
}


static inline float cpu_kv_fp8_e4m3_pos_to_f32(uint8_t u) noexcept {
    const uint32_t v = u & 0x7Fu;
    const uint32_t e = (v >> 3u) & 0x0Fu;
    const uint32_t m = v & 0x07u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 512.0f);
    const uint32_t bits = ((e + 120u) << 23u) | (m << 20u);
    float f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

__attribute__((target("avx512f,avx512bw,avx512vl,fma")))
static inline float attention_scores_nvfp4_avx512(const float* __restrict q,
                                                  const uint8_t* __restrict k_bytes,
                                                  std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                  uint32_t min_kv, uint32_t max_kv, uint32_t hd,
                                                  float scale, float softcap, float* __restrict scores) noexcept {
    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    const __m512 lut = _mm512_loadu_ps(kLut);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    const uint32_t n_blks = hd >> 4u;
    const uint32_t sc_bytes = ((n_blks + 3u) >> 2u) * 4u;
    float max_s = -std::numeric_limits<float>::infinity();
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* kp = k_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        float h_scale = 0.0f;
        std::memcpy(&h_scale, kp, sizeof(float));
        const uint8_t* sc_p = kp + 4u;
        const uint8_t* qs_p = kp + 4u + sc_bytes;
        __m512 acc = _mm512_setzero_ps();
        for (uint32_t b = 0; b < n_blks; ++b) {
            const __m512 vsc = _mm512_set1_ps(cpu_kv_fp8_e4m3_pos_to_f32(sc_p[b]));
            const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs_p + b * 8u));
            const __m128i nib16 = _mm_unpacklo_epi8(_mm_and_si128(raw8, m_lo),
                                                    _mm_and_si128(_mm_srli_epi16(raw8, 4), m_lo));
            const __m512 kv = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(nib16), lut), vsc);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(q + b * 16u), kv, acc);
        }
        float sc = _mm512_reduce_add_ps(acc) * (h_scale * scale);
        if (softcap > 0.0f) sc = softcap * std::tanh(sc / softcap);
        scores[tk] = sc;
        if (sc > max_s) max_s = sc;
        kp += tok_step;
    }
    return max_s;
}

__attribute__((target("avx512f,avx512bw,avx512vl,fma")))
static inline void attention_accum_v_nvfp4_avx512(float* __restrict o_vec,
                                                  const float* __restrict scores, float inv,
                                                  const uint8_t* __restrict v_bytes,
                                                  std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                  uint32_t min_kv, uint32_t max_kv, uint32_t hd) noexcept {
    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    const __m512 lut = _mm512_loadu_ps(kLut);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    const uint32_t n_blks = hd >> 4u;
    const uint32_t sc_bytes = ((n_blks + 3u) >> 2u) * 4u;
    std::fill_n(o_vec, hd, 0.0f);
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        float h_scale = 0.0f;
        std::memcpy(&h_scale, vp, sizeof(float));
        const float w_base = scores[tk] * inv * h_scale;
        const uint8_t* sc_p = vp + 4u;
        const uint8_t* qs_p = vp + 4u + sc_bytes;
        for (uint32_t b = 0; b < n_blks; ++b) {
            const __m512 vw = _mm512_set1_ps(w_base * cpu_kv_fp8_e4m3_pos_to_f32(sc_p[b]));
            const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs_p + b * 8u));
            const __m128i nib16 = _mm_unpacklo_epi8(_mm_and_si128(raw8, m_lo),
                                                    _mm_and_si128(_mm_srli_epi16(raw8, 4), m_lo));
            const __m512 vv = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(nib16), lut);
            _mm512_storeu_ps(o_vec + b * 16u, _mm512_fmadd_ps(vw, vv, _mm512_loadu_ps(o_vec + b * 16u)));
        }
        vp += tok_step;
    }
}

__attribute__((target("avx512f,avx512bw,fma")))
static inline float attention_scores_i8_avx512(const float* __restrict q,
                                               const uint8_t* __restrict k_bytes,
                                               std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                               uint32_t min_kv, uint32_t max_kv, uint32_t hd,
                                               float scale, float softcap, float* __restrict scores) noexcept {
    float max_s = -std::numeric_limits<float>::infinity();
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* kp = k_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        float k_scale = 0.0f;
        std::memcpy(&k_scale, kp, sizeof(float));
        const auto* qs = reinterpret_cast<const int8_t*>(kp + 4);
        __m512 a0 = _mm512_setzero_ps();
        uint32_t d = 0;
        for (; d + 16 <= hd; d += 16) {
            const __m512 kv = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + d))));
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + d), kv, a0);
        }
        float sum = _mm512_reduce_add_ps(a0);
        for (; d < hd; ++d) sum += q[d] * static_cast<float>(qs[d]);
        float sc = sum * (k_scale * scale);
        if (softcap > 0.0f) sc = softcap * std::tanh(sc / softcap);
        scores[tk] = sc;
        if (sc > max_s) max_s = sc;
        kp += tok_step;
    }
    return max_s;
}

__attribute__((target("avx512f,avx512bw,fma")))
static inline void attention_accum_v_i8_avx512(float* __restrict o_vec,
                                               const float* __restrict scores, float inv,
                                               const uint8_t* __restrict v_bytes,
                                               std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                               uint32_t min_kv, uint32_t max_kv, uint32_t hd) noexcept {
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    if (hd == 128u) {
        __m512 o0 = _mm512_setzero_ps(), o1 = _mm512_setzero_ps(), o2 = _mm512_setzero_ps(), o3 = _mm512_setzero_ps();
        __m512 o4 = _mm512_setzero_ps(), o5 = _mm512_setzero_ps(), o6 = _mm512_setzero_ps(), o7 = _mm512_setzero_ps();
        for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
            float v_scale = 0.0f;
            std::memcpy(&v_scale, vp, sizeof(float));
            const __m512 vw = _mm512_set1_ps(scores[tk] * inv * v_scale);
            const auto* qs = reinterpret_cast<const int8_t*>(vp + 4);
            o0 = _mm512_fmadd_ps(vw, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs +   0)))), o0);
            o1 = _mm512_fmadd_ps(vw, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs +  16)))), o1);
            o2 = _mm512_fmadd_ps(vw, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs +  32)))), o2);
            o3 = _mm512_fmadd_ps(vw, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs +  48)))), o3);
            o4 = _mm512_fmadd_ps(vw, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs +  64)))), o4);
            o5 = _mm512_fmadd_ps(vw, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs +  80)))), o5);
            o6 = _mm512_fmadd_ps(vw, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs +  96)))), o6);
            o7 = _mm512_fmadd_ps(vw, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 112)))), o7);
            vp += tok_step;
        }
        _mm512_storeu_ps(o_vec +   0, o0); _mm512_storeu_ps(o_vec +  16, o1);
        _mm512_storeu_ps(o_vec +  32, o2); _mm512_storeu_ps(o_vec +  48, o3);
        _mm512_storeu_ps(o_vec +  64, o4); _mm512_storeu_ps(o_vec +  80, o5);
        _mm512_storeu_ps(o_vec +  96, o6); _mm512_storeu_ps(o_vec + 112, o7);
        return;
    }
    std::fill_n(o_vec, hd, 0.0f);
    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        float v_scale = 0.0f;
        std::memcpy(&v_scale, vp, sizeof(float));
        const float w = scores[tk] * inv * v_scale;
        const __m512 vw = _mm512_set1_ps(w);
        const auto* qs = reinterpret_cast<const int8_t*>(vp + 4);
        uint32_t d = 0;
        for (; d + 16 <= hd; d += 16) {
            const __m512 fv = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + d))));
            _mm512_storeu_ps(o_vec + d, _mm512_fmadd_ps(vw, fv, _mm512_loadu_ps(o_vec + d)));
        }
        for (; d < hd; ++d) o_vec[d] += w * static_cast<float>(qs[d]);
        vp += tok_step;
    }
}

__attribute__((target("avx2,fma")))
static inline float hsum256_attn(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma")))
static inline void axpy_f32_avx2(float* __restrict y, const float* __restrict x, float a, uint32_t n) noexcept {
    const __m256 va = _mm256_set1_ps(a);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    }
    for (; i < n; ++i) y[i] += a * x[i];
}

__attribute__((target("avx2,fma")))
static inline float attention_scores_f32_avx2(const float* __restrict q_vec,
                                              const uint8_t* __restrict k_bytes,
                                              std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                              uint32_t min_kv, uint32_t max_kv, uint32_t hd,
                                              float scale, float softcap, float* __restrict scores) noexcept {
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* kp = k_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    float max_s = -std::numeric_limits<float>::infinity();
    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        const auto* kf = reinterpret_cast<const float*>(kp);
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        uint32_t d = 0;
        for (; d + 16 <= hd; d += 16) {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q_vec + d),     _mm256_loadu_ps(kf + d),     a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q_vec + d + 8), _mm256_loadu_ps(kf + d + 8), a1);
        }
        float sum = hsum256_attn(_mm256_add_ps(a0, a1));
        for (; d < hd; ++d) sum += q_vec[d] * kf[d];
        float sc = sum * scale;
        if (softcap > 0.0f) sc = softcap * std::tanh(sc / softcap);
        scores[tk] = sc;
        if (sc > max_s) max_s = sc;
        kp += tok_step;
    }
    return max_s;
}

__attribute__((target("avx2,fma")))
static inline void attention_accum_v_f32_avx2(float* __restrict o_vec,
                                              const float* __restrict scores, float inv,
                                              const uint8_t* __restrict v_bytes,
                                              std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                              uint32_t min_kv, uint32_t max_kv, uint32_t hd) noexcept {
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    std::fill_n(o_vec, hd, 0.0f);
    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        axpy_f32_avx2(o_vec, reinterpret_cast<const float*>(vp), scores[tk] * inv, hd);
        vp += tok_step;
    }
}

__attribute__((target("avx2,fma,f16c")))
static inline float attention_scores_f16_avx2(const float* __restrict q_vec,
                                              const uint8_t* __restrict k_bytes,
                                              std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                              uint32_t min_kv, uint32_t max_kv, uint32_t hd,
                                              float scale, float softcap, float* __restrict scores) noexcept {
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* kp = k_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    float max_s = -std::numeric_limits<float>::infinity();
    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        if (tk + 2 < max_kv) __builtin_prefetch(kp + 2 * tok_step, 0, 1);
        const auto* kh = reinterpret_cast<const uint16_t*>(kp);
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        uint32_t d = 0;
        for (; d + 16 <= hd; d += 16) {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q_vec + d),     _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kh + d))),     a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q_vec + d + 8), _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kh + d + 8))), a1);
        }
        float sum = hsum256_attn(_mm256_add_ps(a0, a1));
        for (; d < hd; ++d) sum += q_vec[d] * f16_to_f32(kh[d]);
        float sc = sum * scale;
        if (softcap > 0.0f) sc = softcap * std::tanh(sc / softcap);
        scores[tk] = sc;
        if (sc > max_s) max_s = sc;
        kp += tok_step;
    }
    return max_s;
}

__attribute__((target("avx2,fma,f16c")))
static inline void attention_accum_v_f16_avx2(float* __restrict o_vec,
                                              const float* __restrict scores, float inv,
                                              const uint8_t* __restrict v_bytes,
                                              std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                              uint32_t min_kv, uint32_t max_kv, uint32_t hd) noexcept {
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    std::fill_n(o_vec, hd, 0.0f);
    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        if (tk + 2 < max_kv) __builtin_prefetch(vp + 2 * tok_step, 0, 1);
        const float w = scores[tk] * inv;
        const __m256 vw = _mm256_set1_ps(w);
        const auto* vh = reinterpret_cast<const uint16_t*>(vp);
        uint32_t d = 0;
        for (; d + 16 <= hd; d += 16) {
            _mm256_storeu_ps(o_vec + d,     _mm256_fmadd_ps(vw, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(vh + d))),     _mm256_loadu_ps(o_vec + d)));
            _mm256_storeu_ps(o_vec + d + 8, _mm256_fmadd_ps(vw, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(vh + d + 8))), _mm256_loadu_ps(o_vec + d + 8)));
        }
        for (; d < hd; ++d) o_vec[d] += w * f16_to_f32(vh[d]);
        vp += tok_step;
    }
}

__attribute__((target("avx2,fma")))
static inline float attention_scores_i8_avx2(const float* __restrict q_vec,
                                             const uint8_t* __restrict k_bytes,
                                             std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                             uint32_t min_kv, uint32_t max_kv, uint32_t hd,
                                             float scale, float softcap, float* __restrict scores) noexcept {
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* kp = k_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    float max_s = -std::numeric_limits<float>::infinity();
    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        float k_scale = 0.0f;
        std::memcpy(&k_scale, kp, sizeof(float));
        const auto* qs = reinterpret_cast<const int8_t*>(kp + 4);
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        uint32_t d = 0;
        for (; d + 16 <= hd; d += 16) {
            const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + d));
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q_vec + d),     _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b16)), a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q_vec + d + 8), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b16, 8))), a1);
        }
        float sum = hsum256_attn(_mm256_add_ps(a0, a1));
        for (; d < hd; ++d) sum += q_vec[d] * static_cast<float>(qs[d]);
        float sc = sum * (k_scale * scale);
        if (softcap > 0.0f) sc = softcap * std::tanh(sc / softcap);
        scores[tk] = sc;
        if (sc > max_s) max_s = sc;
        kp += tok_step;
    }
    return max_s;
}

__attribute__((target("avx2,fma")))
static inline void attention_accum_v_i8_avx2(float* __restrict o_vec,
                                             const float* __restrict scores, float inv,
                                             const uint8_t* __restrict v_bytes,
                                             std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                             uint32_t min_kv, uint32_t max_kv, uint32_t hd) noexcept {
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    std::fill_n(o_vec, hd, 0.0f);
    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        float v_scale = 0.0f;
        std::memcpy(&v_scale, vp, sizeof(float));
        const float w = scores[tk] * inv * v_scale;
        const __m256 vw = _mm256_set1_ps(w);
        const auto* qs = reinterpret_cast<const int8_t*>(vp + 4);
        uint32_t d = 0;
        for (; d + 16 <= hd; d += 16) {
            const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + d));
            _mm256_storeu_ps(o_vec + d,     _mm256_fmadd_ps(vw, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b16)), _mm256_loadu_ps(o_vec + d)));
            _mm256_storeu_ps(o_vec + d + 8, _mm256_fmadd_ps(vw, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b16, 8))), _mm256_loadu_ps(o_vec + d + 8)));
        }
        for (; d < hd; ++d) o_vec[d] += w * static_cast<float>(qs[d]);
        vp += tok_step;
    }
}

__attribute__((target("avx2,fma")))
static inline float attention_scores_nvfp4_avx2(const float* __restrict q,
                                                const uint8_t* __restrict k_bytes,
                                                std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                uint32_t min_kv, uint32_t max_kv, uint32_t hd,
                                                float scale, float softcap, float* __restrict scores) noexcept {
    // 2x exact E2M1 values in int8 -> multiply scale by 0.5f for bit-exact FP4 decode in AVX2!
    const __m128i lut_i8 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    const uint32_t n_blks = hd >> 4u;
    const uint32_t sc_bytes = ((n_blks + 3u) >> 2u) * 4u;
    float max_s = -std::numeric_limits<float>::infinity();
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* kp = k_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        float h_scale = 0.0f;
        std::memcpy(&h_scale, kp, sizeof(float));
        const uint8_t* sc_p = kp + 4u;
        const uint8_t* qs_p = kp + 4u + sc_bytes;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (uint32_t b = 0; b < n_blks; ++b) {
            const __m256 vsc = _mm256_set1_ps(0.5f * cpu_kv_fp8_e4m3_pos_to_f32(sc_p[b]));
            const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs_p + b * 8u));
            const __m128i nib16 = _mm_unpacklo_epi8(_mm_and_si128(raw8, m_lo),
                                                    _mm_and_si128(_mm_srli_epi16(raw8, 4), m_lo));
            const __m128i v16 = _mm_shuffle_epi8(lut_i8, nib16);
            const __m256 k0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v16)), vsc);
            const __m256 k1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v16, 8))), vsc);
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + b * 16u + 0u), k0, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + b * 16u + 8u), k1, acc1);
        }
        float sc = hsum256_attn(_mm256_add_ps(acc0, acc1)) * (h_scale * scale);
        if (softcap > 0.0f) sc = softcap * std::tanh(sc / softcap);
        scores[tk] = sc;
        if (sc > max_s) max_s = sc;
        kp += tok_step;
    }
    return max_s;
}

__attribute__((target("avx2,fma")))
static inline void attention_accum_v_nvfp4_avx2(float* __restrict o_vec,
                                                const float* __restrict scores, float inv,
                                                const uint8_t* __restrict v_bytes,
                                                std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                uint32_t min_kv, uint32_t max_kv, uint32_t hd) noexcept {
    const __m128i lut_i8 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    const uint32_t n_blks = hd >> 4u;
    const uint32_t sc_bytes = ((n_blks + 3u) >> 2u) * 4u;
    std::fill_n(o_vec, hd, 0.0f);
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        float h_scale = 0.0f;
        std::memcpy(&h_scale, vp, sizeof(float));
        const float w_base = scores[tk] * inv * h_scale * 0.5f;
        const uint8_t* sc_p = vp + 4u;
        const uint8_t* qs_p = vp + 4u + sc_bytes;
        for (uint32_t b = 0; b < n_blks; ++b) {
            const __m256 vw = _mm256_set1_ps(w_base * cpu_kv_fp8_e4m3_pos_to_f32(sc_p[b]));
            const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs_p + b * 8u));
            const __m128i nib16 = _mm_unpacklo_epi8(_mm_and_si128(raw8, m_lo),
                                                    _mm_and_si128(_mm_srli_epi16(raw8, 4), m_lo));
            const __m128i v16 = _mm_shuffle_epi8(lut_i8, nib16);
            const __m256 v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v16));
            const __m256 v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v16, 8)));
            _mm256_storeu_ps(o_vec + b * 16u + 0u, _mm256_fmadd_ps(vw, v0, _mm256_loadu_ps(o_vec + b * 16u + 0u)));
            _mm256_storeu_ps(o_vec + b * 16u + 8u, _mm256_fmadd_ps(vw, v1, _mm256_loadu_ps(o_vec + b * 16u + 8u)));
        }
        vp += tok_step;
    }
}

#endif


void attention_f32(ThreadPool& pool, SimdLevel simd,
                   const float* q, const void* k, const void* v, float* out,
                   const AttentionParams& p) {
    if (p.seq_q == 0 || p.seq_kv == 0 || p.n_heads == 0 || p.n_kv_heads == 0 || p.head_dim == 0) {
        return;
    }
    const float scale = (p.scale > 0.0f) ? p.scale : (1.0f / std::sqrt(static_cast<float>(p.head_dim)));
    const uint32_t gqa_ratio = p.n_heads / p.n_kv_heads;
    const std::size_t total = static_cast<std::size_t>(p.seq_q) * p.n_heads;
    const std::size_t kv_stride = kv_head_stride_bytes(p.kv_dtype, p.head_dim);
    const auto* k_bytes = static_cast<const uint8_t*>(k);
    const auto* v_bytes = static_cast<const uint8_t*>(v);

    // Prefill / multi-Q / high-GQA fast path: dequantize each active (kv_h, tk) ONCE into a contiguous
    // [n_kv_heads, span, head_dim] FP32 staging cache (avoids seq_q * gqa_ratio redundant scalar KV decodes,
    // and keeps K/V 100% sequential in L2/L3 for AVX2/AVX-512 dot + FMA axpy!).
    const uint32_t max_kv_all = p.causal
        ? std::min<uint32_t>(p.seq_kv, p.pos_offset + p.seq_q)
        : p.seq_kv;
    const uint32_t q0_max = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + 1u) : p.seq_kv;
    const uint32_t min_kv_all = (p.sliding_window > 0u && q0_max > p.sliding_window)
        ? (q0_max - p.sliding_window)
        : 0u;
    const uint32_t span_all = (max_kv_all > min_kv_all) ? (max_kv_all - min_kv_all) : 0u;
    const std::size_t cache_elems = static_cast<std::size_t>(p.n_kv_heads) * span_all * p.head_dim;
    const bool has_direct_simd =
#if SI_X86_64
        ((simd == SimdLevel::Avx512F || simd == SimdLevel::Avx2Fma) &&
         (p.kv_dtype == KVDType::F32 || p.kv_dtype == KVDType::F16 || p.kv_dtype == KVDType::I8)) ||
        ((simd == SimdLevel::Avx512F || simd == SimdLevel::Avx2Fma) && p.kv_dtype == KVDType::NVFP4 && (p.head_dim & 15u) == 0u);
#else
        false;
#endif
    // Use pre-dequantized staging for multi-token prefill (seq_q >= 2) or non-SIMD quantized KV with GQA;
    // for single-token decode (seq_q == 1) with direct SIMD kernels (F32/F16/I8), stream KV directly in registers
    // to avoid per-layer staging writes/reads and 2x memory traffic.
    const bool use_predeq = (span_all > 0u) &&
                            (p.seq_q >= 2u || (!has_direct_simd && gqa_ratio >= 2u)) &&
                            (cache_elems <= (32ull << 20)); // <= 128 MiB per plane (typical 4-16 MiB)
    if (use_predeq) {
        const bool same_kv = (k == v);
        thread_local std::vector<float> k_cache;
        thread_local std::vector<float> v_cache;
        if (k_cache.size() < cache_elems) k_cache.resize(cache_elems);
        if (!same_kv && v_cache.size() < cache_elems) v_cache.resize(cache_elems);
        float* const kc_mut = k_cache.data();
        float* const vc_mut = same_kv ? nullptr : v_cache.data();
        const std::size_t total_kv_rows = static_cast<std::size_t>(p.n_kv_heads) * span_all;
        pool.parallel_for(total_kv_rows, [&](std::size_t kb, std::size_t ke) {
            for (std::size_t r = kb; r < ke; ++r) {
                const uint32_t kv_h = static_cast<uint32_t>(r / span_all);
                const uint32_t s_i  = static_cast<uint32_t>(r % span_all);
                const uint32_t tk   = min_kv_all + s_i;
                const std::size_t src_off = (static_cast<std::size_t>(tk) * p.n_kv_heads + kv_h) * kv_stride;
                const std::size_t dst_off = r * p.head_dim;
                if (p.kv_dtype == KVDType::F32) {
                    std::memcpy(kc_mut + dst_off, k_bytes + src_off, static_cast<std::size_t>(p.head_dim) * sizeof(float));
                    if (vc_mut) {
                        std::memcpy(vc_mut + dst_off, v_bytes + src_off, static_cast<std::size_t>(p.head_dim) * sizeof(float));
                    }
                } else {
                    kv_decode_head(p.kv_dtype, k_bytes + src_off, kc_mut + dst_off, p.head_dim, false);
                    if (vc_mut) {
                        kv_decode_head(p.kv_dtype, v_bytes + src_off, vc_mut + dst_off, p.head_dim, false);
                    }
                }
            }
        });
        const float* const kc_ptr = kc_mut;
        const float* const vc_ptr = same_kv ? kc_mut : vc_mut;
        const bool is_rot = kv_dtype_is_rotated(p.kv_dtype);
        pool.parallel_for(total, [&](std::size_t begin, std::size_t end) {
            thread_local std::vector<float> scores;
            thread_local std::vector<float> q_rot;
            if (scores.size() < span_all) scores.resize(span_all);
            if (is_rot && q_rot.size() < p.head_dim) q_rot.resize(p.head_dim);
            for (std::size_t idx = begin; idx < end; ++idx) {
                const uint32_t tq = static_cast<uint32_t>(idx / p.n_heads);
                const uint32_t h  = static_cast<uint32_t>(idx % p.n_heads);
                const uint32_t kv_h = h / gqa_ratio;
                const float* q_src = q + (static_cast<std::size_t>(tq) * p.n_heads + h) * p.head_dim;
                const float* q_vec = q_src;
                if (is_rot) {
                    std::memcpy(q_rot.data(), q_src, static_cast<std::size_t>(p.head_dim) * sizeof(float));
                    kv_fwht_rotate(q_rot.data(), p.head_dim);
                    q_vec = q_rot.data();
                }
                float* o_vec = out + (static_cast<std::size_t>(tq) * p.n_heads + h) * p.head_dim;
                const uint32_t max_kv = p.causal
                    ? std::min<uint32_t>(p.seq_kv, p.pos_offset + tq + 1u)
                    : p.seq_kv;
                const uint32_t min_kv = (p.sliding_window > 0u && max_kv > p.sliding_window)
                    ? (max_kv - p.sliding_window)
                    : 0u;
                if (max_kv <= min_kv) {
                    std::fill_n(o_vec, p.head_dim, 0.0f);
                    continue;
                }
                const uint32_t s_lo = min_kv - min_kv_all;
                const uint32_t s_hi = max_kv - min_kv_all;
                const float* kh_base = kc_ptr + static_cast<std::size_t>(kv_h) * span_all * p.head_dim;
                const float* vh_base = vc_ptr + static_cast<std::size_t>(kv_h) * span_all * p.head_dim;

                float max_s = -std::numeric_limits<float>::infinity();
                for (uint32_t si = s_lo; si < s_hi; ++si) {
                    float s = dispatch_dot(simd, q_vec, kh_base + static_cast<std::size_t>(si) * p.head_dim, p.head_dim) * scale;
                    if (p.logit_softcap > 0.0f) {
                        s = p.logit_softcap * std::tanh(s / p.logit_softcap);
                    }
                    scores[si] = s;
                    if (s > max_s) max_s = s;
                }
                const float sum_exp = dispatch_exp_sum_inplace(simd, scores.data() + s_lo, s_hi - s_lo, max_s);
                const float inv = 1.0f / sum_exp;
                std::fill_n(o_vec, p.head_dim, 0.0f);
                for (uint32_t si = s_lo; si < s_hi; ++si) {
                    const float w = scores[si] * inv;
                    const float* v_vec = vh_base + static_cast<std::size_t>(si) * p.head_dim;
#if SI_X86_64
                    if (simd == SimdLevel::Avx512F) {
                        axpy_f32_avx512(o_vec, v_vec, w, p.head_dim);
                    } else if (simd == SimdLevel::Avx2Fma) {
                        axpy_f32_avx2(o_vec, v_vec, w, p.head_dim);
                    } else
#endif
                    {
                        for (uint32_t d = 0; d < p.head_dim; ++d) o_vec[d] += w * v_vec[d];
                    }
                }
                if (is_rot) {
                    kv_fwht_unrotate(o_vec, p.head_dim);
                }
            }
        });
        return;
    }

    pool.parallel_for(total, [&](std::size_t begin, std::size_t end) {
        thread_local std::vector<float> scores;
        thread_local std::vector<float> q_rot;
        thread_local std::vector<float> kv_tmp;
        if (scores.size() < p.seq_kv) scores.resize(p.seq_kv);
        const bool is_rot = kv_dtype_is_rotated(p.kv_dtype);
        if (is_rot && q_rot.size() < p.head_dim) q_rot.resize(p.head_dim);
        if (p.kv_dtype != KVDType::F32 && kv_tmp.size() < p.head_dim) kv_tmp.resize(p.head_dim);

        for (std::size_t idx = begin; idx < end; ++idx) {
            const uint32_t tq = static_cast<uint32_t>(idx / p.n_heads);
            const uint32_t h = static_cast<uint32_t>(idx % p.n_heads);
            const uint32_t kv_h = h / gqa_ratio;

            const float* q_src = q + (static_cast<std::size_t>(tq) * p.n_heads + h) * p.head_dim;
            const float* q_vec = q_src;
            if (is_rot) {
                std::memcpy(q_rot.data(), q_src, static_cast<std::size_t>(p.head_dim) * sizeof(float));
                kv_fwht_rotate(q_rot.data(), p.head_dim);
                q_vec = q_rot.data();
            }
            float* o_vec = out + (static_cast<std::size_t>(tq) * p.n_heads + h) * p.head_dim;

            const uint32_t max_kv = p.causal
                ? std::min<uint32_t>(p.seq_kv, p.pos_offset + tq + 1)
                : p.seq_kv;
            const uint32_t min_kv = (p.sliding_window > 0 && max_kv > p.sliding_window)
                ? (max_kv - p.sliding_window)
                : 0u;

            if (max_kv <= min_kv) {
                std::fill_n(o_vec, p.head_dim, 0.0f);
                continue;
            }

            float max_s = -std::numeric_limits<float>::infinity();
#if SI_X86_64
            if (simd == SimdLevel::Avx512F && p.kv_dtype == KVDType::F32) {
                max_s = attention_scores_f32_avx512(q_vec, k_bytes, kv_stride, p.n_kv_heads, kv_h,
                                                    min_kv, max_kv, p.head_dim, scale, p.logit_softcap, scores.data());
            } else if (simd == SimdLevel::Avx512F && p.kv_dtype == KVDType::F16) {
                max_s = attention_scores_f16_avx512(q_vec, k_bytes, kv_stride, p.n_kv_heads, kv_h,
                                                    min_kv, max_kv, p.head_dim, scale, p.logit_softcap, scores.data());
            } else if (simd == SimdLevel::Avx512F && p.kv_dtype == KVDType::I8) {
                max_s = attention_scores_i8_avx512(q_vec, k_bytes, kv_stride, p.n_kv_heads, kv_h,
                                                   min_kv, max_kv, p.head_dim, scale, p.logit_softcap, scores.data());
            } else if (simd == SimdLevel::Avx512F && p.kv_dtype == KVDType::NVFP4 && (p.head_dim & 15u) == 0u) {
                max_s = attention_scores_nvfp4_avx512(q_vec, k_bytes, kv_stride, p.n_kv_heads, kv_h,
                                                      min_kv, max_kv, p.head_dim, scale, p.logit_softcap, scores.data());
            } else if (simd == SimdLevel::Avx2Fma && p.kv_dtype == KVDType::F32) {
                max_s = attention_scores_f32_avx2(q_vec, k_bytes, kv_stride, p.n_kv_heads, kv_h,
                                                  min_kv, max_kv, p.head_dim, scale, p.logit_softcap, scores.data());
            } else if (simd == SimdLevel::Avx2Fma && p.kv_dtype == KVDType::F16) {
                max_s = attention_scores_f16_avx2(q_vec, k_bytes, kv_stride, p.n_kv_heads, kv_h,
                                                  min_kv, max_kv, p.head_dim, scale, p.logit_softcap, scores.data());
            } else if (simd == SimdLevel::Avx2Fma && p.kv_dtype == KVDType::I8) {
                max_s = attention_scores_i8_avx2(q_vec, k_bytes, kv_stride, p.n_kv_heads, kv_h,
                                                 min_kv, max_kv, p.head_dim, scale, p.logit_softcap, scores.data());
            } else if (simd == SimdLevel::Avx2Fma && p.kv_dtype == KVDType::NVFP4 && (p.head_dim & 15u) == 0u) {
                max_s = attention_scores_nvfp4_avx2(q_vec, k_bytes, kv_stride, p.n_kv_heads, kv_h,
                                                    min_kv, max_kv, p.head_dim, scale, p.logit_softcap, scores.data());
            } else
#endif
            {
                for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
                    const uint8_t* kp = k_bytes + (static_cast<std::size_t>(tk) * p.n_kv_heads + kv_h) * kv_stride;
                    const float* k_vec = nullptr;
                    if (p.kv_dtype == KVDType::F32) {
                        k_vec = reinterpret_cast<const float*>(kp);
                    } else {
                        kv_decode_head(p.kv_dtype, kp, kv_tmp.data(), p.head_dim, false);
                        k_vec = kv_tmp.data();
                    }
                    float s = dispatch_dot(simd, q_vec, k_vec, p.head_dim) * scale;
                    if (p.logit_softcap > 0.0f) {
                        s = p.logit_softcap * std::tanh(s / p.logit_softcap);
                    }
                    scores[tk] = s;
                    if (s > max_s) max_s = s;
                }
            }

            const float sum_exp = dispatch_exp_sum_inplace(simd, scores.data() + min_kv, max_kv - min_kv, max_s);
            const float inv = 1.0f / sum_exp;

#if SI_X86_64
            if (simd == SimdLevel::Avx512F && p.kv_dtype == KVDType::F32) {
                attention_accum_v_f32_avx512(o_vec, scores.data(), inv, v_bytes, kv_stride,
                                             p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim);
            } else if (simd == SimdLevel::Avx512F && p.kv_dtype == KVDType::F16) {
                attention_accum_v_f16_avx512(o_vec, scores.data(), inv, v_bytes, kv_stride,
                                             p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim);
            } else if (simd == SimdLevel::Avx512F && p.kv_dtype == KVDType::I8) {
                attention_accum_v_i8_avx512(o_vec, scores.data(), inv, v_bytes, kv_stride,
                                            p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim);
            } else if (simd == SimdLevel::Avx512F && p.kv_dtype == KVDType::NVFP4 && (p.head_dim & 15u) == 0u) {
                attention_accum_v_nvfp4_avx512(o_vec, scores.data(), inv, v_bytes, kv_stride,
                                               p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim);
            } else if (simd == SimdLevel::Avx2Fma && p.kv_dtype == KVDType::F32) {
                attention_accum_v_f32_avx2(o_vec, scores.data(), inv, v_bytes, kv_stride,
                                           p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim);
            } else if (simd == SimdLevel::Avx2Fma && p.kv_dtype == KVDType::F16) {
                attention_accum_v_f16_avx2(o_vec, scores.data(), inv, v_bytes, kv_stride,
                                           p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim);
            } else if (simd == SimdLevel::Avx2Fma && p.kv_dtype == KVDType::I8) {
                attention_accum_v_i8_avx2(o_vec, scores.data(), inv, v_bytes, kv_stride,
                                          p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim);
            } else if (simd == SimdLevel::Avx2Fma && p.kv_dtype == KVDType::NVFP4 && (p.head_dim & 15u) == 0u) {
                attention_accum_v_nvfp4_avx2(o_vec, scores.data(), inv, v_bytes, kv_stride,
                                             p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim);
            } else
#endif
            {
                std::fill_n(o_vec, p.head_dim, 0.0f);
                for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
                    const float w = scores[tk] * inv;
                    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(tk) * p.n_kv_heads + kv_h) * kv_stride;
                    const float* v_vec = nullptr;
                    if (p.kv_dtype == KVDType::F32) {
                        v_vec = reinterpret_cast<const float*>(vp);
                    } else {
                        kv_decode_head(p.kv_dtype, vp, kv_tmp.data(), p.head_dim, false);
                        v_vec = kv_tmp.data();
                    }
#if SI_X86_64
                    if (simd == SimdLevel::Avx512F) {
                        axpy_f32_avx512(o_vec, v_vec, w, p.head_dim);
                    } else if (simd == SimdLevel::Avx2Fma) {
                        axpy_f32_avx2(o_vec, v_vec, w, p.head_dim);
                    } else
#endif
                    {
                        for (uint32_t d = 0; d < p.head_dim; ++d) {
                            o_vec[d] += w * v_vec[d];
                        }
                    }
                }
            }
            if (is_rot) {
                kv_fwht_unrotate(o_vec, p.head_dim);
            }
        }
    });
}

void qk_norm_rope_f32(ThreadPool& pool, SimdLevel simd,
                      float* q, float* k, const float* q_norm_w, const float* k_norm_w,
                      const QkNormRopeParams& p) {
    if (p.tokens == 0 || p.head_dim == 0) return;
    const uint32_t total_heads_per_tok = p.n_q_heads + p.n_kv_heads;
    const std::size_t total = static_cast<std::size_t>(p.tokens) * total_heads_per_tok;
    const uint32_t rot = (p.rope_dim > 0 && p.rope_dim <= p.head_dim) ? p.rope_dim : p.head_dim;
    const uint32_t half = rot >> 1;
    const bool prop = p.rope_proportional && (rot < p.head_dim);
    const uint32_t freq_denom = prop ? p.head_dim : rot;
    const uint32_t pair_stride = (prop && p.neox_style) ? (p.head_dim >> 1) : half;
    const float inv_hd = 1.0f / static_cast<float>(p.head_dim);

    const bool do_rope = (!p.skip_rope && p.theta > 0.0f);
    thread_local std::vector<float> cos_tab, sin_tab;
    if (do_rope) {
        precompute_rope_tables(p.tokens, p.pos_offset, half, freq_denom, p.theta, cos_tab, sin_tab);
    }
    const float* const cos_ptr = do_rope ? cos_tab.data() : nullptr;
    const float* const sin_ptr = do_rope ? sin_tab.data() : nullptr;

    pool.parallel_for(total, [&](std::size_t begin, std::size_t end) {
        for (std::size_t idx = begin; idx < end; ++idx) {
            const uint32_t tok = static_cast<uint32_t>(idx / total_heads_per_tok);
            const uint32_t hh = static_cast<uint32_t>(idx % total_heads_per_tok);
            const bool is_q = (hh < p.n_q_heads);
            float* vec = is_q
                ? (q + (static_cast<std::size_t>(tok) * p.n_q_heads + hh) * p.head_dim)
                : (k + (static_cast<std::size_t>(tok) * p.n_kv_heads + (hh - p.n_q_heads)) * p.head_dim);
            const float* nw = is_q ? q_norm_w : k_norm_w;

            if (nw || p.weightless_qk_norm) {
                float ss = 0.0f;
#if SI_X86_64
                if (simd == SimdLevel::Avx512F)      ss = sum_sq_avx512(vec, p.head_dim);
                else if (simd == SimdLevel::Avx2Fma) ss = sum_sq_avx2(vec, p.head_dim);
                else ss = sum_sq_scalar(vec, p.head_dim);
#else
                (void)simd;
                ss = sum_sq_scalar(vec, p.head_dim);
#endif
                const float inv_rms = 1.0f / std::sqrt(ss * inv_hd + p.eps);
                if (nw) {
#if SI_X86_64
                    if (simd == SimdLevel::Avx512F)      scale_mul_avx512(vec, nw, vec, inv_rms, p.head_dim, p.add_one);
                    else if (simd == SimdLevel::Avx2Fma) scale_mul_avx2(vec, nw, vec, inv_rms, p.head_dim, p.add_one);
                    else
#endif
                    {
                        for (uint32_t d = 0; d < p.head_dim; ++d) {
                            vec[d] = vec[d] * inv_rms * (p.add_one ? (1.0f + nw[d]) : nw[d]);
                        }
                    }
                } else {
#if SI_X86_64
                    if (simd == SimdLevel::Avx512F)      mul_scalar_avx512(vec, inv_rms, p.head_dim);
                    else if (simd == SimdLevel::Avx2Fma) mul_scalar_avx2(vec, inv_rms, p.head_dim);
                    else
#endif
                    {
                        for (uint32_t d = 0; d < p.head_dim; ++d) vec[d] *= inv_rms;
                    }
                }
            }
            if (!do_rope) continue;

            const float* cs = cos_ptr + static_cast<std::size_t>(tok) * half;
            const float* sn = sin_ptr + static_cast<std::size_t>(tok) * half;
            if (p.neox_style) {
#if SI_X86_64
                if (simd == SimdLevel::Avx512F) {
                    rope_neox_avx512(vec, vec + pair_stride, vec, vec + pair_stride, cs, sn, half);
                } else if (simd == SimdLevel::Avx2Fma) {
                    rope_neox_avx2(vec, vec + pair_stride, vec, vec + pair_stride, cs, sn, half);
                } else
#endif
                {
                    for (uint32_t i = 0; i < half; ++i) {
                        const float x0 = vec[i], x1 = vec[i + pair_stride];
                        vec[i] = x0 * cs[i] - x1 * sn[i];
                        vec[i + pair_stride] = x0 * sn[i] + x1 * cs[i];
                    }
                }
            } else {
                for (uint32_t i = 0; i < half; ++i) {
                    const float x0 = vec[2 * i], x1 = vec[2 * i + 1];
                    vec[2 * i] = x0 * cs[i] - x1 * sn[i];
                    vec[2 * i + 1] = x0 * sn[i] + x1 * cs[i];
                }
            }
        }
    });
}

void add_f32(ThreadPool& pool, SimdLevel simd,
             const float* a, const float* b, float* y, const AddParams& p) {
    if (p.count == 0) return;
    // Partition in 64-byte aligned chunks (16 floats) for SIMD cleanliness.
    const std::size_t blocks = (p.count + 15) / 16;
    pool.parallel_for(blocks, [&](std::size_t b_begin, std::size_t b_end) {
        const std::size_t start = b_begin * 16;
        const std::size_t stop = std::min<std::size_t>(p.count, b_end * 16);
        if (start >= stop) return;
        const uint32_t n = static_cast<uint32_t>(stop - start);
#if SI_X86_64
        if (simd == SimdLevel::Avx512F) {
            add_avx512(a + start, b + start, y + start, n);
            return;
        }
        if (simd == SimdLevel::Avx2Fma) {
            add_avx2(a + start, b + start, y + start, n);
            return;
        }
#endif
        for (uint32_t i = 0; i < n; ++i) {
            y[start + i] = a[start + i] + b[start + i];
        }
    });
}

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

void gemm_quant_f32(ThreadPool& pool, const CpuFeatures& features,
                    const float* a, const void* b, float* c, const GemmParams& p) {
    if (p.M == 0 || p.N == 0 || p.K == 0) return;
    if (p.b_dtype == DType::F32) {
        gemm_f32(pool, features.simd, a, static_cast<const float*>(b), c, p);
        return;
    }
    const std::size_t row_bytes = dtype_nbytes(p.b_dtype, p.K);
    const auto* b_bytes = static_cast<const uint8_t*>(b);
    const std::size_t out_ldc = (p.ldc > 0u) ? p.ldc : p.N;

#if SI_X86_64
    // Unified zero-alloc 4x4 Q8_1 x (NVFP4 / NVFP4_SPLIT / MXFP4 / Q8_0 / Q4_K) VNNI / AVX2 tiled GEMM:
    // Decodes each 4-row weight tile ONCE per 4 activation tokens -> 4x fewer weight decodes & 4x INT8 VNNI throughput!
    const bool is_fp4_4x4 =
        ((p.b_dtype == DType::NVFP4 || p.b_dtype == DType::NVFP4_SPLIT) && (p.K & 63u) == 0u) ||
        (p.b_dtype == DType::MXFP4 && (p.K & 31u) == 0u);
    const bool is_ggml_4x4 =
        ((p.b_dtype == DType::Q8_0 && (p.K & 31u) == 0u) ||
         (p.b_dtype == DType::Q4_K && (p.K & 255u) == 0u) ||
         (p.b_dtype == DType::IQ3_XXS && (p.K & 255u) == 0u) ||
         (p.b_dtype == DType::IQ4_XS && (p.K & 255u) == 0u) ||
         (p.b_dtype == DType::Q5_K && (p.K & 255u) == 0u && p.M <= 8u) ||
         (p.b_dtype == DType::Q6_K && (p.K & 255u) == 0u && p.M <= 8u)) &&
        ((p.M >= 2u && p.M <= 3u) ||
         (features.simd == SimdLevel::Avx2Fma && p.M >= 2u && (features.has_avx_vnni || p.M <= 8u)));
    const bool use_4x4_q8 =
        ((is_fp4_4x4 && (features.simd == SimdLevel::Avx2Fma || p.M < 4u)) || is_ggml_4x4) &&
        p.K >= 256u && p.N >= 32u;
    if (use_4x4_q8) {
        const uint32_t nb_q8 = p.K >> 5;
        thread_local std::vector<BlockQ8_1> a_q8;
        const std::size_t need_q8 = static_cast<std::size_t>(p.M) * nb_q8;
        if (a_q8.size() < need_q8) a_q8.resize(need_q8);
        BlockQ8_1* const a_q8_ptr = a_q8.data();
        if (p.M >= 4u) {
            pool.parallel_for_capped(p.M, p.max_threads, [&](std::size_t m_b, std::size_t m_e) {
                for (std::size_t i = m_b; i < m_e; ++i) {
                    quantize_row_q8_1(a + i * p.K, a_q8_ptr + i * nb_q8, p.K);
                }
            });
        } else {
            for (uint32_t i = 0; i < p.M; ++i) {
                quantize_row_q8_1(a + static_cast<std::size_t>(i) * p.K,
                                  a_q8_ptr + static_cast<std::size_t>(i) * nb_q8, p.K);
            }
        }
        const bool use_q8_mx4 = (p.b_dtype == DType::Q8_0 && p.M >= 8u);
        thread_local std::vector<BlockQ8_1> a_bm;
        const BlockQ8_1* a_bm_ptr = nullptr;
        if (use_q8_mx4) {
            if (a_bm.size() < need_q8) a_bm.resize(need_q8);
            BlockQ8_1* bm_mut = a_bm.data();
            for (uint32_t i = 0u; i < p.M; ++i) {
                const BlockQ8_1* src_row = a_q8_ptr + static_cast<std::size_t>(i) * nb_q8;
                for (uint32_t b = 0u; b < nb_q8; ++b) {
                    bm_mut[static_cast<std::size_t>(b) * p.M + i] = src_row[b];
                }
            }
            a_bm_ptr = bm_mut;
        }
        const std::size_t n_groups = (p.N + 3u) >> 2;
        pool.parallel_for_capped(n_groups, p.max_threads, [&](std::size_t g_begin, std::size_t g_end) {
            const std::size_t n_begin = g_begin << 2;
            const std::size_t n_end = std::min<std::size_t>(p.N, g_end << 2);
            std::size_t j = n_begin;
            if (use_q8_mx4) {
                for (; j + 4 <= n_end; j += 4) {
                    if (j + 8 < n_end) {
                        __builtin_prefetch(b_bytes + (j + 4) * row_bytes, 0, 1);
                        __builtin_prefetch(b_bytes + (j + 6) * row_bytes, 0, 1);
                    }
                    const uint8_t* r0 = b_bytes + (j + 0) * row_bytes;
                    const uint8_t* r1 = b_bytes + (j + 1) * row_bytes;
                    const uint8_t* r2 = b_bytes + (j + 2) * row_bytes;
                    const uint8_t* r3 = b_bytes + (j + 3) * row_bytes;
                    for (uint32_t i0 = 0u; i0 < p.M; i0 += 16u) {
                        const uint32_t mc = std::min<uint32_t>(16u, p.M - i0);
                        float dmx4[16][4];
                        vec_dot_q8_0_q8_1_mx4(a_bm_ptr + i0, p.M, mc, r0, r1, r2, r3, p.K, dmx4);
                        for (uint32_t m = 0u; m < mc; ++m) {
                            float* dst = c + static_cast<std::size_t>(i0 + m) * out_ldc + p.c_col_offset + j;
                            if (p.beta == 0.0f) {
                                dst[0] = p.alpha * dmx4[m][0]; dst[1] = p.alpha * dmx4[m][1];
                                dst[2] = p.alpha * dmx4[m][2]; dst[3] = p.alpha * dmx4[m][3];
                            } else {
                                dst[0] = p.alpha * dmx4[m][0] + p.beta * dst[0];
                                dst[1] = p.alpha * dmx4[m][1] + p.beta * dst[1];
                                dst[2] = p.alpha * dmx4[m][2] + p.beta * dst[2];
                                dst[3] = p.alpha * dmx4[m][3] + p.beta * dst[3];
                            }
                        }
                    }
                }
            }
            for (; j + 4 <= n_end; j += 4) {
                if (j + 8 < n_end) {
                    __builtin_prefetch(b_bytes + (j + 4) * row_bytes, 0, 1);
                    __builtin_prefetch(b_bytes + (j + 6) * row_bytes, 0, 1);
                }
                const uint8_t* r0 = b_bytes + (j + 0) * row_bytes;
                const uint8_t* r1 = b_bytes + (j + 1) * row_bytes;
                const uint8_t* r2 = b_bytes + (j + 2) * row_bytes;
                const uint8_t* r3 = b_bytes + (j + 3) * row_bytes;
                for (uint32_t i0 = 0; i0 < p.M; i0 += 4u) {
                    const uint32_t mc = std::min<uint32_t>(4u, p.M - i0);
                    const BlockQ8_1* a_ptrs[4] = {
                        a_q8_ptr + static_cast<std::size_t>(i0 + 0u) * nb_q8,
                        a_q8_ptr + static_cast<std::size_t>(i0 + (mc > 1u ? 1u : 0u)) * nb_q8,
                        a_q8_ptr + static_cast<std::size_t>(i0 + (mc > 2u ? 2u : 0u)) * nb_q8,
                        a_q8_ptr + static_cast<std::size_t>(i0 + (mc > 3u ? 3u : 0u)) * nb_q8,
                    };
                    float d4x4[4][4];
                    vec_dot_q8_1_4x4_dispatch(p.b_dtype, a_ptrs, mc, r0, r1, r2, r3, p.K, d4x4);
                    for (uint32_t m = 0; m < mc; ++m) {
                        float* dst = c + static_cast<std::size_t>(i0 + m) * out_ldc + p.c_col_offset + j;
                        if (p.beta == 0.0f) {
                            dst[0] = p.alpha * d4x4[m][0]; dst[1] = p.alpha * d4x4[m][1];
                            dst[2] = p.alpha * d4x4[m][2]; dst[3] = p.alpha * d4x4[m][3];
                        } else {
                            dst[0] = p.alpha * d4x4[m][0] + p.beta * dst[0];
                            dst[1] = p.alpha * d4x4[m][1] + p.beta * dst[1];
                            dst[2] = p.alpha * d4x4[m][2] + p.beta * dst[2];
                            dst[3] = p.alpha * d4x4[m][3] + p.beta * dst[3];
                        }
                    }
                }
            }
            for (; j < n_end; ++j) {
                const uint8_t* brow = b_bytes + j * row_bytes;
                for (uint32_t i = 0; i < p.M; ++i) {
                    const BlockQ8_1* aq = a_q8_ptr + static_cast<std::size_t>(i) * nb_q8;
                    float dot_val = 0.0f;
                    (void)vec_dot_q8_1_quant_simd(p.b_dtype, aq, brow, p.K, dot_val);
                    const float prod = p.alpha * dot_val;
                    float& dst = c[static_cast<std::size_t>(i) * out_ldc + p.c_col_offset + j];
                    dst = (p.beta == 0.0f) ? prod : (prod + p.beta * dst);
                }
            }
        });
        return;
    }

    // Smooth-Radiance libavx 6x16 AVX2+FMA outer-product tiled prefill driver (Intel i7-14700K etc.)
    // Skip for BF16/F16 at M <= 16: our zero-pack 2x4/2x5 AVX2 streaming kernel hits full DDR5 BW (~50 GB/s) without dequant+pack overhead!
    if (features.simd == SimdLevel::Avx2Fma && p.M >= 4 && p.K >= 256 &&
        !((p.b_dtype == DType::BF16 || p.b_dtype == DType::F16) && p.M <= 16u) &&
        !(p.b_dtype == DType::MXFP4 && p.M <= 8u)) {
        constexpr uint32_t NR = 16;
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

                for (uint32_t k0 = 0; k0 < p.K; k0 += kc_base) {
                    const uint32_t kc = std::min<uint32_t>(kc_base, p.K - k0);
                    for (uint32_t cc = 0; cc < cols; ++cc) {
                        dequantize_row_slice(p.b_dtype,
                                             b_bytes + (n0 + cc) * row_bytes, p.K, k0,
                                             tmp_rows.data() + static_cast<std::size_t>(cc) * kc,
                                             kc);
                    }
                    for (uint32_t cc = cols; cc < NR; ++cc) {
                        std::fill_n(tmp_rows.data() + static_cast<std::size_t>(cc) * kc, kc, 0.0f);
                    }
                    pack_panel_16_avx2(tmp_rows.data(), kc, packed.data());
                    run_panel_16_avx2(a + k0, p.M, p.K, packed.data(), kc, c_tile.data());
                }

                for (uint32_t m = 0; m < p.M; ++m) {
                    float* dst_row = c + static_cast<std::size_t>(m) * out_ldc + p.c_col_offset + n0;
                    const float* src_row = c_tile.data() + static_cast<std::size_t>(m) * NR;
                    if (p.beta == 0.0f) {
                        for (uint32_t cc = 0; cc < cols; ++cc) dst_row[cc] = p.alpha * src_row[cc];
                    } else {
                        for (uint32_t cc = 0; cc < cols; ++cc) dst_row[cc] = p.alpha * src_row[cc] + p.beta * dst_row[cc];
                    }
                }
            }
        });
        return;
    }

    // Smooth-Radiance libavx 8x48 outer-product tiled prefill driver:
    // - Uses AVX-512_BF16 (_mm512_dpbf16_ps, 32 MACs/cycle!) when available (Zen 4 / Sapphire Rapids+)
    // - Falls back to AVX-512F FMA (16 MACs/cycle) otherwise.
    if (features.simd == SimdLevel::Avx512F && p.M >= 4 && p.K >= 256) {
        constexpr uint32_t NR = 48;
        const uint32_t blk_el = static_cast<uint32_t>(dtype_block_elements(p.b_dtype));
        const uint32_t kc_base = std::max<uint32_t>(blk_el, (512u / blk_el) * blk_el);
        const uint32_t n_panels = (p.N + NR - 1u) / NR;
        const bool lowp_weight = (p.b_dtype == DType::BF16 || p.b_dtype == DType::FP8_E4M3 ||
                                  p.b_dtype == DType::MXFP4 || p.b_dtype == DType::MXFP8 ||
                                  p.b_dtype == DType::NVFP4 || p.b_dtype == DType::NVFP4_SPLIT);
        const bool use_bf16 = features.has_avx512_bf16 && (p.K % 32u == 0u) && (kc_base % 32u == 0u) &&
                              (p.M >= 16u || lowp_weight);

        thread_local std::vector<uint32_t> a_bf16;
        const uint32_t k_pairs = p.K >> 1;
        if (use_bf16) {
            const std::size_t need_a = static_cast<std::size_t>(p.M) * k_pairs;
            if (a_bf16.size() < need_a) a_bf16.resize(need_a);
            uint32_t* const dst_bf16 = a_bf16.data();
            if (static_cast<std::size_t>(p.M) * p.K >= 262144u) {
                pool.parallel_for_capped(p.M, p.max_threads, [&](std::size_t m_b, std::size_t m_e) {
                    for (std::size_t m = m_b; m < m_e; ++m) {
                        f32_to_bf16_pairs_avx512(a + m * p.K, dst_bf16 + m * k_pairs, p.K);
                    }
                });
            } else {
                for (uint32_t m = 0; m < p.M; ++m) {
                    f32_to_bf16_pairs_avx512(a + static_cast<std::size_t>(m) * p.K,
                                             dst_bf16 + static_cast<std::size_t>(m) * k_pairs, p.K);
                }
            }
        }

        const uint32_t* const a_bf16_ptr = use_bf16 ? a_bf16.data() : nullptr;
        pool.parallel_for_capped(n_panels, p.max_threads, [&](std::size_t p_begin, std::size_t p_end) {
            thread_local std::vector<float> tmp_rows;
            thread_local std::vector<float> packed_f32;
            thread_local std::vector<uint32_t> packed_bf16;
            thread_local std::vector<float> c_tile;
            const std::size_t need_tmp = static_cast<std::size_t>(use_bf16 ? 16u : NR) * kc_base;
            if (tmp_rows.size() < need_tmp) tmp_rows.resize(need_tmp);
            if (use_bf16) {
                const std::size_t need_pb = static_cast<std::size_t>(kc_base >> 1) * NR;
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

                for (uint32_t k0 = 0; k0 < p.K; k0 += kc_base) {
                    const uint32_t kc = std::min<uint32_t>(kc_base, p.K - k0);
                    if (use_bf16 && (kc % 32u == 0u)) {
                        // Dequantize & pack 16 rows at a time in a 16 KB L1D-hot buffer (no 96 KB tmp_rows spill!)
                        for (uint32_t c0 = 0; c0 < NR; c0 += 16) {
                            const uint32_t sub_cols = (c0 < cols) ? std::min<uint32_t>(16u, cols - c0) : 0u;
                            for (uint32_t i = 0; i < sub_cols; ++i) {
                                dequantize_row_slice(p.b_dtype,
                                                     b_bytes + (n0 + c0 + i) * row_bytes, p.K, k0,
                                                     tmp_rows.data() + static_cast<std::size_t>(i) * kc,
                                                     kc);
                            }
                            for (uint32_t i = sub_cols; i < 16u; ++i) {
                                std::fill_n(tmp_rows.data() + static_cast<std::size_t>(i) * kc, kc, 0.0f);
                            }
                            pack_subpanel_16_bf16_avx512(tmp_rows.data(), kc, kc, c0, packed_bf16.data());
                        }
                        run_panel_48_bf16_avx512(a_bf16_ptr + (k0 >> 1), p.M, k_pairs,
                                                 packed_bf16.data(), kc >> 1, c_tile.data());
                    } else {
                        const std::size_t need_full = static_cast<std::size_t>(NR) * kc;
                        if (tmp_rows.size() < need_full) tmp_rows.resize(need_full);
                        if (packed_f32.size() < need_full) packed_f32.resize(need_full);
                        for (uint32_t cc = 0; cc < cols; ++cc) {
                            dequantize_row_slice(p.b_dtype,
                                                 b_bytes + (n0 + cc) * row_bytes, p.K, k0,
                                                 tmp_rows.data() + static_cast<std::size_t>(cc) * kc,
                                                 kc);
                        }
                        for (uint32_t cc = cols; cc < NR; ++cc) {
                            std::fill_n(tmp_rows.data() + static_cast<std::size_t>(cc) * kc, kc, 0.0f);
                        }
                        pack_panel_48_avx512(tmp_rows.data(), kc, kc, packed_f32.data());
                        run_panel_48_avx512(a + k0, p.M, p.K, packed_f32.data(), kc, c_tile.data());
                    }
                }

                for (uint32_t m = 0; m < p.M; ++m) {
                    float* dst_row = c + static_cast<std::size_t>(m) * out_ldc + p.c_col_offset + n0;
                    const float* src_row = c_tile.data() + static_cast<std::size_t>(m) * NR;
                    if (p.beta == 0.0f) {
                        if (p.alpha == 1.0f) {
                            std::memcpy(dst_row, src_row, cols * sizeof(float));
                        } else {
                            for (uint32_t cc = 0; cc < cols; ++cc) dst_row[cc] = p.alpha * src_row[cc];
                        }
                    } else {
                        for (uint32_t cc = 0; cc < cols; ++cc) {
                            dst_row[cc] = p.alpha * src_row[cc] + p.beta * dst_row[cc];
                        }
                    }
                }
            }
        });
        return;
    }

    // High-bandwidth BF16 / F16 streaming path:
    // - M >= 2: 2x5 / 2x4 multi-token AVX2 micro-kernels read weight rows ONCE per 2..5 tokens (4-5x less DRAM traffic!)
    // - M == 1: 4-row streaming AVX-512F / AVX2 micro-kernel (8 accumulators).
    if ((p.b_dtype == DType::BF16 || p.b_dtype == DType::F16) && p.K >= 128u && p.N >= 32u) {
        const bool is_bf16 = (p.b_dtype == DType::BF16);
        if (p.M >= 2u) {
            const std::size_t n_pairs = (p.N + 1u) >> 1;
            pool.parallel_for_capped(n_pairs, p.max_threads, [&](std::size_t p_begin, std::size_t p_end) {
                const std::size_t n_begin = p_begin << 1;
                const std::size_t n_end = std::min<std::size_t>(p.N, p_end << 1);
                std::size_t j = n_begin;
                for (; j + 2 <= n_end; j += 2) {
                    if (j + 4 < n_end) {
                        __builtin_prefetch(b_bytes + (j + 2) * row_bytes, 0, 1);
                        __builtin_prefetch(b_bytes + (j + 3) * row_bytes, 0, 1);
                    }
                    const uint8_t* r0 = b_bytes + (j + 0) * row_bytes;
                    const uint8_t* r1 = b_bytes + (j + 1) * row_bytes;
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
                                float* dst = c + static_cast<std::size_t>(i + t) * out_ldc + p.c_col_offset + j;
                                if (p.beta == 0.0f) {
                                    dst[0] = p.alpha * o0[t]; dst[1] = p.alpha * o1[t];
                                } else {
                                    dst[0] = p.alpha * o0[t] + p.beta * dst[0];
                                    dst[1] = p.alpha * o1[t] + p.beta * dst[1];
                                }
                            }
                            i += mt;
                        } else {
                            const float* arow = a + static_cast<std::size_t>(i) * p.K;
                            const float v0 = p.alpha * vec_dot_quant_f32(p.b_dtype, arow, r0, p.K);
                            const float v1 = p.alpha * vec_dot_quant_f32(p.b_dtype, arow, r1, p.K);
                            float* dst = c + static_cast<std::size_t>(i) * out_ldc + p.c_col_offset + j;
                            if (p.beta == 0.0f) { dst[0] = v0; dst[1] = v1; }
                            else { dst[0] = v0 + p.beta * dst[0]; dst[1] = v1 + p.beta * dst[1]; }
                            i += 1u;
                        }
                    }
                }
                for (; j < n_end; ++j) {
                    const uint8_t* brow = b_bytes + j * row_bytes;
                    for (uint32_t i = 0; i < p.M; ++i) {
                        const float prod = p.alpha * vec_dot_quant_f32(p.b_dtype, a + static_cast<std::size_t>(i) * p.K, brow, p.K);
                        float& dst = c[static_cast<std::size_t>(i) * out_ldc + p.c_col_offset + j];
                        dst = (p.beta == 0.0f) ? prod : (prod + p.beta * dst);
                    }
                }
            });
            return;
        }
        const std::size_t n_groups = (p.N + 3u) >> 2;
        pool.parallel_for_capped(n_groups, p.max_threads, [&](std::size_t g_begin, std::size_t g_end) {
            const std::size_t n_begin = g_begin << 2;
            const std::size_t n_end = std::min<std::size_t>(p.N, g_end << 2);
            std::size_t j = n_begin;
            for (; j + 4 <= n_end; j += 4) {
                if (j + 8 < n_end) {
                    __builtin_prefetch(b_bytes + (j + 4) * row_bytes, 0, 1);
                    __builtin_prefetch(b_bytes + (j + 5) * row_bytes, 0, 1);
                    __builtin_prefetch(b_bytes + (j + 6) * row_bytes, 0, 1);
                    __builtin_prefetch(b_bytes + (j + 7) * row_bytes, 0, 1);
                }
                const uint8_t* r0 = b_bytes + (j + 0) * row_bytes;
                const uint8_t* r1 = b_bytes + (j + 1) * row_bytes;
                const uint8_t* r2 = b_bytes + (j + 2) * row_bytes;
                const uint8_t* r3 = b_bytes + (j + 3) * row_bytes;
                float d4[4];
                if (is_bf16) vec_dot_bf16_f32_x4(a, r0, r1, r2, r3, p.K, d4);
                else         vec_dot_f16_f32_x4 (a, r0, r1, r2, r3, p.K, d4);
                float* dst = c + p.c_col_offset + j;
                if (p.beta == 0.0f) {
                    dst[0] = p.alpha * d4[0]; dst[1] = p.alpha * d4[1];
                    dst[2] = p.alpha * d4[2]; dst[3] = p.alpha * d4[3];
                } else {
                    dst[0] = p.alpha * d4[0] + p.beta * dst[0];
                    dst[1] = p.alpha * d4[1] + p.beta * dst[1];
                    dst[2] = p.alpha * d4[2] + p.beta * dst[2];
                    dst[3] = p.alpha * d4[3] + p.beta * dst[3];
                }
            }
            for (; j < n_end; ++j) {
                const uint8_t* brow = b_bytes + j * row_bytes;
                const float prod = p.alpha * vec_dot_quant_f32(p.b_dtype, a, brow, p.K);
                float& dst = c[p.c_col_offset + j];
                dst = (p.beta == 0.0f) ? prod : (prod + p.beta * dst);
            }
        });
        return;
    }

    // 4-row blocked Q8_1 integer SIMD decode path (AVX-512 VNNI or AVX2+FMA+F16C):
    // Quantizes activation row(s) ONCE to Q8_1, then shares activation loads across 4 weight rows!
    const bool q8_simd_dtype = (p.b_dtype == DType::Q8_0 || p.b_dtype == DType::Q4_0 ||
                                p.b_dtype == DType::Q4_K || p.b_dtype == DType::Q5_K || p.b_dtype == DType::Q6_K ||
                                p.b_dtype == DType::IQ3_XXS || p.b_dtype == DType::IQ4_XS);
    const bool can_q8_simd = (features.has_avx512_vnni || features.simd == SimdLevel::Avx2Fma || features.simd == SimdLevel::Avx512F);
    if (can_q8_simd && q8_simd_dtype && (p.K % dtype_block_elements(p.b_dtype) == 0) &&
        p.K >= 256u && p.N >= 32u) {
        const uint32_t nb_q8 = p.K >> 5;
        thread_local std::vector<BlockQ8_1> a_q8;
        const std::size_t need_q8 = static_cast<std::size_t>(p.M) * nb_q8;
        if (a_q8.size() < need_q8) a_q8.resize(need_q8);
        for (uint32_t i = 0; i < p.M; ++i) {
            quantize_row_q8_1(a + static_cast<std::size_t>(i) * p.K,
                              a_q8.data() + static_cast<std::size_t>(i) * nb_q8, p.K);
        }
        const BlockQ8_1* const a_q8_ptr = a_q8.data();
        const std::size_t n_groups = (p.N + 3u) >> 2;
        pool.parallel_for_capped(n_groups, p.max_threads, [&](std::size_t g_begin, std::size_t g_end) {
            const std::size_t n_begin = g_begin << 2;
            const std::size_t n_end = std::min<std::size_t>(p.N, g_end << 2);
            std::size_t j = n_begin;
            for (; j + 4 <= n_end; j += 4) {
                if (j + 8 < n_end) {
                    __builtin_prefetch(b_bytes + (j + 4) * row_bytes, 0, 1);
                    __builtin_prefetch(b_bytes + (j + 5) * row_bytes, 0, 1);
                    __builtin_prefetch(b_bytes + (j + 6) * row_bytes, 0, 1);
                    __builtin_prefetch(b_bytes + (j + 7) * row_bytes, 0, 1);
                }
                const uint8_t* r0 = b_bytes + (j + 0) * row_bytes;
                const uint8_t* r1 = b_bytes + (j + 1) * row_bytes;
                const uint8_t* r2 = b_bytes + (j + 2) * row_bytes;
                const uint8_t* r3 = b_bytes + (j + 3) * row_bytes;
                for (uint32_t i = 0; i < p.M; ++i) {
                    float dots[4];
                    if (!vec_dot_q8_1_quant_x4_simd(
                            p.b_dtype, a_q8_ptr + static_cast<std::size_t>(i) * nb_q8,
                            r0, r1, r2, r3, p.K, dots)) {
                        (void)vec_dot_q8_1_quant_simd(p.b_dtype, a_q8_ptr + static_cast<std::size_t>(i) * nb_q8, r0, p.K, dots[0]);
                        (void)vec_dot_q8_1_quant_simd(p.b_dtype, a_q8_ptr + static_cast<std::size_t>(i) * nb_q8, r1, p.K, dots[1]);
                        (void)vec_dot_q8_1_quant_simd(p.b_dtype, a_q8_ptr + static_cast<std::size_t>(i) * nb_q8, r2, p.K, dots[2]);
                        (void)vec_dot_q8_1_quant_simd(p.b_dtype, a_q8_ptr + static_cast<std::size_t>(i) * nb_q8, r3, p.K, dots[3]);
                    }
                    float* dst = c + static_cast<std::size_t>(i) * out_ldc + p.c_col_offset + j;
                    if (p.beta == 0.0f) {
                        dst[0] = p.alpha * dots[0];
                        dst[1] = p.alpha * dots[1];
                        dst[2] = p.alpha * dots[2];
                        dst[3] = p.alpha * dots[3];
                    } else {
                        dst[0] = p.alpha * dots[0] + p.beta * dst[0];
                        dst[1] = p.alpha * dots[1] + p.beta * dst[1];
                        dst[2] = p.alpha * dots[2] + p.beta * dst[2];
                        dst[3] = p.alpha * dots[3] + p.beta * dst[3];
                    }
                }
            }
            for (; j < n_end; ++j) {
                const uint8_t* brow = b_bytes + j * row_bytes;
                for (uint32_t i = 0; i < p.M; ++i) {
                    float dot_val = 0.0f;
                    (void)vec_dot_q8_1_quant_simd(p.b_dtype,
                                                  a_q8_ptr + static_cast<std::size_t>(i) * nb_q8,
                                                  brow, p.K, dot_val);
                    const float prod = p.alpha * dot_val;
                    float& dst = c[static_cast<std::size_t>(i) * out_ldc + p.c_col_offset + j];
                    dst = (p.beta == 0.0f) ? prod : (prod + p.beta * dst);
                }
            }
        });
        return;
    }

    // 4-row blocked AVX2/AVX-512 F32 streaming decode path for MXFP8 / NVFP4_SPLIT / NVFP4 / BF16 / F16!
    const bool f32_x4_dtype = (p.b_dtype == DType::MXFP8 || p.b_dtype == DType::NVFP4_SPLIT ||
                               p.b_dtype == DType::NVFP4 || p.b_dtype == DType::BF16 || p.b_dtype == DType::F16);
    if (can_q8_simd && f32_x4_dtype && (p.K % dtype_block_elements(p.b_dtype) == 0) && p.N >= 16u) {
        const std::size_t n_groups = (p.N + 3u) >> 2;
        pool.parallel_for_capped(n_groups, p.max_threads, [&](std::size_t g_begin, std::size_t g_end) {
            const std::size_t n_begin = g_begin << 2;
            const std::size_t n_end = std::min<std::size_t>(p.N, g_end << 2);
            std::size_t j = n_begin;
            for (; j + 4 <= n_end; j += 4) {
                if (j + 8 < n_end) {
                    __builtin_prefetch(b_bytes + (j + 4) * row_bytes, 0, 1);
                    __builtin_prefetch(b_bytes + (j + 5) * row_bytes, 0, 1);
                    __builtin_prefetch(b_bytes + (j + 6) * row_bytes, 0, 1);
                    __builtin_prefetch(b_bytes + (j + 7) * row_bytes, 0, 1);
                }
                const uint8_t* r0 = b_bytes + (j + 0) * row_bytes;
                const uint8_t* r1 = b_bytes + (j + 1) * row_bytes;
                const uint8_t* r2 = b_bytes + (j + 2) * row_bytes;
                const uint8_t* r3 = b_bytes + (j + 3) * row_bytes;
                for (uint32_t i = 0; i < p.M; ++i) {
                    float dots[4];
                    if (!vec_dot_quant_f32_x4(p.b_dtype, a + static_cast<std::size_t>(i) * p.K, r0, r1, r2, r3, p.K, dots)) {
                        dots[0] = vec_dot_quant_f32(p.b_dtype, a + static_cast<std::size_t>(i) * p.K, r0, p.K);
                        dots[1] = vec_dot_quant_f32(p.b_dtype, a + static_cast<std::size_t>(i) * p.K, r1, p.K);
                        dots[2] = vec_dot_quant_f32(p.b_dtype, a + static_cast<std::size_t>(i) * p.K, r2, p.K);
                        dots[3] = vec_dot_quant_f32(p.b_dtype, a + static_cast<std::size_t>(i) * p.K, r3, p.K);
                    }
                    float* dst = c + static_cast<std::size_t>(i) * out_ldc + p.c_col_offset + j;
                    if (p.beta == 0.0f) {
                        dst[0] = p.alpha * dots[0];
                        dst[1] = p.alpha * dots[1];
                        dst[2] = p.alpha * dots[2];
                        dst[3] = p.alpha * dots[3];
                    } else {
                        dst[0] = p.alpha * dots[0] + p.beta * dst[0];
                        dst[1] = p.alpha * dots[1] + p.beta * dst[1];
                        dst[2] = p.alpha * dots[2] + p.beta * dst[2];
                        dst[3] = p.alpha * dots[3] + p.beta * dst[3];
                    }
                }
            }
            for (; j < n_end; ++j) {
                const uint8_t* brow = b_bytes + j * row_bytes;
                for (uint32_t i = 0; i < p.M; ++i) {
                    const float prod = p.alpha * vec_dot_quant_f32(p.b_dtype, a + static_cast<std::size_t>(i) * p.K, brow, p.K);
                    float& dst = c[static_cast<std::size_t>(i) * out_ldc + p.c_col_offset + j];
                    dst = (p.beta == 0.0f) ? prod : (prod + p.beta * dst);
                }
            }
        });
        return;
    }
#endif

    // Decode / low-M streaming path: parallelize across N with software prefetch ahead!
    pool.parallel_for(p.N, [&](std::size_t n_begin, std::size_t n_end) {
        for (std::size_t j = n_begin; j < n_end; ++j) {
            if (j + 2 < n_end) {
                __builtin_prefetch(b_bytes + (j + 2) * row_bytes, 0, 1);
            }
            const uint8_t* brow = b_bytes + j * row_bytes;
            for (uint32_t i = 0; i < p.M; ++i) {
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
                                 DType gate_dt, DType up_dt, bool gelu) {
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

    // Fused M=2..8 4x4 Q8_1 VNNI Gate+Up+SiLU/GeGLU (1 Q8_1 quantize, 1 barrier, zero intermediate DRAM traffic!).
    const bool allow_m_4x4 = (M >= 2u) && ((M <= 3u) || (features.simd == SimdLevel::Avx2Fma && M <= 8u));
    if (allow_m_4x4 && is_q8_1_4x4_dtype(gate_dt, H) && is_q8_1_4x4_dtype(up_dt, H)) {
        const uint32_t nb_q8 = H >> 5;
        thread_local std::vector<BlockQ8_1> a_q8;
        const std::size_t need_q8 = static_cast<std::size_t>(M) * nb_q8;
        if (a_q8.size() < need_q8) a_q8.resize(need_q8);
        for (uint32_t i = 0u; i < M; ++i) {
            quantize_row_q8_1(x + static_cast<std::size_t>(i) * H,
                              a_q8.data() + static_cast<std::size_t>(i) * nb_q8, H);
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
                for (uint32_t i0 = 0u; i0 < M; i0 += 4u) {
                    const uint32_t mc = std::min<uint32_t>(4u, M - i0);
                    const BlockQ8_1* a_ptrs[4] = {
                        a_q8_ptr + static_cast<std::size_t>(i0 + 0u) * nb_q8,
                        a_q8_ptr + static_cast<std::size_t>(i0 + (mc > 1u ? 1u : 0u)) * nb_q8,
                        a_q8_ptr + static_cast<std::size_t>(i0 + (mc > 2u ? 2u : 0u)) * nb_q8,
                        a_q8_ptr + static_cast<std::size_t>(i0 + (mc > 3u ? 3u : 0u)) * nb_q8,
                    };
                    float gd[4][4], ud[4][4];
                    vec_dot_q8_1_4x4_dispatch(gate_dt, a_ptrs, mc, gr[0], gr[1], gr[2], gr[3], H, gd);
                    vec_dot_q8_1_4x4_dispatch(up_dt,   a_ptrs, mc, ur[0], ur[1], ur[2], ur[3], H, ud);
                    for (uint32_t m = 0u; m < mc; ++m) {
                        float* dst = act + static_cast<std::size_t>(i0 + m) * FF + j;
                        for (int r = 0; r < 4; ++r) dst[r] = activate_gate_mul(gd[m][r], ud[m][r], gelu);
                    }
                }
            }
            for (; j < ne; ++j) {
                for (uint32_t i = 0u; i < M; ++i) {
                    const BlockQ8_1* aq = a_q8_ptr + static_cast<std::size_t>(i) * nb_q8;
                    float gv = 0.0f, uv = 0.0f;
                    (void)vec_dot_q8_1_quant_simd(gate_dt, aq, g_bytes + j * g_row_bytes, H, gv);
                    (void)vec_dot_q8_1_quant_simd(up_dt,   aq, u_bytes + j * u_row_bytes, H, uv);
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

    const BlockQ8_1* a_q8_ptr = nullptr;
    thread_local std::vector<BlockQ8_1> a_q8;
    if (use_q8) {
        const uint32_t nb_q8 = H >> 5;
        if (a_q8.size() < nb_q8) a_q8.resize(nb_q8);
        quantize_row_q8_1(x, a_q8.data(), H);
        a_q8_ptr = a_q8.data();
    }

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
            if (use_q8) {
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
            if (use_q8) {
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
    (void)M; (void)FF; (void)H; (void)gate_dt; (void)up_dt; (void)gelu;
    return false;
#endif
}

bool gemm_fused_qkv_f32(ThreadPool& pool, const CpuFeatures& features,
                        const float* x, const void* wq, const void* wk, const void* wv,
                        float* q, float* k, float* v,
                        uint32_t M, uint32_t Q_dim, uint32_t KV_dim, uint32_t H,
                        DType q_dt, DType k_dt, DType v_dt) {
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

    // Fused M=2..8 4x4 Q8_1 VNNI QKV (1 Q8_1 quantize, 1 barrier instead of 3!).
    const bool allow_m_4x4 = (M >= 2u) && ((M <= 3u) || (features.simd == SimdLevel::Avx2Fma && M <= 8u));
    if (allow_m_4x4 && is_q8_1_4x4_dtype(q_dt, H) && is_q8_1_4x4_dtype(k_dt, H) && is_q8_1_4x4_dtype(v_dt, H)) {
        const uint32_t nb_q8 = H >> 5;
        thread_local std::vector<BlockQ8_1> a_q8;
        const std::size_t need_q8 = static_cast<std::size_t>(M) * nb_q8;
        if (a_q8.size() < need_q8) a_q8.resize(need_q8);
        for (uint32_t i = 0u; i < M; ++i) {
            quantize_row_q8_1(x + static_cast<std::size_t>(i) * H,
                              a_q8.data() + static_cast<std::size_t>(i) * nb_q8, H);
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
                for (uint32_t i0 = 0u; i0 < M; i0 += 4u) {
                    const uint32_t mc = std::min<uint32_t>(4u, M - i0);
                    const BlockQ8_1* a_ptrs[4] = {
                        a_q8_ptr + static_cast<std::size_t>(i0 + 0u) * nb_q8,
                        a_q8_ptr + static_cast<std::size_t>(i0 + (mc > 1u ? 1u : 0u)) * nb_q8,
                        a_q8_ptr + static_cast<std::size_t>(i0 + (mc > 2u ? 2u : 0u)) * nb_q8,
                        a_q8_ptr + static_cast<std::size_t>(i0 + (mc > 3u ? 3u : 0u)) * nb_q8,
                    };
                    float d4x4[4][4];
                    vec_dot_q8_1_4x4_dispatch(dt, a_ptrs, mc, r0, r1, r2, r3, H, d4x4);
                    for (uint32_t m = 0u; m < mc; ++m) {
                        std::memcpy(out_base + static_cast<std::size_t>(i0 + m) * out_ld + j, d4x4[m], 4u * sizeof(float));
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

    const BlockQ8_1* a_q8_ptr = nullptr;
    thread_local std::vector<BlockQ8_1> a_q8;
    if (use_q8) {
        const uint32_t nb_q8 = H >> 5;
        if (a_q8.size() < nb_q8) a_q8.resize(nb_q8);
        quantize_row_q8_1(x, a_q8.data(), H);
        a_q8_ptr = a_q8.data();
    }

    pool.parallel_for(total_g, [&](std::size_t gb, std::size_t ge) {
        for (std::size_t g = gb; g < ge; ++g) {
            auto run4 = [&](DType dt, const uint8_t* base, std::size_t rb, std::size_t j, float* dst) {
                if (use_q8) {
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
    (void)M; (void)Q_dim; (void)KV_dim; (void)H; (void)q_dt; (void)k_dt; (void)v_dt;
    return false;
#endif
}

void embedding_f32(ThreadPool& pool,
                   const void* table, const int32_t* token_ids, float* out,
                   const EmbeddingParams& p) {
    if (p.tokens == 0 || p.hidden_dim == 0) return;
    const std::size_t row_bytes = dtype_nbytes(p.weight_dtype, p.hidden_dim);
    const auto* t_bytes = static_cast<const uint8_t*>(table);
    pool.parallel_for(p.tokens, [&](std::size_t begin, std::size_t end) {
        for (std::size_t t = begin; t < end; ++t) {
            const int32_t tid = token_ids[t];
            float* dst = out + t * p.hidden_dim;
            if (tid < 0 || static_cast<uint32_t>(tid) >= p.vocab_size) {
                std::fill_n(dst, p.hidden_dim, 0.0f);
                continue;
            }
            dequantize_row(p.weight_dtype, t_bytes + static_cast<std::size_t>(tid) * row_bytes,
                           dst, p.hidden_dim);
            if (p.scale != 1.0f) {
                for (uint32_t d = 0; d < p.hidden_dim; ++d) {
                    dst[d] *= p.scale;
                }
            }
        }
    });
}

void scale_add_f32(ThreadPool& pool,
                   const float* x, float* y, const ScaleAddParams& p) {
    if (p.count == 0) return;
    static const SimdLevel simd = detect_cpu_features().simd;
    const std::size_t blocks = (p.count + 15u) / 16u;
    pool.parallel_for(blocks, [&](std::size_t b_begin, std::size_t b_end) {
        const std::size_t start = b_begin * 16u;
        const std::size_t stop = std::min<std::size_t>(p.count, b_end * 16u);
        if (start >= stop) return;
        const uint32_t n = static_cast<uint32_t>(stop - start);
#if SI_X86_64
        if (simd == SimdLevel::Avx512F) {
            axpy_f32_avx512(y + start, x + start, p.scale, n);
            return;
        }
        if (simd == SimdLevel::Avx2Fma) {
            axpy_f32_avx2(y + start, x + start, p.scale, n);
            return;
        }
#else
        (void)simd;
#endif
        for (uint32_t i = 0; i < n; ++i) y[start + i] += p.scale * x[start + i];
    });
}

void bias_add_f32(ThreadPool& pool,
                  const float* bias, float* y, const BiasAddParams& p) {
    if (p.rows == 0 || p.cols == 0) return;
    static const SimdLevel simd = detect_cpu_features().simd;
    pool.parallel_for(p.rows, [&](std::size_t r_begin, std::size_t r_end) {
        for (std::size_t r = r_begin; r < r_end; ++r) {
            float* yr = y + r * p.cols;
#if SI_X86_64
            if (simd == SimdLevel::Avx512F) {
                add_avx512(yr, bias, yr, p.cols);
                continue;
            }
            if (simd == SimdLevel::Avx2Fma) {
                add_avx2(yr, bias, yr, p.cols);
                continue;
            }
#else
            (void)simd;
#endif
            for (uint32_t c = 0; c < p.cols; ++c) yr[c] += bias[c];
        }
    });
}

#if SI_X86_64
__attribute__((target("avx2,fma")))
static void hc_mix_range_avx2(const float* nr, const float* gr, float* xr,
                              uint32_t d0, uint32_t d1, uint32_t H, uint32_t HC, float inv_hc) noexcept {
    const __m256 one = _mm256_set1_ps(1.0f), neg1 = _mm256_set1_ps(-1.0f), vinv = _mm256_set1_ps(inv_hc);
    uint32_t d = d0;
    for (; d + 8u <= d1; d += 8u) {
        __m256 acc = _mm256_setzero_ps();
        for (uint32_t c = 0u; c < HC; ++c) {
            const std::size_t off = static_cast<std::size_t>(c) * H + d;
            const __m256 g = _mm256_loadu_ps(gr + off);
            const __m256 sig = _mm256_div_ps(one, _mm256_add_ps(one, fast_exp_avx2(_mm256_mul_ps(g, neg1))));
            acc = _mm256_fmadd_ps(sig, _mm256_loadu_ps(nr + off), acc);
        }
        _mm256_storeu_ps(xr + d, _mm256_mul_ps(acc, vinv));
    }
    for (; d < d1; ++d) {
        float acc = 0.0f;
        for (uint32_t c = 0u; c < HC; ++c) {
            const std::size_t off = static_cast<std::size_t>(c) * H + d;
            acc += (1.0f / (1.0f + std::exp(-gr[off]))) * nr[off];
        }
        xr[d] = acc * inv_hc;
    }
}

__attribute__((target("avx512f,fma")))
static void hc_mix_range_avx512(const float* nr, const float* gr, float* xr,
                                uint32_t d0, uint32_t d1, uint32_t H, uint32_t HC, float inv_hc) noexcept {
    const __m512 one = _mm512_set1_ps(1.0f), neg1 = _mm512_set1_ps(-1.0f), vinv = _mm512_set1_ps(inv_hc);
    uint32_t d = d0;
    for (; d + 16u <= d1; d += 16u) {
        __m512 acc = _mm512_setzero_ps();
        for (uint32_t c = 0u; c < HC; ++c) {
            const std::size_t off = static_cast<std::size_t>(c) * H + d;
            const __m512 g = _mm512_loadu_ps(gr + off);
            const __m512 sig = _mm512_div_ps(one, _mm512_add_ps(one, fast_exp_avx512(_mm512_mul_ps(g, neg1))));
            acc = _mm512_fmadd_ps(sig, _mm512_loadu_ps(nr + off), acc);
        }
        _mm512_storeu_ps(xr + d, _mm512_mul_ps(acc, vinv));
    }
    for (; d < d1; ++d) {
        float acc = 0.0f;
        for (uint32_t c = 0u; c < HC; ++c) {
            const std::size_t off = static_cast<std::size_t>(c) * H + d;
            acc += (1.0f / (1.0f + std::exp(-gr[off]))) * nr[off];
        }
        xr[d] = acc * inv_hc;
    }
}

__attribute__((target("avx2,fma")))
static void sigmoid_mul_chunk_avx2(const float* gate, float* y, std::size_t n) noexcept {
    const __m256 one = _mm256_set1_ps(1.0f), neg1 = _mm256_set1_ps(-1.0f);
    std::size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        const __m256 g = _mm256_loadu_ps(gate + i);
        const __m256 sig = _mm256_div_ps(one, _mm256_add_ps(one, fast_exp_avx2(_mm256_mul_ps(g, neg1))));
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(y + i), sig));
    }
    for (; i < n; ++i) y[i] *= 1.0f / (1.0f + std::exp(-gate[i]));
}

__attribute__((target("avx512f,fma")))
static void sigmoid_mul_chunk_avx512(const float* gate, float* y, std::size_t n) noexcept {
    const __m512 one = _mm512_set1_ps(1.0f), neg1 = _mm512_set1_ps(-1.0f);
    std::size_t i = 0;
    for (; i + 16u <= n; i += 16u) {
        const __m512 g = _mm512_loadu_ps(gate + i);
        const __m512 sig = _mm512_div_ps(one, _mm512_add_ps(one, fast_exp_avx512(_mm512_mul_ps(g, neg1))));
        _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_loadu_ps(y + i), sig));
    }
    for (; i < n; ++i) y[i] *= 1.0f / (1.0f + std::exp(-gate[i]));
}

__attribute__((target("avx2,fma")))
static void scale_inplace_avx2(float* y, float s, std::size_t n) noexcept {
    const __m256 vs = _mm256_set1_ps(s);
    std::size_t i = 0;
    for (; i + 8u <= n; i += 8u) _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(y + i), vs));
    for (; i < n; ++i) y[i] *= s;
}

__attribute__((target("avx512f,fma")))
static void scale_inplace_avx512(float* y, float s, std::size_t n) noexcept {
    const __m512 vs = _mm512_set1_ps(s);
    std::size_t i = 0;
    for (; i + 16u <= n; i += 16u) _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_loadu_ps(y + i), vs));
    for (; i < n; ++i) y[i] *= s;
}
#endif

void hc_norm_f32(ThreadPool& pool, SimdLevel simd,
                 const float* h, const float* w, float* n_out, const HcParams& p) {
    if (p.tokens == 0u || p.hidden_dim == 0u || p.hc_count == 0u) return;
    const uint32_t H = p.hidden_dim, HC = p.hc_count;
    const std::size_t total = static_cast<std::size_t>(p.tokens) * HC;
    auto work = [&](std::size_t b, std::size_t e) {
        for (std::size_t tc = b; tc < e; ++tc) {
            const uint32_t c = static_cast<uint32_t>(tc % HC);
            rmsnorm_row_f32(simd, h + tc * H, w + static_cast<std::size_t>(c) * H,
                            n_out + tc * H, H, p.eps, p.add_one);
        }
    };
    if (total >= 4u && H >= 512u) pool.parallel_for(total, work);
    else work(0u, total);
}

void hc_mix_f32(ThreadPool& pool, SimdLevel simd,
                const float* n_in, const float* gate, float* x_out, const HcParams& p) {
    if (p.tokens == 0u || p.hidden_dim == 0u || p.hc_count == 0u) return;
    const uint32_t H = p.hidden_dim, HC = p.hc_count, HN = HC * H;
    const float inv_hc = 1.0f / static_cast<float>(HC);
    auto run_range = [&](const float* nr, const float* gr, float* xr, uint32_t d0, uint32_t d1) {
#if SI_X86_64
        if (simd == SimdLevel::Avx512F) { hc_mix_range_avx512(nr, gr, xr, d0, d1, H, HC, inv_hc); return; }
        if (simd == SimdLevel::Avx2Fma) { hc_mix_range_avx2(nr, gr, xr, d0, d1, H, HC, inv_hc); return; }
#else
        (void)simd;
#endif
        for (uint32_t d = d0; d < d1; ++d) {
            float acc = 0.0f;
            for (uint32_t c = 0u; c < HC; ++c) {
                const std::size_t off = static_cast<std::size_t>(c) * H + d;
                acc += (1.0f / (1.0f + std::exp(-gr[off]))) * nr[off];
            }
            xr[d] = acc * inv_hc;
        }
    };
    if (p.tokens >= 4u) {
        pool.parallel_for(p.tokens, [&](std::size_t tb, std::size_t te) {
            for (std::size_t t = tb; t < te; ++t) {
                run_range(n_in + t * HN, gate + t * HN, x_out + t * H, 0u, H);
            }
        });
    } else if (H >= 512u && static_cast<std::size_t>(p.tokens) * HC * H >= 4096u) {
        constexpr uint32_t kTile = 256u;
        const std::size_t n_tiles = (H + kTile - 1u) / kTile;
        pool.parallel_for(static_cast<std::size_t>(p.tokens) * n_tiles, [&](std::size_t b, std::size_t e) {
            for (std::size_t idx = b; idx < e; ++idx) {
                const std::size_t t = idx / n_tiles;
                const uint32_t d0 = static_cast<uint32_t>((idx % n_tiles) * kTile);
                const uint32_t d1 = std::min<uint32_t>(H, d0 + kTile);
                run_range(n_in + t * HN, gate + t * HN, x_out + t * H, d0, d1);
            }
        });
    } else {
        for (std::size_t t = 0; t < p.tokens; ++t) {
            run_range(n_in + t * HN, gate + t * HN, x_out + t * H, 0u, H);
        }
    }
}

void hc_write_f32(ThreadPool& pool, SimdLevel simd,
                  const float* y, const float* inj, float* h, const HcParams& p) {
    if (p.tokens == 0u || p.hidden_dim == 0u || p.hc_count == 0u) return;
    const uint32_t H = p.hidden_dim, HC = p.hc_count;
    const std::size_t total = static_cast<std::size_t>(p.tokens) * HC;
    auto work = [&](std::size_t b, std::size_t e) {
        for (std::size_t tc = b; tc < e; ++tc) {
            const std::size_t t = tc / HC;
            const float gain = inj[tc];
            const float* yt = y + t * H;
            float* ht = h + tc * H;
#if SI_X86_64
            if (simd == SimdLevel::Avx512F) { axpy_f32_avx512(ht, yt, gain, H); continue; }
            if (simd == SimdLevel::Avx2Fma) { axpy_f32_avx2(ht, yt, gain, H); continue; }
#else
            (void)simd;
#endif
            for (uint32_t d = 0u; d < H; ++d) ht[d] += gain * yt[d];
        }
    };
    if (total >= 4u && H >= 1024u) pool.parallel_for(total, work);
    else work(0u, total);
}

bool hc_read_fused_f32(ThreadPool& pool, const CpuFeatures& features,
                       float* h, const float* prev_y, const float* prev_inj,
                       const float* w_norm, const void* w_down_inj, const void* w_up,
                       float* x_out, float* inj_out, const HcParams& p) {
    if (p.tokens == 0u || p.hidden_dim == 0u || p.hc_count == 0u) return true;
    const uint32_t M = p.tokens, H = p.hidden_dim, HC = p.hc_count, LR = p.low_rank;
    const uint32_t HN = HC * H;
#if !SI_X86_64
    (void)pool; (void)features; (void)h; (void)prev_y; (void)prev_inj;
    (void)w_norm; (void)w_down_inj; (void)w_up; (void)x_out; (void)inj_out;
    return false;
#else
    if (features.simd == SimdLevel::Scalar || M > 4u || LR == 0u ||
        p.down_inj_dtype != DType::Q8_0 || p.up_dtype != DType::Q8_0 ||
        (HN & 31u) != 0u || (LR & 31u) != 0u) {
        return false;
    }
    const SimdLevel simd = features.simd;
    const bool has_prev = (prev_y != nullptr && prev_inj != nullptr);
    const uint32_t nb_hn = HN >> 5u;
    const uint32_t nb_lr = LR >> 5u;
    const bool h_q8_aligned = ((H & 31u) == 0u);
    const uint32_t nb_h = H >> 5u;

    static thread_local std::vector<float> tl_n;
    static thread_local std::vector<BlockQ8_1> tl_n_q8;
    static thread_local std::vector<float> tl_lo;
    static thread_local std::vector<BlockQ8_1> tl_lo_q8;
    const std::size_t n_elems = static_cast<std::size_t>(M) * HN;
    const std::size_t lo_elems = static_cast<std::size_t>(M) * LR;
    if (tl_n.size() < n_elems) tl_n.resize(n_elems);
    if (tl_n_q8.size() < static_cast<std::size_t>(M) * nb_hn) tl_n_q8.resize(static_cast<std::size_t>(M) * nb_hn);
    if (tl_lo.size() < lo_elems) tl_lo.resize(lo_elems);
    if (tl_lo_q8.size() < static_cast<std::size_t>(M) * nb_lr) tl_lo_q8.resize(static_cast<std::size_t>(M) * nb_lr);
    float* const n_ptr = tl_n.data();
    BlockQ8_1* const n_q8_ptr = tl_n_q8.data();
    float* const lo_ptr = tl_lo.data();
    BlockQ8_1* const lo_q8_ptr = tl_lo_q8.data();

    // Stage 1: Fused optional prev hc_write + hc_norm + L1-hot Q8_1 quantization per (t, c) stream.
    const std::size_t total_tc = static_cast<std::size_t>(M) * HC;
    auto stage1 = [&](std::size_t b, std::size_t e) {
        for (std::size_t tc = b; tc < e; ++tc) {
            const std::size_t t = tc / HC;
            const uint32_t c = static_cast<uint32_t>(tc % HC);
            float* ht = h + tc * H;
            if (has_prev) {
                const float gain = prev_inj[tc];
                const float* yt = prev_y + t * H;
                if (simd == SimdLevel::Avx512F) axpy_f32_avx512(ht, yt, gain, H);
                else axpy_f32_avx2(ht, yt, gain, H);
            }
            float* nt = n_ptr + tc * H;
            rmsnorm_row_f32(simd, ht, w_norm + static_cast<std::size_t>(c) * H, nt, H, p.eps, p.add_one);
            if (h_q8_aligned) {
                quantize_row_q8_1(nt, n_q8_ptr + tc * nb_h, H);
            }
        }
    };
    if (total_tc >= 4u && H >= 512u) pool.parallel_for(total_tc, stage1);
    else stage1(0u, total_tc);
    if (!h_q8_aligned) {
        for (uint32_t t = 0u; t < M; ++t) {
            quantize_row_q8_1(n_ptr + static_cast<std::size_t>(t) * HN,
                              n_q8_ptr + static_cast<std::size_t>(t) * nb_hn, HN);
        }
    }

    // Stage 2: Fused W_down_inj @ Q8_1(N_in) + /HC + SiLU -> Lo and 2*sigmoid -> Inj.
    const uint32_t n_down = LR + HC;
    const std::size_t rb_dn = dtype_nbytes(DType::Q8_0, HN);
    const auto* wdi_b = static_cast<const uint8_t*>(w_down_inj);
    const float inv_hc = 1.0f / static_cast<float>(HC);
    const BlockQ8_1* n_ptrs[4] = {
        n_q8_ptr,
        n_q8_ptr + static_cast<std::size_t>(M > 1u ? 1u : 0u) * nb_hn,
        n_q8_ptr + static_cast<std::size_t>(M > 2u ? 2u : 0u) * nb_hn,
        n_q8_ptr + static_cast<std::size_t>(M > 3u ? 3u : 0u) * nb_hn,
    };
    auto store_down = [&](uint32_t t, uint32_t col, float dot_v) {
        const float v = dot_v * inv_hc;
        const float s = 1.0f / (1.0f + std::exp(-v));
        if (col < LR) lo_ptr[static_cast<std::size_t>(t) * LR + col] = v * s;
        else          inj_out[static_cast<std::size_t>(t) * HC + (col - LR)] = 2.0f * s;
    };
    const std::size_t dn_groups = (n_down + 3u) >> 2u;
    pool.parallel_for(dn_groups, [&](std::size_t gb, std::size_t ge) {
        const uint32_t j0 = static_cast<uint32_t>(gb << 2u);
        const uint32_t j1 = std::min<uint32_t>(n_down, static_cast<uint32_t>(ge << 2u));
        uint32_t j = j0;
        for (; j + 4u <= j1; j += 4u) {
            const uint8_t* r0 = wdi_b + static_cast<std::size_t>(j + 0u) * rb_dn;
            const uint8_t* r1 = wdi_b + static_cast<std::size_t>(j + 1u) * rb_dn;
            const uint8_t* r2 = wdi_b + static_cast<std::size_t>(j + 2u) * rb_dn;
            const uint8_t* r3 = wdi_b + static_cast<std::size_t>(j + 3u) * rb_dn;
            if (M == 1u) {
                float d4[4];
                (void)vec_dot_q8_1_quant_x4_simd(DType::Q8_0, n_q8_ptr, r0, r1, r2, r3, HN, d4);
                for (uint32_t c = 0u; c < 4u; ++c) store_down(0u, j + c, d4[c]);
            } else {
                float d44[4][4];
                vec_dot_q8_0_q8_1_4x4(n_ptrs, M, r0, r1, r2, r3, HN, d44);
                for (uint32_t t = 0u; t < M; ++t) {
                    for (uint32_t c = 0u; c < 4u; ++c) store_down(t, j + c, d44[t][c]);
                }
            }
        }
        for (; j < j1; ++j) {
            const uint8_t* brow = wdi_b + static_cast<std::size_t>(j) * rb_dn;
            for (uint32_t t = 0u; t < M; ++t) {
                float dv = 0.0f;
                (void)vec_dot_q8_1_quant_simd(DType::Q8_0, n_ptrs[t], brow, HN, dv);
                store_down(t, j, dv);
            }
        }
    });

    for (uint32_t t = 0u; t < M; ++t) {
        quantize_row_q8_1(lo_ptr + static_cast<std::size_t>(t) * LR,
                          lo_q8_ptr + static_cast<std::size_t>(t) * nb_lr, LR);
    }

    // Stage 3: Fused W_up @ Q8_1(Lo) + sigmoid + HC mix with N_in -> X_out (eliminates Gate buffer).
    const std::size_t rb_up = dtype_nbytes(DType::Q8_0, LR);
    const auto* wup_b = static_cast<const uint8_t*>(w_up);
    const BlockQ8_1* lo_ptrs[4] = {
        lo_q8_ptr,
        lo_q8_ptr + static_cast<std::size_t>(M > 1u ? 1u : 0u) * nb_lr,
        lo_q8_ptr + static_cast<std::size_t>(M > 2u ? 2u : 0u) * nb_lr,
        lo_q8_ptr + static_cast<std::size_t>(M > 3u ? 3u : 0u) * nb_lr,
    };
    constexpr uint32_t kDimTile = 32u;
    const std::size_t n_tiles = (H + kDimTile - 1u) / kDimTile;
    pool.parallel_for(n_tiles, [&](std::size_t tb, std::size_t te) {
        const uint32_t d0 = static_cast<uint32_t>(tb * kDimTile);
        const uint32_t d1 = std::min<uint32_t>(H, static_cast<uint32_t>(te * kDimTile));
        if (HC == 4u) {
            for (uint32_t d = d0; d < d1; ++d) {
                const uint8_t* r0 = wup_b + static_cast<std::size_t>(d) * rb_up;
                const uint8_t* r1 = wup_b + static_cast<std::size_t>(H + d) * rb_up;
                const uint8_t* r2 = wup_b + static_cast<std::size_t>(2u * H + d) * rb_up;
                const uint8_t* r3 = wup_b + static_cast<std::size_t>(3u * H + d) * rb_up;
                if (M == 1u) {
                    float g4[4];
                    (void)vec_dot_q8_1_quant_x4_simd(DType::Q8_0, lo_q8_ptr, r0, r1, r2, r3, LR, g4);
                    const float mix = (1.0f / (1.0f + std::exp(-g4[0]))) * n_ptr[d]
                                    + (1.0f / (1.0f + std::exp(-g4[1]))) * n_ptr[H + d]
                                    + (1.0f / (1.0f + std::exp(-g4[2]))) * n_ptr[2u * H + d]
                                    + (1.0f / (1.0f + std::exp(-g4[3]))) * n_ptr[3u * H + d];
                    x_out[d] = mix * 0.25f;
                } else {
                    float g44[4][4];
                    vec_dot_q8_0_q8_1_4x4(lo_ptrs, M, r0, r1, r2, r3, LR, g44);
                    for (uint32_t t = 0u; t < M; ++t) {
                        const float* nt = n_ptr + static_cast<std::size_t>(t) * HN;
                        const float mix = (1.0f / (1.0f + std::exp(-g44[t][0]))) * nt[d]
                                        + (1.0f / (1.0f + std::exp(-g44[t][1]))) * nt[H + d]
                                        + (1.0f / (1.0f + std::exp(-g44[t][2]))) * nt[2u * H + d]
                                        + (1.0f / (1.0f + std::exp(-g44[t][3]))) * nt[3u * H + d];
                        x_out[static_cast<std::size_t>(t) * H + d] = mix * 0.25f;
                    }
                }
            }
        } else {
            for (uint32_t t = 0u; t < M; ++t) {
                const float* nt = n_ptr + static_cast<std::size_t>(t) * HN;
                float* xt = x_out + static_cast<std::size_t>(t) * H;
                for (uint32_t d = d0; d < d1; ++d) {
                    float mix = 0.0f;
                    for (uint32_t c = 0u; c < HC; ++c) {
                        float g = 0.0f;
                        (void)vec_dot_q8_1_quant_simd(DType::Q8_0, lo_ptrs[t],
                                                      wup_b + static_cast<std::size_t>(c * H + d) * rb_up, LR, g);
                        mix += (1.0f / (1.0f + std::exp(-g))) * nt[static_cast<std::size_t>(c) * H + d];
                    }
                    xt[d] = mix * inv_hc;
                }
            }
        }
    });
    return true;
#endif
}

void sigmoid_mul_f32(ThreadPool& pool, SimdLevel simd,
                     const float* gate, float* y, const SigmoidMulParams& p) {
    if (p.rows == 0u || p.cols == 0u) return;
    if (p.scalar_gate) {
        auto work = [&](std::size_t rb, std::size_t re) {
            for (std::size_t r = rb; r < re; ++r) {
                const float s = 1.0f / (1.0f + std::exp(-gate[r]));
                float* yr = y + r * p.cols;
#if SI_X86_64
                if (simd == SimdLevel::Avx512F) { scale_inplace_avx512(yr, s, p.cols); continue; }
                if (simd == SimdLevel::Avx2Fma) { scale_inplace_avx2(yr, s, p.cols); continue; }
#else
                (void)simd;
#endif
                for (uint32_t c = 0u; c < p.cols; ++c) yr[c] *= s;
            }
        };
        if (p.rows >= 4u && static_cast<std::size_t>(p.rows) * p.cols >= 8192u) pool.parallel_for(p.rows, work);
        else work(0u, p.rows);
        return;
    }
    const std::size_t n = static_cast<std::size_t>(p.rows) * p.cols;
    auto run_chunk = [&](std::size_t b, std::size_t e) {
        const std::size_t len = e - b;
#if SI_X86_64
        if (simd == SimdLevel::Avx512F) { sigmoid_mul_chunk_avx512(gate + b, y + b, len); return; }
        if (simd == SimdLevel::Avx2Fma) { sigmoid_mul_chunk_avx2(gate + b, y + b, len); return; }
#else
        (void)simd;
#endif
        for (std::size_t i = b; i < e; ++i) y[i] *= 1.0f / (1.0f + std::exp(-gate[i]));
    };
    if (n >= 4096u) {
        constexpr std::size_t kChunk = 1024u;
        const std::size_t n_chunks = (n + kChunk - 1u) / kChunk;
        pool.parallel_for(n_chunks, [&](std::size_t cb, std::size_t ce) {
            run_chunk(cb * kChunk, std::min(n, ce * kChunk));
        });
    } else {
        run_chunk(0u, n);
    }
}

} // namespace si::cpu
