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


float dot_f32(SimdLevel simd, const float* a, const float* b, uint32_t n) noexcept {
    return dispatch_dot(simd, a, b, n);
}

float exp_sum_sub_inplace(SimdLevel simd, float* s, uint32_t n, float max_s) noexcept {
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
                    float s4[4];
                    fast_sigmoid_x4(g4, s4);
                    const float mix = s4[0] * n_ptr[d] + s4[1] * n_ptr[H + d]
                                    + s4[2] * n_ptr[2u * H + d] + s4[3] * n_ptr[3u * H + d];
                    x_out[d] = mix * 0.25f;
                } else {
                    float g44[4][4];
                    vec_dot_q8_0_q8_1_4x4(lo_ptrs, M, r0, r1, r2, r3, LR, g44);
                    for (uint32_t t = 0u; t < M; ++t) {
                        const float* nt = n_ptr + static_cast<std::size_t>(t) * HN;
                        float s4[4];
                        fast_sigmoid_x4(g44[t], s4);
                        const float mix = s4[0] * nt[d] + s4[1] * nt[H + d]
                                        + s4[2] * nt[2u * H + d] + s4[3] * nt[3u * H + d];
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
