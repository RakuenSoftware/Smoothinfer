#include "runtime/gdn.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define SI_GDN_X86_64 1
#else
#define SI_GDN_X86_64 0
#endif

#include "core/thread_pool.h"

namespace si {

namespace {

ThreadPool& default_gdn_pool() {
    static ThreadPool pool;
    return pool;
}

inline float silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

inline float sigmoid_f32(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

// Smooth-Radiance two-sided softplus (avoids overflow for large positive x).
inline float softplus_f32(float x) noexcept {
    if (x > 20.0f) return x;
    return x > 0.0f ? (x + std::log1p(std::exp(-x))) : std::log1p(std::exp(x));
}

inline void l2_norm_inplace(float* v, uint32_t n, float eps = 1e-6f) noexcept {
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; ++i) ss += v[i] * v[i];
    const float inv = 1.0f / std::sqrt(ss + eps);
    for (uint32_t i = 0; i < n; ++i) v[i] *= inv;
}

#if SI_GDN_X86_64 && (defined(__GNUC__) || defined(__clang__))
inline bool gdn_has_avx512f() noexcept {
    static const bool v = (__builtin_cpu_init(), __builtin_cpu_supports("avx512f") != 0);
    return v;
}
inline bool gdn_has_avx2_fma() noexcept {
    static const bool v = (__builtin_cpu_init(),
                           __builtin_cpu_supports("avx2") != 0 && __builtin_cpu_supports("fma") != 0);
    return v;
}

__attribute__((target("avx512f,fma")))
void gdn_step_rows_scalar_avx512(float* S, uint32_t hv, uint32_t hk,
                                 const float* kh_p, const float* vh_p, const float* qh,
                                 float decay, float beta, bool is_last, float* oh) noexcept {
    const __m512 vdec = _mm512_set1_ps(decay);
    for (uint32_t iv = 0; iv < hv; ++iv) {
        float* s_row = S + static_cast<std::size_t>(iv) * hk;
        __m512 p0 = _mm512_setzero_ps();
        uint32_t ik = 0u;
        for (; ik + 16u <= hk; ik += 16u) {
            p0 = _mm512_fmadd_ps(_mm512_loadu_ps(s_row + ik), _mm512_loadu_ps(kh_p + ik), p0);
        }
        float dot_sk = _mm512_reduce_add_ps(p0);
        for (; ik < hk; ++ik) dot_sk += s_row[ik] * kh_p[ik];

        const float delta = beta * (vh_p[iv] - decay * dot_sk);
        const __m512 vdel = _mm512_set1_ps(delta);
        if (is_last) {
            __m512 a0 = _mm512_setzero_ps();
            ik = 0u;
            for (; ik + 16u <= hk; ik += 16u) {
                const __m512 upd = _mm512_fmadd_ps(
                    vdel, _mm512_loadu_ps(kh_p + ik),
                    _mm512_mul_ps(_mm512_loadu_ps(s_row + ik), vdec));
                _mm512_storeu_ps(s_row + ik, upd);
                a0 = _mm512_fmadd_ps(upd, _mm512_loadu_ps(qh + ik), a0);
            }
            float acc = _mm512_reduce_add_ps(a0);
            for (; ik < hk; ++ik) {
                const float upd = s_row[ik] * decay + delta * kh_p[ik];
                s_row[ik] = upd;
                acc += upd * qh[ik];
            }
            oh[iv] = acc;
        } else {
            ik = 0u;
            for (; ik + 16u <= hk; ik += 16u) {
                const __m512 upd = _mm512_fmadd_ps(
                    vdel, _mm512_loadu_ps(kh_p + ik),
                    _mm512_mul_ps(_mm512_loadu_ps(s_row + ik), vdec));
                _mm512_storeu_ps(s_row + ik, upd);
            }
            for (; ik < hk; ++ik) s_row[ik] = s_row[ik] * decay + delta * kh_p[ik];
        }
    }
}

__attribute__((target("avx2,fma")))
static inline float hsum256_ps(__m256 v) noexcept {
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 s4 = _mm_add_ps(lo, hi);
    const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    return _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
}

__attribute__((target("avx2,fma")))
void gdn_step_rows_scalar_avx2(float* S, uint32_t hv, uint32_t hk,
                               const float* kh_p, const float* vh_p, const float* qh,
                               float decay, float beta, bool is_last, float* oh) noexcept {
    const __m256 vdec = _mm256_set1_ps(decay);
    for (uint32_t iv = 0; iv < hv; ++iv) {
        float* s_row = S + static_cast<std::size_t>(iv) * hk;
        __m256 p0 = _mm256_setzero_ps();
        __m256 p1 = _mm256_setzero_ps();
        uint32_t ik = 0u;
        for (; ik + 16u <= hk; ik += 16u) {
            p0 = _mm256_fmadd_ps(_mm256_loadu_ps(s_row + ik),      _mm256_loadu_ps(kh_p + ik),      p0);
            p1 = _mm256_fmadd_ps(_mm256_loadu_ps(s_row + ik + 8u), _mm256_loadu_ps(kh_p + ik + 8u), p1);
        }
        for (; ik + 8u <= hk; ik += 8u) {
            p0 = _mm256_fmadd_ps(_mm256_loadu_ps(s_row + ik), _mm256_loadu_ps(kh_p + ik), p0);
        }
        float dot_sk = hsum256_ps(_mm256_add_ps(p0, p1));
        for (; ik < hk; ++ik) dot_sk += s_row[ik] * kh_p[ik];

        const float delta = beta * (vh_p[iv] - decay * dot_sk);
        const __m256 vdel = _mm256_set1_ps(delta);
        if (is_last) {
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            ik = 0u;
            for (; ik + 16u <= hk; ik += 16u) {
                const __m256 u0 = _mm256_fmadd_ps(vdel, _mm256_loadu_ps(kh_p + ik),
                                                  _mm256_mul_ps(_mm256_loadu_ps(s_row + ik), vdec));
                const __m256 u1 = _mm256_fmadd_ps(vdel, _mm256_loadu_ps(kh_p + ik + 8u),
                                                  _mm256_mul_ps(_mm256_loadu_ps(s_row + ik + 8u), vdec));
                _mm256_storeu_ps(s_row + ik, u0);
                _mm256_storeu_ps(s_row + ik + 8u, u1);
                a0 = _mm256_fmadd_ps(u0, _mm256_loadu_ps(qh + ik), a0);
                a1 = _mm256_fmadd_ps(u1, _mm256_loadu_ps(qh + ik + 8u), a1);
            }
            for (; ik + 8u <= hk; ik += 8u) {
                const __m256 u0 = _mm256_fmadd_ps(vdel, _mm256_loadu_ps(kh_p + ik),
                                                  _mm256_mul_ps(_mm256_loadu_ps(s_row + ik), vdec));
                _mm256_storeu_ps(s_row + ik, u0);
                a0 = _mm256_fmadd_ps(u0, _mm256_loadu_ps(qh + ik), a0);
            }
            float acc = hsum256_ps(_mm256_add_ps(a0, a1));
            for (; ik < hk; ++ik) {
                const float upd = s_row[ik] * decay + delta * kh_p[ik];
                s_row[ik] = upd;
                acc += upd * qh[ik];
            }
            oh[iv] = acc;
        } else {
            ik = 0u;
            for (; ik + 16u <= hk; ik += 16u) {
                const __m256 u0 = _mm256_fmadd_ps(vdel, _mm256_loadu_ps(kh_p + ik),
                                                  _mm256_mul_ps(_mm256_loadu_ps(s_row + ik), vdec));
                const __m256 u1 = _mm256_fmadd_ps(vdel, _mm256_loadu_ps(kh_p + ik + 8u),
                                                  _mm256_mul_ps(_mm256_loadu_ps(s_row + ik + 8u), vdec));
                _mm256_storeu_ps(s_row + ik, u0);
                _mm256_storeu_ps(s_row + ik + 8u, u1);
            }
            for (; ik + 8u <= hk; ik += 8u) {
                const __m256 u0 = _mm256_fmadd_ps(vdel, _mm256_loadu_ps(kh_p + ik),
                                                  _mm256_mul_ps(_mm256_loadu_ps(s_row + ik), vdec));
                _mm256_storeu_ps(s_row + ik, u0);
            }
            for (; ik < hk; ++ik) s_row[ik] = s_row[ik] * decay + delta * kh_p[ik];
        }
    }
}
#endif

void gdn_step_rows_scalar_decay(float* S, uint32_t hv, uint32_t hk,
                                const float* kh_p, const float* vh_p, const float* qh,
                                float decay, float beta, bool is_last, float* oh) noexcept {
#if SI_GDN_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (gdn_has_avx512f()) {
        gdn_step_rows_scalar_avx512(S, hv, hk, kh_p, vh_p, qh, decay, beta, is_last, oh);
        return;
    }
    if (gdn_has_avx2_fma()) {
        gdn_step_rows_scalar_avx2(S, hv, hk, kh_p, vh_p, qh, decay, beta, is_last, oh);
        return;
    }
#endif
    for (uint32_t iv = 0; iv < hv; ++iv) {
        float* s_row = S + static_cast<std::size_t>(iv) * hk;
        float dot_sk = 0.0f;
        for (uint32_t ik = 0; ik < hk; ++ik) dot_sk += s_row[ik] * kh_p[ik];
        const float delta = beta * (vh_p[iv] - decay * dot_sk);
        float acc = 0.0f;
        for (uint32_t ik = 0; ik < hk; ++ik) {
            const float updated = s_row[ik] * decay + delta * kh_p[ik];
            s_row[ik] = updated;
            if (is_last) acc += updated * qh[ik];
        }
        if (is_last) oh[iv] = acc;
    }
}

void gdn_step_rows_ch_decay(float* S, uint32_t hv, uint32_t hk,
                            const float* kh_p, const float* vh_p, const float* qh,
                            const float* decay_vec, float beta, bool is_last, float* oh) noexcept {
    for (uint32_t iv = 0; iv < hv; ++iv) {
        float* s_row = S + static_cast<std::size_t>(iv) * hk;
        float pred = 0.0f;
        for (uint32_t ik = 0; ik < hk; ++ik) {
            const float decayed = s_row[ik] * decay_vec[ik];
            s_row[ik] = decayed;
            pred += decayed * kh_p[ik];
        }
        const float delta = beta * (vh_p[iv] - pred);
        float acc = 0.0f;
        for (uint32_t ik = 0; ik < hk; ++ik) {
            const float updated = s_row[ik] + delta * kh_p[ik];
            s_row[ik] = updated;
            if (is_last) acc += updated * qh[ik];
        }
        if (is_last) oh[iv] = acc;
    }
}

inline void apply_output_gate_norm(float* oh, uint32_t hv, uint32_t t, uint32_t vh,
                                   uint32_t n_v_heads, const GdnStepInputs& in) noexcept {
    const std::size_t z_stride = in.z_stride ? static_cast<std::size_t>(in.z_stride)
                                             : (static_cast<std::size_t>(n_v_heads) * hv);
    if (in.gate_before_norm) {
        if (in.z_gate) {
            const float* zh = in.z_gate + static_cast<std::size_t>(t) * z_stride + static_cast<std::size_t>(vh) * hv;
            for (uint32_t iv = 0; iv < hv; ++iv) {
                oh[iv] *= in.sigmoid_gate ? sigmoid_f32(zh[iv]) : silu_f32(zh[iv]);
            }
        }
        float ss = 0.0f;
        for (uint32_t iv = 0; iv < hv; ++iv) ss += oh[iv] * oh[iv];
        const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(hv) + in.norm_eps);
        const float* nw = in.norm_weight ? (in.norm_weight + static_cast<std::size_t>(vh) * hv) : nullptr;
        for (uint32_t iv = 0; iv < hv; ++iv) {
            oh[iv] = oh[iv] * inv_rms * (nw ? nw[iv] : 1.0f);
        }
        return;
    }
    if (in.norm_weight) {
        float ss = 0.0f;
        for (uint32_t iv = 0; iv < hv; ++iv) ss += oh[iv] * oh[iv];
        const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(hv) + in.norm_eps);
        for (uint32_t iv = 0; iv < hv; ++iv) {
            oh[iv] = oh[iv] * inv_rms * in.norm_weight[iv];
        }
    }
    if (in.z_gate) {
        const float* zh = in.z_gate + static_cast<std::size_t>(t) * z_stride + static_cast<std::size_t>(vh) * hv;
        if (in.sigmoid_gate) {
            for (uint32_t iv = 0; iv < hv; ++iv) oh[iv] *= sigmoid_f32(zh[iv]);
        } else {
            for (uint32_t iv = 0; iv < hv; ++iv) oh[iv] *= silu_f32(zh[iv]);
        }
    }
}

void prepare_qkv_conv_norm(float* conv_state, uint32_t conv_dim, uint32_t conv_kernel,
                           uint32_t nk, uint32_t nv, uint32_t hk, uint32_t hv,
                           const GdnStepInputs& in, uint32_t R,
                           float* q_all, float* k_all, float* v_all,
                           ThreadPool& pool) noexcept {
    const uint32_t T_len = in.seq_len;
    const uint32_t q_dim = nk * hk;
    const uint32_t k_dim = R * q_dim;
    const uint32_t v_dim = R * nv * hv;
    const uint32_t W = conv_kernel;
    const uint32_t hist_len = (W > 1u) ? (W - 1u) : 1u;
    const uint32_t qkv_stride = in.qkv_stride ? in.qkv_stride : conv_dim;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(hk));

    auto conv_slice = [&](std::size_t c_begin, std::size_t c_end) {
        for (std::size_t c = c_begin; c < c_end; ++c) {
            float* ch_hist = conv_state + c * hist_len;
            const float* w_c = in.conv_weight ? (in.conv_weight + c * W) : nullptr;
            const float bias = in.conv_bias ? in.conv_bias[c] : 0.0f;
            for (uint32_t t = 0; t < T_len; ++t) {
                const float x_val = in.qkv[static_cast<std::size_t>(t) * qkv_stride + c];
                float val = x_val;
                if (w_c) {
                    float acc = bias;
                    for (uint32_t j = 0; j + 1u < W; ++j) acc += ch_hist[j] * w_c[j];
                    acc += x_val * w_c[W - 1u];
                    if (W > 1u) {
                        for (uint32_t j = 0; j + 1u < hist_len; ++j) ch_hist[j] = ch_hist[j + 1u];
                        ch_hist[hist_len - 1u] = x_val;
                    }
                    val = acc;
                }
                val = silu_f32(val);
                if (c < q_dim) {
                    q_all[static_cast<std::size_t>(t) * q_dim + c] = val;
                } else if (c < q_dim + k_dim) {
                    k_all[static_cast<std::size_t>(t) * k_dim + (c - q_dim)] = val;
                } else {
                    v_all[static_cast<std::size_t>(t) * v_dim + (c - q_dim - k_dim)] = val;
                }
            }
        }
    };

    auto norm_slice = [&](std::size_t b, std::size_t e) {
        for (std::size_t idx = b; idx < e; ++idx) {
            const std::size_t t = idx / nk;
            const std::size_t kh = idx % nk;
            float* qh = q_all + (t * nk + kh) * hk;
            l2_norm_inplace(qh, hk, 1e-6f);
            for (uint32_t d = 0; d < hk; ++d) qh[d] *= q_scale;
            for (uint32_t step = 0; step < R; ++step) {
                float* kh_p = k_all + ((t * R + step) * nk + kh) * hk;
                l2_norm_inplace(kh_p, hk, 1e-6f);
            }
        }
    };

    if (T_len >= 4u) {
        pool.parallel_for(conv_dim, conv_slice);
        pool.parallel_for(static_cast<std::size_t>(T_len) * nk, norm_slice);
    } else {
        conv_slice(0u, conv_dim);
        norm_slice(0u, static_cast<std::size_t>(T_len) * nk);
    }
}

void gdn_sequential_impl(float* conv_state, float* ssm_state,
                         uint32_t conv_dim, uint32_t conv_kernel,
                         uint32_t nk, uint32_t nv, uint32_t hk, uint32_t hv,
                         const GdnStepInputs& in, float* out,
                         std::vector<float>& scratch_q,
                         std::vector<float>& scratch_k,
                         std::vector<float>& scratch_v,
                         ThreadPool& pool) noexcept {
    if (in.seq_len == 0 || nv == 0 || hk == 0 || hv == 0) return;

    const uint32_t T_len = in.seq_len;
    const uint32_t R = std::max<uint32_t>(1u, in.householder_count);
    const uint32_t q_dim = nk * hk;
    const uint32_t k_dim = R * q_dim;
    const uint32_t v_dim = nv * hv;
    const uint32_t v_all_dim = R * v_dim;
    const uint32_t kv_repeat = (nk > 0u) ? std::max<uint32_t>(1u, nv / nk) : 1u;
    const std::size_t beta_stride = in.beta_stride ? static_cast<std::size_t>(in.beta_stride)
                                                   : (static_cast<std::size_t>(R) * nv);
    const std::size_t alpha_stride = in.alpha_stride ? static_cast<std::size_t>(in.alpha_stride)
                                                     : static_cast<std::size_t>(nv);

    const std::size_t q_need = static_cast<std::size_t>(T_len) * q_dim;
    const std::size_t k_need = static_cast<std::size_t>(T_len) * k_dim;
    const std::size_t v_need = static_cast<std::size_t>(T_len) * v_all_dim;
    if (scratch_q.size() < q_need) scratch_q.resize(q_need);
    if (scratch_k.size() < k_need) scratch_k.resize(k_need);
    if (scratch_v.size() < v_need) scratch_v.resize(v_need);
    float* q_all = scratch_q.data();
    float* k_all = scratch_k.data();
    float* v_all = scratch_v.data();

    prepare_qkv_conv_norm(conv_state, conv_dim, conv_kernel, nk, nv, hk, hv, in, R, q_all, k_all, v_all, pool);

    const bool kda_ch = (in.channel_wise_decay && in.alpha != nullptr);
    auto head_slice = [&](std::size_t vh_begin, std::size_t vh_end) {
        float stack_decay[512];
        std::vector<float> heap_decay;
        float* decay_vec = stack_decay;
        if (kda_ch && hk > 512u) {
            heap_decay.resize(hk);
            decay_vec = heap_decay.data();
        }
        for (std::size_t vh_sz = vh_begin; vh_sz < vh_end; ++vh_sz) {
            const uint32_t vh = static_cast<uint32_t>(vh_sz);
            const uint32_t kh = (in.tiled_v_heads && nk > 0u) ? (vh % nk) : (vh / kv_repeat);
            const float neg_a_exp = in.a_log
                ? (in.a_is_neg_exp ? in.a_log[vh] : -std::exp(in.a_log[vh]))
                : -1.0f;
            float* S = ssm_state + static_cast<std::size_t>(vh) * hv * hk;

            for (uint32_t t = 0; t < T_len; ++t) {
                const float* qh = q_all + (static_cast<std::size_t>(t) * nk + kh) * hk;
                const float* v_t = v_all + static_cast<std::size_t>(t) * v_all_dim;
                float* oh = out + (static_cast<std::size_t>(t) * nv + vh) * hv;

                float decay0 = 1.0f;
                if (kda_ch) {
                    const float* a_row = in.alpha + (static_cast<std::size_t>(t) * nv + vh) * hk;
                    for (uint32_t ik = 0; ik < hk; ++ik) {
                        const float bias_v = in.dt_bias
                            ? (in.dt_bias_per_channel ? in.dt_bias[static_cast<std::size_t>(vh) * hk + ik] : in.dt_bias[vh])
                            : 0.0f;
                        float g = neg_a_exp * softplus_f32(a_row[ik] + bias_v);
                        if (in.decay_min < 0.0f) g = std::clamp(g, in.decay_min, 0.0f);
                        decay_vec[ik] = std::exp(g);
                    }
                } else if (in.alpha) {
                    const float a_val = in.alpha[static_cast<std::size_t>(t) * alpha_stride + vh];
                    const float bias_v = in.dt_bias ? in.dt_bias[vh] : 0.0f;
                    float g = neg_a_exp * softplus_f32(a_val + bias_v);
                    if (in.decay_min < 0.0f) g = std::clamp(g, in.decay_min, 0.0f);
                    decay0 = std::exp(g);
                }

                for (uint32_t step = 0; step < R; ++step) {
                    const float decay = (step == 0u) ? decay0 : 1.0f;
                    const bool use_ch_decay = (kda_ch && step == 0u);
                    const float* kh_p = k_all + ((static_cast<std::size_t>(t) * R + step) * nk + kh) * hk;
                    const float* vh_p = v_t + (static_cast<std::size_t>(step) * nv + vh) * hv;
                    const float beta = in.beta_in
                        ? sigmoid_f32(in.beta_in[static_cast<std::size_t>(t) * beta_stride + static_cast<std::size_t>(step) * nv + vh])
                        : 1.0f;
                    const bool is_last = (step + 1u == R);

                    if (use_ch_decay) {
                        gdn_step_rows_ch_decay(S, hv, hk, kh_p, vh_p, qh, decay_vec, beta, is_last, oh);
                    } else {
                        gdn_step_rows_scalar_decay(S, hv, hk, kh_p, vh_p, qh, decay, beta, is_last, oh);
                    }
                }

                if (in.norm_weight || in.z_gate) {
                    apply_output_gate_norm(oh, hv, t, vh, nv, in);
                }
            }
        }
    };

    if (nv >= 4u && static_cast<std::size_t>(nv) * hv * hk >= 16384u) {
        pool.parallel_for(nv, head_slice);
    } else {
        head_slice(0u, nv);
    }
}

void gdn_chunked_impl(float* conv_state, float* ssm_state,
                      uint32_t conv_dim, uint32_t conv_kernel,
                      uint32_t nk, uint32_t nv, uint32_t hk, uint32_t hv,
                      const GdnStepInputs& in, float* out,
                      uint32_t chunk_size, ThreadPool& pool) noexcept {
    if (in.seq_len == 0 || nv == 0 || hk == 0 || hv == 0) return;
    if (chunk_size == 0) chunk_size = 64u;
    chunk_size = std::min<uint32_t>(chunk_size, 64u);

    const uint32_t T_len = in.seq_len;
    const uint32_t q_dim = nk * hk;
    const uint32_t k_dim = q_dim;
    const uint32_t v_dim = nv * hv;
    const uint32_t kv_repeat = (nk > 0u) ? std::max<uint32_t>(1u, nv / nk) : 1u;
    const std::size_t beta_stride = in.beta_stride ? static_cast<std::size_t>(in.beta_stride)
                                                   : static_cast<std::size_t>(nv);
    const std::size_t alpha_stride = in.alpha_stride ? static_cast<std::size_t>(in.alpha_stride)
                                                     : static_cast<std::size_t>(nv);

    std::vector<float> q_all(static_cast<std::size_t>(T_len) * q_dim);
    std::vector<float> k_all(static_cast<std::size_t>(T_len) * k_dim);
    std::vector<float> v_all(static_cast<std::size_t>(T_len) * v_dim);
    prepare_qkv_conv_norm(conv_state, conv_dim, conv_kernel, nk, nv, hk, hv, in, 1u,
                          q_all.data(), k_all.data(), v_all.data(), pool);

    pool.parallel_for(nv, [&](std::size_t vh_begin, std::size_t vh_end) {
        std::vector<float> G(chunk_size);
        std::vector<float> beta(chunk_size);
        std::vector<float> A(static_cast<std::size_t>(chunk_size) * chunk_size);
        std::vector<float> Tmat(static_cast<std::size_t>(chunk_size) * chunk_size);
        std::vector<float> U_raw(static_cast<std::size_t>(chunk_size) * hv);
        std::vector<float> W_raw(static_cast<std::size_t>(chunk_size) * hk);
        std::vector<float> U_tilde(static_cast<std::size_t>(chunk_size) * hv);
        std::vector<float> W_tilde(static_cast<std::size_t>(chunk_size) * hk);
        std::vector<float> Delta(static_cast<std::size_t>(chunk_size) * hv);
        std::vector<float> QK(static_cast<std::size_t>(chunk_size) * chunk_size);

        for (std::size_t vh_sz = vh_begin; vh_sz < vh_end; ++vh_sz) {
            const uint32_t vh = static_cast<uint32_t>(vh_sz);
            const uint32_t kh = (in.tiled_v_heads && nk > 0u) ? (vh % nk) : (vh / kv_repeat);
            const float bias_v = in.dt_bias ? in.dt_bias[vh] : 0.0f;
            const float neg_a_exp = in.a_log
                ? (in.a_is_neg_exp ? in.a_log[vh] : -std::exp(in.a_log[vh]))
                : -1.0f;
            float* S = ssm_state + static_cast<std::size_t>(vh) * hv * hk;

            for (uint32_t t0 = 0; t0 < T_len; t0 += chunk_size) {
                const uint32_t C = std::min<uint32_t>(chunk_size, T_len - t0);

                float g_run = 0.0f;
                for (uint32_t i = 0; i < C; ++i) {
                    const uint32_t t = t0 + i;
                    float g_t = 0.0f;
                    if (in.alpha) {
                        g_t = neg_a_exp * softplus_f32(in.alpha[static_cast<std::size_t>(t) * alpha_stride + vh] + bias_v);
                    }
                    g_run += g_t;
                    G[i] = g_run;
                    beta[i] = in.beta_in
                        ? sigmoid_f32(in.beta_in[static_cast<std::size_t>(t) * beta_stride + vh])
                        : 1.0f;
                }

                std::fill(A.begin(), A.begin() + static_cast<std::size_t>(C) * C, 0.0f);
                for (uint32_t i = 1; i < C; ++i) {
                    const float* ki = k_all.data() + (static_cast<std::size_t>(t0 + i) * nk + kh) * hk;
                    for (uint32_t j = 0; j < i; ++j) {
                        const float* kj = k_all.data() + (static_cast<std::size_t>(t0 + j) * nk + kh) * hk;
                        float dot = 0.0f;
                        for (uint32_t d = 0; d < hk; ++d) dot += ki[d] * kj[d];
                        A[static_cast<std::size_t>(i) * C + j] = beta[i] * std::exp(G[i] - G[j]) * dot;
                    }
                }

                std::fill(Tmat.begin(), Tmat.begin() + static_cast<std::size_t>(C) * C, 0.0f);
                for (uint32_t i = 0; i < C; ++i) {
                    Tmat[static_cast<std::size_t>(i) * C + i] = 1.0f;
                    for (uint32_t j = 0; j < i; ++j) {
                        float s = 0.0f;
                        for (uint32_t m = j; m < i; ++m) {
                            s += A[static_cast<std::size_t>(i) * C + m] *
                                 Tmat[static_cast<std::size_t>(m) * C + j];
                        }
                        Tmat[static_cast<std::size_t>(i) * C + j] = -s;
                    }
                }

                for (uint32_t i = 0; i < C; ++i) {
                    const float b = beta[i];
                    const float bw = b * std::exp(G[i]);
                    const float* vi = v_all.data() + (static_cast<std::size_t>(t0 + i) * nv + vh) * hv;
                    const float* ki = k_all.data() + (static_cast<std::size_t>(t0 + i) * nk + kh) * hk;
                    float* ur = U_raw.data() + static_cast<std::size_t>(i) * hv;
                    float* wr = W_raw.data() + static_cast<std::size_t>(i) * hk;
                    for (uint32_t d = 0; d < hv; ++d) ur[d] = b * vi[d];
                    for (uint32_t d = 0; d < hk; ++d) wr[d] = bw * ki[d];
                }

                for (uint32_t i = 0; i < C; ++i) {
                    float* ut = U_tilde.data() + static_cast<std::size_t>(i) * hv;
                    float* wt = W_tilde.data() + static_cast<std::size_t>(i) * hk;
                    std::fill(ut, ut + hv, 0.0f);
                    std::fill(wt, wt + hk, 0.0f);
                    for (uint32_t j = 0; j <= i; ++j) {
                        const float tij = Tmat[static_cast<std::size_t>(i) * C + j];
                        const float* ur = U_raw.data() + static_cast<std::size_t>(j) * hv;
                        const float* wr = W_raw.data() + static_cast<std::size_t>(j) * hk;
                        for (uint32_t d = 0; d < hv; ++d) ut[d] += tij * ur[d];
                        for (uint32_t d = 0; d < hk; ++d) wt[d] += tij * wr[d];
                    }
                }

                for (uint32_t i = 0; i < C; ++i) {
                    const float* ut = U_tilde.data() + static_cast<std::size_t>(i) * hv;
                    const float* wt = W_tilde.data() + static_cast<std::size_t>(i) * hk;
                    float* di = Delta.data() + static_cast<std::size_t>(i) * hv;
                    for (uint32_t iv = 0; iv < hv; ++iv) {
                        const float* s_row = S + static_cast<std::size_t>(iv) * hk;
                        float dot = 0.0f;
                        for (uint32_t ik = 0; ik < hk; ++ik) dot += wt[ik] * s_row[ik];
                        di[iv] = ut[iv] - dot;
                    }
                }

                for (uint32_t i = 0; i < C; ++i) {
                    const float* qi = q_all.data() + (static_cast<std::size_t>(t0 + i) * nk + kh) * hk;
                    for (uint32_t j = 0; j <= i; ++j) {
                        const float* kj = k_all.data() + (static_cast<std::size_t>(t0 + j) * nk + kh) * hk;
                        float dot = 0.0f;
                        for (uint32_t d = 0; d < hk; ++d) dot += qi[d] * kj[d];
                        QK[static_cast<std::size_t>(i) * C + j] = std::exp(G[i] - G[j]) * dot;
                    }
                }

                for (uint32_t i = 0; i < C; ++i) {
                    const uint32_t t = t0 + i;
                    const float* qi = q_all.data() + (static_cast<std::size_t>(t) * nk + kh) * hk;
                    const float eg = std::exp(G[i]);
                    float* oh = out + (static_cast<std::size_t>(t) * nv + vh) * hv;
                    for (uint32_t iv = 0; iv < hv; ++iv) {
                        const float* s_row = S + static_cast<std::size_t>(iv) * hk;
                        float inter = 0.0f;
                        for (uint32_t ik = 0; ik < hk; ++ik) inter += s_row[ik] * qi[ik];
                        float intra = 0.0f;
                        for (uint32_t j = 0; j <= i; ++j) {
                            intra += QK[static_cast<std::size_t>(i) * C + j] *
                                     Delta[static_cast<std::size_t>(j) * hv + iv];
                        }
                        oh[iv] = eg * inter + intra;
                    }
                    if (in.norm_weight || in.z_gate) {
                        apply_output_gate_norm(oh, hv, t, vh, nv, in);
                    }
                }

                const float g_end = G[C - 1u];
                const float decay_end = std::exp(g_end);
                for (uint32_t iv = 0; iv < hv; ++iv) {
                    float* s_row = S + static_cast<std::size_t>(iv) * hk;
                    for (uint32_t ik = 0; ik < hk; ++ik) s_row[ik] *= decay_end;
                }
                for (uint32_t j = 0; j < C; ++j) {
                    const float w_j = std::exp(g_end - G[j]);
                    const float* dj = Delta.data() + static_cast<std::size_t>(j) * hv;
                    const float* kj = k_all.data() + (static_cast<std::size_t>(t0 + j) * nk + kh) * hk;
                    for (uint32_t iv = 0; iv < hv; ++iv) {
                        const float scale_iv = w_j * dj[iv];
                        float* s_row = S + static_cast<std::size_t>(iv) * hk;
                        for (uint32_t ik = 0; ik < hk; ++ik) s_row[ik] += scale_iv * kj[ik];
                    }
                }
            }
        }
    });
}

} // namespace

void gdn_step_sequential_f32(GdnLayerState& st, const GdnStepInputs& in, float* out) noexcept {
    gdn_sequential_impl(st.conv_state.data(), st.ssm_state.data(),
                        st.conv_dim, st.conv_kernel, st.n_k_heads, st.n_v_heads,
                        st.head_k_dim, st.head_v_dim, in, out,
                        st.scratch_q, st.scratch_k, st.scratch_conv, default_gdn_pool());
}

void gdn_prefill_chunked_f32(GdnLayerState& st, const GdnStepInputs& in, float* out,
                             uint32_t chunk_size) noexcept {
    if (in.householder_count > 1u || in.gate_before_norm || in.decay_min < 0.0f || in.channel_wise_decay) {
        gdn_step_sequential_f32(st, in, out);
        return;
    }
    gdn_chunked_impl(st.conv_state.data(), st.ssm_state.data(),
                     st.conv_dim, st.conv_kernel, st.n_k_heads, st.n_v_heads,
                     st.head_k_dim, st.head_v_dim, in, out, chunk_size, default_gdn_pool());
}

void gdn_step_f32(GdnLayerState& st, const GdnStepInputs& in, float* out) noexcept {
    if (in.seq_len >= 16u && in.householder_count <= 1u && !in.gate_before_norm && in.decay_min == 0.0f && !in.channel_wise_decay) {
        gdn_prefill_chunked_f32(st, in, out, 64u);
    } else {
        gdn_step_sequential_f32(st, in, out);
    }
}

void gdn_step_raw_f32(float* conv_state, float* ssm_state,
                      uint32_t conv_dim, uint32_t conv_kernel,
                      uint32_t n_k_heads, uint32_t n_v_heads,
                      uint32_t head_k_dim, uint32_t head_v_dim,
                      const GdnStepInputs& in, float* out,
                      ThreadPool* pool) noexcept {
    ThreadPool& tp = pool ? *pool : default_gdn_pool();
    if (in.seq_len >= 16u && in.householder_count <= 1u && !in.gate_before_norm && in.decay_min == 0.0f && !in.channel_wise_decay) {
        gdn_chunked_impl(conv_state, ssm_state, conv_dim, conv_kernel,
                         n_k_heads, n_v_heads, head_k_dim, head_v_dim, in, out, 64u, tp);
    } else {
        static thread_local std::vector<float> tl_q, tl_k, tl_v;
        gdn_sequential_impl(conv_state, ssm_state, conv_dim, conv_kernel,
                            n_k_heads, n_v_heads, head_k_dim, head_v_dim, in, out,
                            tl_q, tl_k, tl_v, tp);
    }
}

} // namespace si
