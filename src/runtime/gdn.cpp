#include "runtime/gdn.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "core/thread_pool.h"

namespace si {

namespace {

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

inline void apply_output_gate_norm(float* oh, uint32_t hv, uint32_t t, uint32_t vh,
                                   uint32_t n_v_heads, const GdnStepInputs& in) noexcept {
    if (in.gate_before_norm) {
        if (in.z_gate) {
            const float* zh = in.z_gate + (static_cast<std::size_t>(t) * n_v_heads + vh) * hv;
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
        const float* zh = in.z_gate + (static_cast<std::size_t>(t) * n_v_heads + vh) * hv;
        if (in.sigmoid_gate) {
            for (uint32_t iv = 0; iv < hv; ++iv) {
                oh[iv] *= sigmoid_f32(zh[iv]);
            }
        } else {
            for (uint32_t iv = 0; iv < hv; ++iv) {
                oh[iv] *= silu_f32(zh[iv]);
            }
        }
    }
}

} // namespace

void gdn_step_sequential_f32(GdnLayerState& st, const GdnStepInputs& in, float* out) noexcept {
    if (in.seq_len == 0 || st.n_v_heads == 0 || st.head_k_dim == 0 || st.head_v_dim == 0) return;

    const uint32_t R = std::max<uint32_t>(1u, in.householder_count);
    const uint32_t q_dim = st.n_k_heads * st.head_k_dim;
    const uint32_t k_dim = R * q_dim;
    const uint32_t v_dim = st.n_v_heads * st.head_v_dim;
    const uint32_t W = st.conv_kernel;
    const uint32_t hist_len = (W > 1u) ? (W - 1u) : 1u;
    const uint32_t kv_repeat = (st.n_k_heads > 0) ? std::max<uint32_t>(1u, st.n_v_heads / st.n_k_heads) : 1u;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(st.head_k_dim));

    if (st.scratch_conv.size() < st.conv_dim) st.scratch_conv.resize(st.conv_dim);
    if (st.scratch_q.size() < q_dim) st.scratch_q.resize(q_dim);
    if (st.scratch_k.size() < k_dim) st.scratch_k.resize(k_dim);
    if (st.scratch_v_pred.size() < st.head_v_dim) st.scratch_v_pred.resize(st.head_v_dim);
    if (in.channel_wise_decay && st.scratch_decay.size() < st.head_k_dim) st.scratch_decay.resize(st.head_k_dim);
    float* conv_out = st.scratch_conv.data();
    float* q_buf = st.scratch_q.data();
    float* k_buf = st.scratch_k.data();
    float* v_pred = st.scratch_v_pred.data();
    float* decay_vec = st.scratch_decay.data();

    for (uint32_t t = 0; t < in.seq_len; ++t) {
        const float* x_t = in.qkv + static_cast<std::size_t>(t) * st.conv_dim;

        // 1. Causal depthwise 1D convolution + SiLU activation, updating rolling conv_state.
        if (in.conv_weight) {
            for (uint32_t c = 0; c < st.conv_dim; ++c) {
                float* ch_hist = st.conv_state.data() + static_cast<std::size_t>(c) * hist_len;
                const float* w_c = in.conv_weight + static_cast<std::size_t>(c) * W;
                float acc = in.conv_bias ? in.conv_bias[c] : 0.0f;
                for (uint32_t j = 0; j + 1u < W; ++j) {
                    acc += ch_hist[j] * w_c[j];
                }
                acc += x_t[c] * w_c[W - 1u];
                if (W > 1u) {
                    for (uint32_t j = 0; j + 1u < hist_len; ++j) ch_hist[j] = ch_hist[j + 1u];
                    ch_hist[hist_len - 1u] = x_t[c];
                }
                conv_out[c] = silu_f32(acc);
            }
        } else {
            for (uint32_t c = 0; c < st.conv_dim; ++c) conv_out[c] = silu_f32(x_t[c]);
        }

        // 2. Split Q, K[R], V[R] and L2-normalize Q and each K[step] per head.
        std::memcpy(q_buf, conv_out, q_dim * sizeof(float));
        std::memcpy(k_buf, conv_out + q_dim, k_dim * sizeof(float));
        const float* v_t = conv_out + q_dim + k_dim;

        for (uint32_t kh = 0; kh < st.n_k_heads; ++kh) {
            float* qh = q_buf + static_cast<std::size_t>(kh) * st.head_k_dim;
            l2_norm_inplace(qh, st.head_k_dim, 1e-6f);
            for (uint32_t d = 0; d < st.head_k_dim; ++d) qh[d] *= q_scale;
            for (uint32_t step = 0; step < R; ++step) {
                float* kh_p = k_buf + (static_cast<std::size_t>(step) * st.n_k_heads + kh) * st.head_k_dim;
                l2_norm_inplace(kh_p, st.head_k_dim, 1e-6f);
            }
        }

        // 3. Per-v-head gated delta-rule / KDA channel-wise decay / Householder DeltaProduct recurrent update.
        float* o_t = out + static_cast<std::size_t>(t) * v_dim;
        for (uint32_t vh = 0; vh < st.n_v_heads; ++vh) {
            const uint32_t kh = (in.tiled_v_heads && st.n_k_heads > 0) ? (vh % st.n_k_heads) : (vh / kv_repeat);
            const float* qh = q_buf + static_cast<std::size_t>(kh) * st.head_k_dim;

            const float neg_a_exp = in.a_log
                ? (in.a_is_neg_exp ? in.a_log[vh] : -std::exp(in.a_log[vh]))
                : -1.0f;
            float decay0 = 1.0f;
            const bool kda_ch = (in.channel_wise_decay && in.alpha != nullptr);
            if (kda_ch) {
                const float* a_row = in.alpha + (static_cast<std::size_t>(t) * st.n_v_heads + vh) * st.head_k_dim;
                for (uint32_t ik = 0; ik < st.head_k_dim; ++ik) {
                    const float bias_v = in.dt_bias
                        ? (in.dt_bias_per_channel ? in.dt_bias[static_cast<std::size_t>(vh) * st.head_k_dim + ik] : in.dt_bias[vh])
                        : 0.0f;
                    float g = neg_a_exp * softplus_f32(a_row[ik] + bias_v);
                    if (in.decay_min < 0.0f) g = std::clamp(g, in.decay_min, 0.0f);
                    decay_vec[ik] = std::exp(g);
                }
            } else if (in.alpha) {
                const float a_val = in.alpha[static_cast<std::size_t>(t) * st.n_v_heads + vh];
                const float bias_v = in.dt_bias ? in.dt_bias[vh] : 0.0f;
                float g = neg_a_exp * softplus_f32(a_val + bias_v);
                if (in.decay_min < 0.0f) g = std::clamp(g, in.decay_min, 0.0f);
                decay0 = std::exp(g);
            }

            float* S = st.ssm_state.data() +
                       static_cast<std::size_t>(vh) * st.head_v_dim * st.head_k_dim;
            float* oh = o_t + static_cast<std::size_t>(vh) * st.head_v_dim;

            for (uint32_t step = 0; step < R; ++step) {
                const float decay = (step == 0u) ? decay0 : 1.0f;
                const bool use_ch_decay = (kda_ch && step == 0u);
                const float* kh_p = k_buf + (static_cast<std::size_t>(step) * st.n_k_heads + kh) * st.head_k_dim;
                const float* vh_p = v_t + (static_cast<std::size_t>(step) * st.n_v_heads + vh) * st.head_v_dim;
                const float beta = in.beta_in
                    ? sigmoid_f32(in.beta_in[(static_cast<std::size_t>(t) * R + step) * st.n_v_heads + vh])
                    : 1.0f;

                for (uint32_t iv = 0; iv < st.head_v_dim; ++iv) {
                    float* s_row = S + static_cast<std::size_t>(iv) * st.head_k_dim;
                    float pred = 0.0f;
                    if (use_ch_decay) {
                        for (uint32_t ik = 0; ik < st.head_k_dim; ++ik) {
                            const float decayed = s_row[ik] * decay_vec[ik];
                            s_row[ik] = decayed;
                            pred += decayed * kh_p[ik];
                        }
                    } else {
                        for (uint32_t ik = 0; ik < st.head_k_dim; ++ik) {
                            const float decayed = s_row[ik] * decay;
                            s_row[ik] = decayed;
                            pred += decayed * kh_p[ik];
                        }
                    }
                    v_pred[iv] = pred;
                }

                const bool is_last = (step + 1u == R);
                for (uint32_t iv = 0; iv < st.head_v_dim; ++iv) {
                    float* s_row = S + static_cast<std::size_t>(iv) * st.head_k_dim;
                    const float delta = beta * (vh_p[iv] - v_pred[iv]);
                    float acc = 0.0f;
                    for (uint32_t ik = 0; ik < st.head_k_dim; ++ik) {
                        const float updated = s_row[ik] + delta * kh_p[ik];
                        s_row[ik] = updated;
                        if (is_last) acc += updated * qh[ik];
                    }
                    if (is_last) oh[iv] = acc;
                }
            }

            if (in.norm_weight || in.z_gate) {
                apply_output_gate_norm(oh, st.head_v_dim, t, vh, st.n_v_heads, in);
            }
        }
    }
}

void gdn_prefill_chunked_f32(GdnLayerState& st, const GdnStepInputs& in, float* out,
                             uint32_t chunk_size) noexcept {
    if (in.seq_len == 0 || st.n_v_heads == 0 || st.head_k_dim == 0 || st.head_v_dim == 0) return;
    if (in.householder_count > 1u || in.gate_before_norm || in.decay_min < 0.0f || in.channel_wise_decay) {
        gdn_step_sequential_f32(st, in, out);
        return;
    }
    if (chunk_size == 0) chunk_size = 64u;
    chunk_size = std::min<uint32_t>(chunk_size, 64u);

    const uint32_t T_len = in.seq_len;
    const uint32_t hk = st.head_k_dim;
    const uint32_t hv = st.head_v_dim;
    const uint32_t nk = st.n_k_heads;
    const uint32_t nv = st.n_v_heads;
    const uint32_t q_dim = nk * hk;
    const uint32_t k_dim = q_dim;
    const uint32_t v_dim = nv * hv;
    const uint32_t W = st.conv_kernel;
    const uint32_t hist_len = (W > 1u) ? (W - 1u) : 1u;
    const uint32_t kv_repeat = (nk > 0u) ? std::max<uint32_t>(1u, nv / nk) : 1u;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(hk));

    // Phase 1: Parallel channel-wise causal conv1d + SiLU across all T tokens -> q_all, k_all, v_all.
    std::vector<float> q_all(static_cast<std::size_t>(T_len) * q_dim);
    std::vector<float> k_all(static_cast<std::size_t>(T_len) * k_dim);
    std::vector<float> v_all(static_cast<std::size_t>(T_len) * v_dim);

    auto conv_slice = [&](std::size_t c_begin, std::size_t c_end) {
        for (std::size_t c = c_begin; c < c_end; ++c) {
            float* ch_hist = st.conv_state.data() + c * hist_len;
            const float* w_c = in.conv_weight ? (in.conv_weight + c * W) : nullptr;
            const float bias = in.conv_bias ? in.conv_bias[c] : 0.0f;

            for (uint32_t t = 0; t < T_len; ++t) {
                const float x_val = in.qkv[static_cast<std::size_t>(t) * st.conv_dim + c];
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
    static ThreadPool gdn_pool;
    gdn_pool.parallel_for(st.conv_dim, conv_slice);

    // Phase 2: L2-normalize Q and K per (token, k_head) and scale Q by 1/sqrt(head_k_dim).
    gdn_pool.parallel_for(static_cast<std::size_t>(T_len) * nk, [&](std::size_t b, std::size_t e) {
        for (std::size_t idx = b; idx < e; ++idx) {
            float* qh = q_all.data() + idx * hk;
            float* kh = k_all.data() + idx * hk;
            l2_norm_inplace(qh, hk, 1e-6f);
            l2_norm_inplace(kh, hk, 1e-6f);
            for (uint32_t d = 0; d < hk; ++d) qh[d] *= q_scale;
        }
    });

    // Phase 3: Head-parallel WY-representation chunked scan across n_v_heads!
    // For each chunk of C tokens:
    //   1. G_i = sum_{j=0..i} g_j (cumulative log-decay within chunk)
    //   2. Strict lower-triangular A_{i,j} = beta_i * exp(G_i - G_j) * (k_i . k_j)  (j < i)
    //   3. Solve (I + A) T = I -> unit lower-triangular inverse T = (I + A)^{-1}
    //   4. U_tilde = T * (beta * V),  W_tilde = T * (beta * exp(G) * K)
    //   5. Delta = U_tilde - W_tilde * S^T
    //   6. O_i = exp(G_i) * (S * q_i) + sum_{j<=i} exp(G_i - G_j) * (q_i . k_j) * Delta_j
    //   7. S <- exp(G_{C-1}) * S + sum_{j=0..C-1} exp(G_{C-1} - G_j) * Delta_j * k_j^T
    gdn_pool.parallel_for(nv, [&](std::size_t vh_begin, std::size_t vh_end) {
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
            float* S = st.ssm_state.data() + static_cast<std::size_t>(vh) * hv * hk;

            for (uint32_t t0 = 0; t0 < T_len; t0 += chunk_size) {
                const uint32_t C = std::min<uint32_t>(chunk_size, T_len - t0);

                // 3a. Cumulative log-decay G[i] and learning rate beta[i]
                float g_run = 0.0f;
                for (uint32_t i = 0; i < C; ++i) {
                    const uint32_t t = t0 + i;
                    float g_t = 0.0f;
                    if (in.alpha) {
                        g_t = neg_a_exp * softplus_f32(in.alpha[static_cast<std::size_t>(t) * nv + vh] + bias_v);
                    }
                    g_run += g_t;
                    G[i] = g_run;
                    beta[i] = in.beta_in
                        ? sigmoid_f32(in.beta_in[static_cast<std::size_t>(t) * nv + vh])
                        : 1.0f;
                }

                // 3b. Build strict lower-triangular A_{i,j} = beta_i * exp(G_i - G_j) * (k_i . k_j)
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

                // 3c. Invert unit lower-triangular (I + A) -> Tmat via forward substitution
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

                // 3d. Form U_raw[i] = beta[i] * v[i], W_raw[i] = beta[i] * exp(G[i]) * k[i]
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

                // 3e. Apply Tmat: U_tilde = Tmat @ U_raw, W_tilde = Tmat @ W_raw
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

                // 3f. Delta = U_tilde - W_tilde @ S^T  (S is [hv, hk])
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

                // 3g. Causal intra-chunk attention scores QK[i, j] = exp(G_i - G_j) * (q_i . k_j) (j <= i)
                for (uint32_t i = 0; i < C; ++i) {
                    const float* qi = q_all.data() + (static_cast<std::size_t>(t0 + i) * nk + kh) * hk;
                    for (uint32_t j = 0; j <= i; ++j) {
                        const float* kj = k_all.data() + (static_cast<std::size_t>(t0 + j) * nk + kh) * hk;
                        float dot = 0.0f;
                        for (uint32_t d = 0; d < hk; ++d) dot += qi[d] * kj[d];
                        QK[static_cast<std::size_t>(i) * C + j] = std::exp(G[i] - G[j]) * dot;
                    }
                }

                // 3h. Output O[i] = exp(G_i) * (S @ q_i) + sum_{j<=i} QK[i,j] * Delta[j]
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

                // 3i. Inter-chunk recurrent state update:
                //     S <- exp(G_{C-1}) * S + sum_{j=0..C-1} exp(G_{C-1} - G_j) * Delta_j * k_j^T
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

void gdn_step_f32(GdnLayerState& st, const GdnStepInputs& in, float* out) noexcept {
    if (in.seq_len >= 16u && in.householder_count <= 1u && !in.gate_before_norm && in.decay_min == 0.0f) {
        gdn_prefill_chunked_f32(st, in, out, 64u);
    } else {
        gdn_step_sequential_f32(st, in, out);
    }
}

} // namespace si
