#include "runtime/gdn.h"

#include <algorithm>
#include <cmath>
#include <cstring>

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

} // namespace

void gdn_step_f32(GdnLayerState& st, const GdnStepInputs& in, float* out) noexcept {
    if (in.seq_len == 0 || st.n_v_heads == 0 || st.head_k_dim == 0 || st.head_v_dim == 0) return;

    const uint32_t q_dim = st.n_k_heads * st.head_k_dim;
    const uint32_t k_dim = q_dim;
    const uint32_t v_dim = st.n_v_heads * st.head_v_dim;
    const uint32_t W = st.conv_kernel;
    const uint32_t hist_len = (W > 1u) ? (W - 1u) : 1u;
    const uint32_t kv_repeat = (st.n_k_heads > 0) ? std::max<uint32_t>(1u, st.n_v_heads / st.n_k_heads) : 1u;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(st.head_k_dim));

    std::vector<float> conv_out(st.conv_dim);
    std::vector<float> q_buf(q_dim);
    std::vector<float> k_buf(k_dim);
    std::vector<float> v_pred(st.head_v_dim);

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
                // Shift rolling window left by 1 and push x_t[c] at tail.
                if (W > 1u) {
                    for (uint32_t j = 0; j + 1u < hist_len; ++j) ch_hist[j] = ch_hist[j + 1u];
                    ch_hist[hist_len - 1u] = x_t[c];
                }
                conv_out[c] = silu_f32(acc);
            }
        } else {
            for (uint32_t c = 0; c < st.conv_dim; ++c) conv_out[c] = silu_f32(x_t[c]);
        }

        // 2. Split Q, K, V and L2-normalize Q and K per head (Smooth-Radiance L2NORM_EPS=1e-6).
        std::memcpy(q_buf.data(), conv_out.data(), q_dim * sizeof(float));
        std::memcpy(k_buf.data(), conv_out.data() + q_dim, k_dim * sizeof(float));
        const float* v_t = conv_out.data() + q_dim + k_dim;

        for (uint32_t kh = 0; kh < st.n_k_heads; ++kh) {
            float* qh = q_buf.data() + static_cast<std::size_t>(kh) * st.head_k_dim;
            float* kh_p = k_buf.data() + static_cast<std::size_t>(kh) * st.head_k_dim;
            l2_norm_inplace(qh, st.head_k_dim, 1e-6f);
            l2_norm_inplace(kh_p, st.head_k_dim, 1e-6f);
            for (uint32_t d = 0; d < st.head_k_dim; ++d) qh[d] *= q_scale;
        }

        // 3. Per-v-head gated delta-rule recurrent update:
        //    S <- exp(g) * S
        //    S <- S + beta * (v - S @ k) @ k^T
        //    o <- S @ q
        float* o_t = out + static_cast<std::size_t>(t) * v_dim;
        for (uint32_t vh = 0; vh < st.n_v_heads; ++vh) {
            const uint32_t kh = vh / kv_repeat;
            const float* qh = q_buf.data() + static_cast<std::size_t>(kh) * st.head_k_dim;
            const float* kh_p = k_buf.data() + static_cast<std::size_t>(kh) * st.head_k_dim;
            const float* vh_p = v_t + static_cast<std::size_t>(vh) * st.head_v_dim;

            float decay = 1.0f;
            if (in.alpha) {
                const float a_val = in.alpha[static_cast<std::size_t>(t) * st.n_v_heads + vh];
                const float bias_v = in.dt_bias ? in.dt_bias[vh] : 0.0f;
                const float a_exp = in.a_log ? std::exp(in.a_log[vh]) : 1.0f;
                const float g = -a_exp * softplus_f32(a_val + bias_v);
                decay = std::exp(g);
            }
            const float beta = in.beta_in
                ? sigmoid_f32(in.beta_in[static_cast<std::size_t>(t) * st.n_v_heads + vh])
                : 1.0f;

            float* S = st.ssm_state.data() +
                       static_cast<std::size_t>(vh) * st.head_v_dim * st.head_k_dim;

            // Decay S and predict v_pred = S @ k
            for (uint32_t iv = 0; iv < st.head_v_dim; ++iv) {
                float* s_row = S + static_cast<std::size_t>(iv) * st.head_k_dim;
                float pred = 0.0f;
                for (uint32_t ik = 0; ik < st.head_k_dim; ++ik) {
                    const float decayed = s_row[ik] * decay;
                    s_row[ik] = decayed;
                    pred += decayed * kh_p[ik];
                }
                v_pred[iv] = pred;
            }

            // Delta update S += outer(beta * (v - v_pred), k) and output o = S @ q
            float* oh = o_t + static_cast<std::size_t>(vh) * st.head_v_dim;
            for (uint32_t iv = 0; iv < st.head_v_dim; ++iv) {
                float* s_row = S + static_cast<std::size_t>(iv) * st.head_k_dim;
                const float delta = beta * (vh_p[iv] - v_pred[iv]);
                float acc = 0.0f;
                for (uint32_t ik = 0; ik < st.head_k_dim; ++ik) {
                    const float updated = s_row[ik] + delta * kh_p[ik];
                    s_row[ik] = updated;
                    acc += updated * qh[ik];
                }
                oh[iv] = acc;
            }

            // 4. Optional per-head RMSNorm + SiLU(z) output gate
            if (in.norm_weight || in.z_gate) {
                if (in.norm_weight) {
                    float ss = 0.0f;
                    for (uint32_t iv = 0; iv < st.head_v_dim; ++iv) ss += oh[iv] * oh[iv];
                    const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(st.head_v_dim) + in.norm_eps);
                    for (uint32_t iv = 0; iv < st.head_v_dim; ++iv) {
                        oh[iv] = oh[iv] * inv_rms * in.norm_weight[iv];
                    }
                }
                if (in.z_gate) {
                    const float* zh = in.z_gate + (static_cast<std::size_t>(t) * st.n_v_heads + vh) * st.head_v_dim;
                    for (uint32_t iv = 0; iv < st.head_v_dim; ++iv) {
                        oh[iv] *= silu_f32(zh[iv]);
                    }
                }
            }
        }
    }
}

} // namespace si
