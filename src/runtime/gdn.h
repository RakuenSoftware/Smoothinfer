#pragma once

#include <cstdint>
#include <vector>

namespace si {

// Recurrent state for one Hybrid Linear-Attention / Gated DeltaNet (GDN) layer
// (adapted from Smooth-Radiance libavx/avx_gdn.cpp for Qwen3.5 / Qwen3-Next / LFM2).
struct GdnLayerState {
    uint32_t conv_dim = 0;
    uint32_t conv_kernel = 4;
    uint32_t n_k_heads = 0;
    uint32_t n_v_heads = 0;
    uint32_t head_k_dim = 0;
    uint32_t head_v_dim = 0;

    // Rolling causal conv1d history [conv_dim, conv_kernel - 1]
    std::vector<float> conv_state;
    // Recurrent delta-rule state matrix [n_v_heads, head_v_dim, head_k_dim]
    std::vector<float> ssm_state;

    void init(uint32_t conv_d, uint32_t k_width, uint32_t nk, uint32_t nv,
              uint32_t hk, uint32_t hv) {
        conv_dim = conv_d;
        conv_kernel = k_width > 0 ? k_width : 4u;
        n_k_heads = nk;
        n_v_heads = nv;
        head_k_dim = hk;
        head_v_dim = hv;
        conv_state.assign(static_cast<std::size_t>(conv_dim) * (conv_kernel > 1 ? conv_kernel - 1 : 1), 0.0f);
        ssm_state.assign(static_cast<std::size_t>(n_v_heads) * head_v_dim * head_k_dim, 0.0f);
    }

    void reset() {
        std::fill(conv_state.begin(), conv_state.end(), 0.0f);
        std::fill(ssm_state.begin(), ssm_state.end(), 0.0f);
    }
};

struct GdnStepInputs {
    uint32_t seq_len = 0;
    // Packed [Q, K, V] projections [seq_len, conv_dim] where conv_dim = 2*n_k_heads*head_k + n_v_heads*head_v
    const float* qkv = nullptr;
    // Depthwise conv1d weight [conv_dim, conv_kernel] and optional bias [conv_dim]
    const float* conv_weight = nullptr;
    const float* conv_bias = nullptr;
    // Decay gate inputs per token/v-head: alpha [seq_len, n_v_heads], a_log [n_v_heads], dt_bias [n_v_heads]
    const float* alpha = nullptr;
    const float* a_log = nullptr;
    const float* dt_bias = nullptr;
    // Learning-rate beta gate [seq_len, n_v_heads] (pre-sigmoid)
    const float* beta_in = nullptr;
    // Optional output gate z [seq_len, n_v_heads * head_v_dim] & gated RMSNorm weight [head_v_dim]
    const float* z_gate = nullptr;
    const float* norm_weight = nullptr;
    float norm_eps = 1e-6f;
};

// Executes sequential Gated DeltaNet (causal conv1d + SiLU + L2-norm + gated delta rule + optional gated norm).
// Writes output [seq_len, n_v_heads * head_v_dim] into out and updates state in-place.
void gdn_step_f32(GdnLayerState& state, const GdnStepInputs& in, float* out) noexcept;

} // namespace si
