#pragma once

#include <cstdint>
#include <vector>

namespace si {

// Recurrent state for one Hybrid Linear-Attention / Gated DeltaNet (GDN) layer
// (adapted from Smooth-Radiance libavx/avx_gdn.cpp + libcdna/cdna_gdn_chunk.hip
//  for Qwen3.5 / Qwen3-Next / LFM2).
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
    // Persistent zero-alloc decode scratch buffers (reused across tokens)
    std::vector<float> scratch_conv;
    std::vector<float> scratch_q;
    std::vector<float> scratch_k;
    std::vector<float> scratch_v_pred;
    std::vector<float> scratch_decay;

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
    // When true, a_log already stores -exp(A_log) (GGUF blk.L.ssm_a convention) instead of raw A_log.
    bool a_is_neg_exp = false;
    // When true, output gate applies sigmoid(z) (Qwen4-Exp); otherwise silu(z) (Qwen3.5/Qwen3-Next).
    bool sigmoid_gate = false;
    // When true, V heads are in GGUF tiled order (kh = vh % n_k_heads) instead of HF grouped order (vh / kv_repeat).
    bool tiled_v_heads = false;
    // NemoChonk Gated DeltaProduct (GDP) extensions:
    //   householder_count > 1: r Householder updates per token (decay on step 0, read after step r-1)
    //   decay_min < 0: clamps log-decay g to [decay_min, 0]
    //   gate_before_norm: silu(z) applied BEFORE per-head RMSNorm, then multiplied by full norm_weight[nv * hv]
    uint32_t householder_count = 1;
    float decay_min = 0.0f;
    bool gate_before_norm = false;
    // Kimi Delta Attention (KDA: Kimi-K3, GLM-5.3-Flash) channel-wise decay gate:
    //   alpha has shape [seq_len, n_v_heads, head_k_dim] (instead of [seq_len, n_v_heads]),
    //   dt_bias has shape [n_v_heads * head_k_dim] (if dt_bias_per_channel) or [n_v_heads].
    bool channel_wise_decay = false;
    bool dt_bias_per_channel = false;
    // Optional row strides (0 = tightly packed defaults: conv_dim, nv*hv, R*nv, nv).
    uint32_t qkv_stride = 0;
    uint32_t z_stride = 0;
    uint32_t beta_stride = 0;
    uint32_t alpha_stride = 0;
};

class ThreadPool;

// Exact token-by-token sequential GDN recurrence (decode path & reference oracle).
void gdn_step_sequential_f32(GdnLayerState& state, const GdnStepInputs& in, float* out) noexcept;

// Chunked WY-representation parallel GDN prefill scan (chunk_size <= 64, head-parallel via ThreadPool).
// Exact algebraic identity with gdn_step_sequential_f32: solves (I + A) T = I lower-triangular system
// per chunk to compute U_tilde = T U, W_tilde = T W, Delta = U_tilde - W_tilde S^T, causal intra-chunk
// attention + inter-chunk state update.
void gdn_prefill_chunked_f32(GdnLayerState& state, const GdnStepInputs& in, float* out,
                             uint32_t chunk_size = 64) noexcept;

// Auto-dispatching entry point: uses chunked WY parallel prefill for seq_len >= 16 and sequential for decode.
void gdn_step_f32(GdnLayerState& state, const GdnStepInputs& in, float* out) noexcept;

// Zero-copy raw-state entry point (used by CpuDevice::op_gdn_step to share its ThreadPool).
void gdn_step_raw_f32(float* conv_state, float* ssm_state,
                      uint32_t conv_dim, uint32_t conv_kernel,
                      uint32_t n_k_heads, uint32_t n_v_heads,
                      uint32_t head_k_dim, uint32_t head_v_dim,
                      const GdnStepInputs& in, float* out,
                      ThreadPool* pool = nullptr) noexcept;

} // namespace si
