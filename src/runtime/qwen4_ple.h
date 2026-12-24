#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "model/model_config.h"
#include "smoothinfer/tensor.h"

namespace si {

// Per-Layer Embedding (PLE) rolling state for Qwen4-Exp (adapted from Smooth-Radiance
// libref/ref_ngram.cpp & libref/ref_ple.cpp).
//
// Keeps the massive 10-50 GB n-gram embedding table 100% zero-copy mmap'd on host storage/RAM
// (ZERO VRAM!), reading only `heads` (e.g. 16) rows per token on demand.
struct PleState {
    uint32_t ngram = 3;
    uint32_t heads = 16;          // (ngram - 1) * heads_per_ngram
    uint32_t head_dim = 128;      // embedding_length_per_layer_input
    uint32_t hidden_size = 0;     // model hidden_size
    uint32_t hc_count = 4;        // hyper-connection stream count
    uint32_t conv_width = 4;
    uint32_t dilation = 3;        // == ngram
    int32_t eos_token_id = -1;

    // Rolling token history of length (ngram - 1), cold value = eos_token_id.
    std::vector<int32_t> tok_hist;
    // Rolling dilated causal conv1d history [hc_count * hidden_size, (conv_width - 1) * dilation].
    std::vector<float> conv_hist;

    uint32_t hist_len() const noexcept {
        return (conv_width > 1u) ? (conv_width - 1u) * dilation : 0u;
    }
    uint32_t embed_dim() const noexcept { return heads * head_dim; }

    void init(const ModelConfig& cfg) {
        ngram = cfg.ple_ngram_size > 1u ? cfg.ple_ngram_size : 3u;
        const uint32_t per = cfg.ple_heads_per_ngram > 0u ? cfg.ple_heads_per_ngram : 8u;
        heads = (ngram - 1u) * per;
        head_dim = cfg.ple_embed_dim > 0u ? cfg.ple_embed_dim : 128u;
        hidden_size = cfg.hidden_size;
        hc_count = cfg.hc_count > 1u ? cfg.hc_count : 1u;
        conv_width = cfg.ple_conv_kernel > 0u ? cfg.ple_conv_kernel : 4u;
        dilation = ngram;
        eos_token_id = (cfg.ple_eos_token_id >= 0) ? cfg.ple_eos_token_id : cfg.eos_token_id;
        reset();
    }

    void reset() {
        tok_hist.assign(ngram > 1u ? (ngram - 1u) : 0u, eos_token_id);
        conv_hist.assign(static_cast<std::size_t>(hc_count) * hidden_size * hist_len(), 0.0f);
    }
};

// Zero-copy mmap view of the host PLE table (lifetime tied to ModelArchive's mmap_files).
struct PleTableView {
    const void* data = nullptr;
    DType dtype = DType::F32;
    uint64_t num_rows = 0;
    uint32_t row_dim = 0;
    std::size_t row_bytes = 0;

    bool valid() const noexcept { return data != nullptr && num_rows > 0 && row_dim > 0; }
};

// Computes 64-bit multiplicative rolling n-gram row indices [tokens.size(), state.heads]
// (updating state.tok_hist in place) and gathers + dequantizes the corresponding rows into
// out_emb [tokens.size(), state.embed_dim()] in F32 directly from the zero-copy host mmap table.
void ple_hash_and_gather_f32(PleState& state,
                             const PleTableView& table,
                             std::span<const int32_t> tokens,
                             std::span<const int64_t> multipliers,
                             std::span<const int64_t> head_vocab_sizes,
                             std::span<const int64_t> head_offsets,
                             float* out_emb) noexcept;

// Executes PLE gate + dilated causal conv1d + residual add into the wide HC stream `h`:
//   K[c]   = grouped_rmsnorm(k)[c] * w_key[c]
//   Q[c]   = grouped_rmsnorm(h)[c] * w_query[c]
//   s[c]   = signed_sqrt((K[c] . Q[c]) / sqrt(n), gate_eps=1e-6)
//   gv[c]  = sigmoid(s[c]) * v
//   gvn[c] = grouped_rmsnorm(gv)[c] * w_conv[c]
//   h     += gv + silu(dilated_conv1d(gvn, w_conv1d))
void ple_gate_conv_add_f32(PleState& state,
                           uint32_t seq_len,
                           const float* k_proj,      // [seq_len, hc * H]
                           const float* v_proj,      // [seq_len, H]
                           const float* w_norm_key,  // [hc * H]
                           const float* w_norm_query,// [hc * H]
                           const float* w_norm_conv, // [hc * H]
                           const float* w_conv1d,    // [hc * H, conv_width]
                           float rms_eps,
                           bool norm_add_one,
                           float* h_stream) noexcept; // [seq_len, hc * H] in-out

} // namespace si
