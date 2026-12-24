#include "runtime/qwen4_ple.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "smoothinfer/quant.h"

namespace si {

namespace {

inline int64_t wrap_mul(int64_t a, int64_t b) noexcept {
    return static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
}

inline int64_t floor_mod(int64_t a, int64_t b) noexcept {
    const int64_t r = a % b;
    return r < 0 ? (r + b) : r;
}

inline float sigmoid_f32(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

inline float rms_inv_f32(const float* x, uint32_t n, float eps) noexcept {
    double acc = 0.0;
    for (uint32_t d = 0; d < n; ++d) {
        const double v = x[d];
        acc += v * v;
    }
    return static_cast<float>(1.0 / std::sqrt(acc / static_cast<double>(n) + static_cast<double>(eps)));
}

} // namespace

void ple_hash_and_gather_f32(PleState& st,
                             const PleTableView& table,
                             std::span<const int32_t> tokens,
                             std::span<const int64_t> multipliers,
                             std::span<const int64_t> head_vocab_sizes,
                             std::span<const int64_t> head_offsets,
                             float* out_emb) noexcept {
    const std::size_t T = tokens.size();
    if (T == 0 || !out_emb || !table.valid() || st.ngram < 2u || st.heads == 0u) return;

    const uint32_t ngram = st.ngram;
    const uint32_t ctx = ngram - 1u;
    const uint32_t per = st.heads / ctx;
    const uint32_t hd = st.head_dim;
    const uint32_t emb_dim = st.heads * hd;
    const int64_t eos = static_cast<int64_t>(st.eos_token_id);

    auto hist = [&](std::size_t p) -> int64_t {
        return (p < ctx) ? static_cast<int64_t>(st.tok_hist[p])
                         : static_cast<int64_t>(tokens[p - ctx]);
    };

    const auto* table_bytes = static_cast<const uint8_t*>(table.data);

    for (std::size_t t = 0; t < T; ++t) {
        const std::size_t p = ctx + t;
        int64_t sh[8];
        sh[0] = hist(p);
        bool cut = false;
        for (uint32_t k = 1u; k < ngram && k < 8u; ++k) {
            if (cut || sh[k - 1u] == eos) {
                cut = true;
                sh[k] = eos;
            } else {
                sh[k] = hist(p - k);
            }
        }

        float* dst_tok = out_emb + t * emb_dim;
        int64_t mixed = 0;
        for (uint32_t k = 0u; k < ngram && k < 8u; ++k) {
            const int64_t mult = (k < multipliers.size()) ? multipliers[k] : 1;
            const int64_t term = wrap_mul(sh[k], mult);
            mixed = (k == 0u) ? term : (mixed ^ term);
            if (k == 0u) continue;
            const uint32_t blk = k - 1u;
            for (uint32_t j = 0u; j < per; ++j) {
                const uint32_t h = blk * per + j;
                const int64_t vsz = (h < head_vocab_sizes.size() && head_vocab_sizes[h] > 0)
                                        ? head_vocab_sizes[h]
                                        : 1;
                const int64_t off = (h < head_offsets.size()) ? head_offsets[h] : 0;
                const uint64_t row_id = static_cast<uint64_t>(floor_mod(mixed, vsz) + off);
                float* dst_h = dst_tok + static_cast<std::size_t>(h) * hd;
                if (row_id < table.num_rows) {
                    dequantize_row(table.dtype, table_bytes + row_id * table.row_bytes, dst_h, hd);
                } else {
                    std::memset(dst_h, 0, hd * sizeof(float));
                }
            }
        }
    }

    // Commit rolling token history: keep last `ctx` tokens.
    if (ctx > 0u) {
        std::vector<int32_t> next_hist(ctx, st.eos_token_id);
        for (uint32_t i = 0u; i < ctx; ++i) {
            const int64_t src = static_cast<int64_t>(T) - static_cast<int64_t>(ctx) + static_cast<int64_t>(i);
            next_hist[i] = (src >= 0) ? tokens[static_cast<std::size_t>(src)]
                                      : st.tok_hist[static_cast<std::size_t>(src + ctx)];
        }
        st.tok_hist = std::move(next_hist);
    }
}

void ple_gate_conv_add_f32(PleState& st,
                           uint32_t seq_len,
                           const float* k_proj,
                           const float* v_proj,
                           const float* w_norm_key,
                           const float* w_norm_query,
                           const float* w_norm_conv,
                           const float* w_conv1d,
                           float rms_eps,
                           bool norm_add_one,
                           float* h_stream) noexcept {
    if (seq_len == 0u || st.hidden_size == 0u || st.hc_count == 0u) return;

    const uint32_t n = st.hidden_size;
    const uint32_t hc = st.hc_count;
    const uint32_t hn = hc * n;
    const uint32_t wid = st.conv_width;
    const uint32_t dil = st.dilation;
    const uint32_t hlen = st.hist_len();
    const float wadd = norm_add_one ? 1.0f : 0.0f;
    const float inv_sqrt_n = 1.0f / std::sqrt(static_cast<float>(n));
    constexpr float kGateEps = 1e-6f;

    std::vector<float> gv(static_cast<std::size_t>(seq_len) * hn);
    std::vector<float> gvn(static_cast<std::size_t>(seq_len) * hn);

    // 1. PLE gate: grouped RMSNorm(k), grouped RMSNorm(h), dot/sqrt(n), signed sqrt, sigmoid * v,
    //    then grouped RMSNorm(gv) -> gvn.
    for (uint32_t t = 0u; t < seq_len; ++t) {
        const float* kt = k_proj + static_cast<std::size_t>(t) * hn;
        const float* qt = h_stream + static_cast<std::size_t>(t) * hn;
        const float* vt = v_proj + static_cast<std::size_t>(t) * n;
        float* gvt = gv.data() + static_cast<std::size_t>(t) * hn;
        float* gvnt = gvn.data() + static_cast<std::size_t>(t) * hn;

        for (uint32_t c = 0u; c < hc; ++c) {
            const uint32_t off = c * n;
            const float rk = rms_inv_f32(kt + off, n, rms_eps);
            const float rq = rms_inv_f32(qt + off, n, rms_eps);
            double dot = 0.0;
            for (uint32_t d = 0u; d < n; ++d) {
                const uint32_t j = off + d;
                const float kk = kt[j] * rk * (w_norm_key[j] + wadd);
                const float qq = qt[j] * rq * (w_norm_query[j] + wadd);
                dot += static_cast<double>(kk) * static_cast<double>(qq);
            }
            float s = static_cast<float>(dot) * inv_sqrt_n;
            const float mag = std::sqrt(std::fabs(s) < kGateEps ? kGateEps : std::fabs(s));
            s = (s > 0.0f) ? mag : (s < 0.0f ? -mag : 0.0f);
            const float g = sigmoid_f32(s);

            for (uint32_t d = 0u; d < n; ++d) {
                gvt[off + d] = g * vt[d];
            }

            const float rc = rms_inv_f32(gvt + off, n, rms_eps);
            for (uint32_t d = 0u; d < n; ++d) {
                const uint32_t j = off + d;
                gvnt[j] = gvt[j] * rc * (w_norm_conv[j] + wadd);
            }
        }
    }

    // 2. Dilated causal depthwise conv1d over gvn + silu + residual add into h_stream.
    //    y[t, c] = gv[t, c] + silu(sum_{j=0..wid-1} w_conv1d[c, j] * gvn[t - (wid-1-j)*dil, c])
    float hist_local[64];
    for (uint32_t c = 0u; c < hn; ++c) {
        float* cs = st.conv_hist.data() + static_cast<std::size_t>(c) * hlen;
        const float* wc = w_conv1d + static_cast<std::size_t>(c) * wid;
        for (uint32_t i = 0u; i < hlen && i < 64u; ++i) hist_local[i] = cs[i];

        for (uint32_t t = 0u; t < seq_len; ++t) {
            float acc = 0.0f;
            for (uint32_t j = 0u; j < wid; ++j) {
                const int64_t src = static_cast<int64_t>(t) - static_cast<int64_t>(hlen) +
                                    static_cast<int64_t>(j * dil);
                const float xval = (src >= 0) ? gvn[static_cast<std::size_t>(src) * hn + c]
                                              : hist_local[static_cast<std::size_t>(src + hlen)];
                acc += xval * wc[j];
            }
            const float out_v = gv[static_cast<std::size_t>(t) * hn + c] + silu_f32(acc);
            h_stream[static_cast<std::size_t>(t) * hn + c] += out_v;
        }

        // Update rolling conv history with the last `hlen` samples of gvn.
        if (hlen > 0u) {
            float keep[64];
            for (uint32_t i = 0u; i < hlen && i < 64u; ++i) {
                const int64_t src = static_cast<int64_t>(seq_len) - static_cast<int64_t>(hlen) +
                                    static_cast<int64_t>(i);
                keep[i] = (src >= 0) ? gvn[static_cast<std::size_t>(src) * hn + c]
                                     : hist_local[static_cast<std::size_t>(src + hlen)];
            }
            for (uint32_t i = 0u; i < hlen && i < 64u; ++i) cs[i] = keep[i];
        }
    }
}

} // namespace si
