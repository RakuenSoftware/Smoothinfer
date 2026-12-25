#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#include "hal/registry.h"
#include "runtime/kv_quant.h"

#define SI_CHECK(cond)                                                              \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::cerr << "FAIL at " << __FILE__ << ":" << __LINE__ << ": " #cond    \
                      << "\n";                                                      \
            return 1;                                                               \
        }                                                                           \
    } while (0)

namespace {

bool approx_equal(const std::vector<float>& a, const std::vector<float>& b,
                  float tol, const char* name) {
    if (a.size() != b.size()) {
        std::cerr << name << ": size mismatch " << a.size() << " vs " << b.size() << "\n";
        return false;
    }
    float max_diff = 0.0f;
    std::size_t worst_idx = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > max_diff) {
            max_diff = d;
            worst_idx = i;
        }
    }
    if (max_diff > tol || std::isnan(max_diff)) {
        std::cerr << name << ": max_diff=" << max_diff << " at idx=" << worst_idx
                  << " (got=" << a[worst_idx] << ", ref=" << b[worst_idx] << ")\n";
        return false;
    }
    return true;
}

std::vector<float> make_random(std::size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

} // namespace

int main() {
    si::EngineConfig cfg{};
    cfg.disabled_backends = {"vulkan", "xdna"};
    si::DeviceRegistry reg;
    SI_CHECK(reg.discover(cfg).is_ok());

    si::Device* cpu = reg.find_device("cpu:0");
    SI_CHECK(cpu != nullptr);
    auto& stream = cpu->default_stream();

    // 1. Add
    {
        const uint32_t n = 1029;
        auto ha = make_random(n, 1);
        auto hb = make_random(n, 2);
        std::vector<float> ref(n), got(n);
        for (uint32_t i = 0; i < n; ++i) ref[i] = ha[i] + hb[i];

        auto da = *cpu->allocate(n * sizeof(float));
        auto db = *cpu->allocate(n * sizeof(float));
        auto dy = *cpu->allocate(n * sizeof(float));
        SI_CHECK(cpu->copy_to_device(*da, 0, ha.data(), n * sizeof(float)).is_ok());
        SI_CHECK(cpu->copy_to_device(*db, 0, hb.data(), n * sizeof(float)).is_ok());
        SI_CHECK(cpu->op_add(stream, *da, *db, *dy, {.count = n}).is_ok());
        SI_CHECK(cpu->copy_from_device(got.data(), *dy, 0, n * sizeof(float)).is_ok());
        SI_CHECK(approx_equal(got, ref, 1e-6f, "cpu_add"));
    }

    // 2. GEMM (both trans_b=true and trans_b=false, non-multiple-of-16 dims)
    for (bool trans_b : {true, false}) {
        const uint32_t M = 19, N = 23, K = 37;
        auto ha = make_random(M * K, 10);
        auto hb = make_random(N * K, 11);
        std::vector<float> ref(M * N, 0.0f), got(M * N, 0.0f);
        for (uint32_t i = 0; i < M; ++i) {
            for (uint32_t j = 0; j < N; ++j) {
                float s = 0.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    float bv = trans_b ? hb[j * K + k] : hb[k * N + j];
                    s += ha[i * K + k] * bv;
                }
                ref[i * N + j] = 1.5f * s;
            }
        }
        auto da = *cpu->allocate(ha.size() * sizeof(float));
        auto db = *cpu->allocate(hb.size() * sizeof(float));
        auto dc = *cpu->allocate(ref.size() * sizeof(float));
        SI_CHECK(cpu->copy_to_device(*da, 0, ha.data(), ha.size() * sizeof(float)).is_ok());
        SI_CHECK(cpu->copy_to_device(*db, 0, hb.data(), hb.size() * sizeof(float)).is_ok());
        si::GemmParams gp{.M = M, .N = N, .K = K, .trans_b = trans_b, .alpha = 1.5f, .beta = 0.0f};
        SI_CHECK(cpu->op_gemm(stream, *da, *db, *dc, gp).is_ok());
        SI_CHECK(cpu->copy_from_device(got.data(), *dc, 0, got.size() * sizeof(float)).is_ok());
        SI_CHECK(approx_equal(got, ref, 1e-4f, trans_b ? "cpu_gemm_tb" : "cpu_gemm_nt"));
    }

    // 3. RMSNorm
    {
        const uint32_t rows = 7, cols = 71;
        const float eps = 1e-5f;
        auto hx = make_random(rows * cols, 20);
        auto hw = make_random(cols, 21);
        std::vector<float> ref(rows * cols), got(rows * cols);
        for (uint32_t r = 0; r < rows; ++r) {
            float ss = 0.0f;
            for (uint32_t c = 0; c < cols; ++c) ss += hx[r * cols + c] * hx[r * cols + c];
            float inv = 1.0f / std::sqrt(ss / cols + eps);
            for (uint32_t c = 0; c < cols; ++c) ref[r * cols + c] = hx[r * cols + c] * inv * hw[c];
        }
        auto dx = *cpu->allocate(hx.size() * sizeof(float));
        auto dw = *cpu->allocate(hw.size() * sizeof(float));
        auto dy = *cpu->allocate(ref.size() * sizeof(float));
        SI_CHECK(cpu->copy_to_device(*dx, 0, hx.data(), hx.size() * sizeof(float)).is_ok());
        SI_CHECK(cpu->copy_to_device(*dw, 0, hw.data(), hw.size() * sizeof(float)).is_ok());
        SI_CHECK(cpu->op_rmsnorm(stream, *dx, *dw, *dy, {.rows = rows, .cols = cols, .eps = eps}).is_ok());
        SI_CHECK(cpu->copy_from_device(got.data(), *dy, 0, got.size() * sizeof(float)).is_ok());
        SI_CHECK(approx_equal(got, ref, 1e-5f, "cpu_rmsnorm"));
    }

    // 4. SiLU * Up
    {
        const uint32_t n = 257;
        auto hg = make_random(n, 30);
        auto hu = make_random(n, 31);
        std::vector<float> ref(n), got(n);
        for (uint32_t i = 0; i < n; ++i) {
            ref[i] = (hg[i] / (1.0f + std::exp(-hg[i]))) * hu[i];
        }
        auto dg = *cpu->allocate(n * sizeof(float));
        auto du = *cpu->allocate(n * sizeof(float));
        auto dy = *cpu->allocate(n * sizeof(float));
        SI_CHECK(cpu->copy_to_device(*dg, 0, hg.data(), n * sizeof(float)).is_ok());
        SI_CHECK(cpu->copy_to_device(*du, 0, hu.data(), n * sizeof(float)).is_ok());
        SI_CHECK(cpu->op_silu_mul(stream, *dg, *du, *dy, {.count = n}).is_ok());
        SI_CHECK(cpu->copy_from_device(got.data(), *dy, 0, n * sizeof(float)).is_ok());
        SI_CHECK(approx_equal(got, ref, 1e-6f, "cpu_silu_mul"));
    }

    // 5. Softmax
    {
        const uint32_t rows = 5, cols = 64;
        auto hx = make_random(rows * cols, 40);
        std::vector<float> got(rows * cols);
        auto dx = *cpu->allocate(hx.size() * sizeof(float));
        auto dy = *cpu->allocate(got.size() * sizeof(float));
        SI_CHECK(cpu->copy_to_device(*dx, 0, hx.data(), hx.size() * sizeof(float)).is_ok());
        SI_CHECK(cpu->op_softmax(stream, *dx, *dy, {.rows = rows, .cols = cols}).is_ok());
        SI_CHECK(cpu->copy_from_device(got.data(), *dy, 0, got.size() * sizeof(float)).is_ok());
        for (uint32_t r = 0; r < rows; ++r) {
            float s = 0.0f;
            for (uint32_t c = 0; c < cols; ++c) {
                SI_CHECK(got[r * cols + c] >= 0.0f);
                s += got[r * cols + c];
            }
            SI_CHECK(std::fabs(s - 1.0f) < 1e-5f);
        }
    }

    // 6. RoPE (norm-preserving check)
    {
        const uint32_t tokens = 4, heads = 4, hd = 32;
        auto hx = make_random(tokens * heads * hd, 50);
        std::vector<float> got(hx.size());
        auto dx = *cpu->allocate(hx.size() * sizeof(float));
        auto dy = *cpu->allocate(got.size() * sizeof(float));
        SI_CHECK(cpu->copy_to_device(*dx, 0, hx.data(), hx.size() * sizeof(float)).is_ok());
        si::RopeParams rp{.tokens = tokens, .n_heads = heads, .head_dim = hd, .pos_offset = 3, .theta = 10000.0f, .neox_style = true};
        SI_CHECK(cpu->op_rope(stream, *dx, *dy, rp).is_ok());
        SI_CHECK(cpu->copy_from_device(got.data(), *dy, 0, got.size() * sizeof(float)).is_ok());
        // Rotation preserves L2 norm of every head vector.
        for (uint32_t i = 0; i < tokens * heads; ++i) {
            float nx = 0.0f, ny = 0.0f;
            for (uint32_t d = 0; d < hd; ++d) {
                nx += hx[i * hd + d] * hx[i * hd + d];
                ny += got[i * hd + d] * got[i * hd + d];
            }
            SI_CHECK(std::fabs(nx - ny) < 1e-4f);
        }
    }

    // 7. GQA Causal Attention
    {
        const uint32_t seq_q = 4, seq_kv = 6, nh = 4, nkvh = 2, hd = 32;
        auto hq = make_random(seq_q * nh * hd, 60);
        auto hk = make_random(seq_kv * nkvh * hd, 61);
        auto hv = make_random(seq_kv * nkvh * hd, 62);
        std::vector<float> got(hq.size());
        auto dq = *cpu->allocate(hq.size() * sizeof(float));
        auto dk = *cpu->allocate(hk.size() * sizeof(float));
        auto dv = *cpu->allocate(hv.size() * sizeof(float));
        auto dout = *cpu->allocate(got.size() * sizeof(float));
        SI_CHECK(cpu->copy_to_device(*dq, 0, hq.data(), hq.size() * sizeof(float)).is_ok());
        SI_CHECK(cpu->copy_to_device(*dk, 0, hk.data(), hk.size() * sizeof(float)).is_ok());
        SI_CHECK(cpu->copy_to_device(*dv, 0, hv.data(), hv.size() * sizeof(float)).is_ok());
        si::AttentionParams ap{.seq_q = seq_q, .seq_kv = seq_kv, .n_heads = nh, .n_kv_heads = nkvh,
                               .head_dim = hd, .pos_offset = 2, .scale = 0.0f, .causal = true};
        SI_CHECK(cpu->op_attention(stream, *dq, *dk, *dv, *dout, ap).is_ok());
        SI_CHECK(cpu->copy_from_device(got.data(), *dout, 0, got.size() * sizeof(float)).is_ok());
        for (float v : got) SI_CHECK(std::isfinite(v));
    }

    // 8. GQA Causal Attention with F16 and I8 KV cache (exercises AVX-512 F16/I8 fast paths on hd=128 and hd=64)
    for (uint32_t hd : {128u, 64u}) {
        for (si::KVDType kv_dt : {si::KVDType::F16, si::KVDType::I8}) {
            const uint32_t seq_q = 12, seq_kv = 29, nh = 8, nkvh = 2, pos_off = 17;
            auto hq = make_random(seq_q * nh * hd, 70 + hd);
            auto hk_f32 = make_random(seq_kv * nkvh * hd, 71 + hd);
            auto hv_f32 = make_random(seq_kv * nkvh * hd, 72 + hd);

            const std::size_t stride = si::kv_head_stride_bytes(kv_dt, hd);
            std::vector<uint8_t> hk_q(static_cast<std::size_t>(seq_kv) * nkvh * stride);
            std::vector<uint8_t> hv_q(static_cast<std::size_t>(seq_kv) * nkvh * stride);
            std::vector<float> hk_dec(hk_f32.size()), hv_dec(hv_f32.size());
            for (std::size_t i = 0; i < static_cast<std::size_t>(seq_kv) * nkvh; ++i) {
                si::kv_encode_heads(kv_dt, hk_f32.data() + i * hd, hk_q.data() + i * stride, 1, hd);
                si::kv_encode_heads(kv_dt, hv_f32.data() + i * hd, hv_q.data() + i * stride, 1, hd);
                si::kv_decode_head(kv_dt, hk_q.data() + i * stride, hk_dec.data() + i * hd, hd, false);
                si::kv_decode_head(kv_dt, hv_q.data() + i * stride, hv_dec.data() + i * hd, hd, false);
            }

            auto dq = *cpu->allocate(hq.size() * sizeof(float));
            auto dk_q = *cpu->allocate(hk_q.size());
            auto dv_q = *cpu->allocate(hv_q.size());
            auto dk_ref = *cpu->allocate(hk_dec.size() * sizeof(float));
            auto dv_ref = *cpu->allocate(hv_dec.size() * sizeof(float));
            auto dout_q = *cpu->allocate(hq.size() * sizeof(float));
            auto dout_ref = *cpu->allocate(hq.size() * sizeof(float));

            SI_CHECK(cpu->copy_to_device(*dq, 0, hq.data(), hq.size() * sizeof(float)).is_ok());
            SI_CHECK(cpu->copy_to_device(*dk_q, 0, hk_q.data(), hk_q.size()).is_ok());
            SI_CHECK(cpu->copy_to_device(*dv_q, 0, hv_q.data(), hv_q.size()).is_ok());
            SI_CHECK(cpu->copy_to_device(*dk_ref, 0, hk_dec.data(), hk_dec.size() * sizeof(float)).is_ok());
            SI_CHECK(cpu->copy_to_device(*dv_ref, 0, hv_dec.data(), hv_dec.size() * sizeof(float)).is_ok());

            for (float softcap : {0.0f, 30.0f}) {
                si::AttentionParams ap_q{.seq_q = seq_q, .seq_kv = seq_kv, .n_heads = nh, .n_kv_heads = nkvh,
                                         .head_dim = hd, .pos_offset = pos_off, .scale = 0.0f, .causal = true,
                                         .logit_softcap = softcap, .kv_dtype = kv_dt};
                si::AttentionParams ap_ref = ap_q;
                ap_ref.kv_dtype = si::KVDType::F32;

                SI_CHECK(cpu->op_attention(stream, *dq, *dk_q, *dv_q, *dout_q, ap_q).is_ok());
                SI_CHECK(cpu->op_attention(stream, *dq, *dk_ref, *dv_ref, *dout_ref, ap_ref).is_ok());

                std::vector<float> got(hq.size()), ref(hq.size());
                SI_CHECK(cpu->copy_from_device(got.data(), *dout_q, 0, got.size() * sizeof(float)).is_ok());
                SI_CHECK(cpu->copy_from_device(ref.data(), *dout_ref, 0, ref.size() * sizeof(float)).is_ok());
                SI_CHECK(approx_equal(got, ref, 1e-5f,
                                      kv_dt == si::KVDType::F16 ? "cpu_attn_f16" : "cpu_attn_i8"));
            }
        }
    }

    std::cout << "PASS test_cpu_ops\n";
    return 0;
}
