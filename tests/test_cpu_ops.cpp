#include "smoothinfer/quant.h"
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

    // SIMD op_hc_norm, op_hc_mix, op_hc_write, op_sigmoid_mul (odd H=2051 tail, M=1 & M=5)
    {
        const uint32_t H = 2051u, HC = 4u;
        for (uint32_t T : {1u, 5u}) {
            const std::size_t hn_elems = static_cast<std::size_t>(T) * HC * H;
            const std::size_t h_elems  = static_cast<std::size_t>(T) * H;
            std::vector<float> hh(hn_elems), hw(static_cast<std::size_t>(HC) * H), hg(hn_elems), hy(h_elems), hinj(static_cast<std::size_t>(T) * HC);
            for (std::size_t i = 0; i < hh.size(); ++i) {
                hh[i] = 0.6f * std::sin(static_cast<float>(i) * 0.031f + 0.2f);
                hg[i] = 1.5f * std::cos(static_cast<float>(i) * 0.017f - 0.1f);
            }
            for (std::size_t i = 0; i < hw.size(); ++i) hw[i] = 0.7f + 0.3f * std::sin(static_cast<float>(i) * 0.05f);
            for (std::size_t i = 0; i < hy.size(); ++i) hy[i] = 0.4f * std::cos(static_cast<float>(i) * 0.023f);
            for (std::size_t i = 0; i < hinj.size(); ++i) hinj[i] = 0.5f + 0.15f * static_cast<float>(i % 7u);

            auto bh = *cpu->allocate(hh.size() * 4), bw = *cpu->allocate(hw.size() * 4), bn = *cpu->allocate(hh.size() * 4);
            auto bg = *cpu->allocate(hg.size() * 4), bx = *cpu->allocate(hy.size() * 4);
            auto by = *cpu->allocate(hy.size() * 4), binj = *cpu->allocate(hinj.size() * 4);
            SI_CHECK(cpu->copy_to_device(*bh, 0, hh.data(), hh.size() * 4).is_ok());
            SI_CHECK(cpu->copy_to_device(*bw, 0, hw.data(), hw.size() * 4).is_ok());
            SI_CHECK(cpu->copy_to_device(*bg, 0, hg.data(), hg.size() * 4).is_ok());
            SI_CHECK(cpu->copy_to_device(*by, 0, hy.data(), hy.size() * 4).is_ok());
            SI_CHECK(cpu->copy_to_device(*binj, 0, hinj.data(), hinj.size() * 4).is_ok());

            const si::HcParams hp{.tokens = T, .hidden_dim = H, .hc_count = HC, .low_rank = 256u, .eps = 1e-6f, .add_one = (T == 5u)};
            SI_CHECK(cpu->op_hc_norm(stream, *bh, *bw, *bn, hp).is_ok());
            SI_CHECK(cpu->op_hc_mix(stream, *bn, *bg, *bx, hp).is_ok());
            SI_CHECK(cpu->op_hc_write(stream, *by, *binj, *bh, hp).is_ok());

            std::vector<float> got_n(hn_elems), got_x(h_elems), got_h(hn_elems);
            SI_CHECK(cpu->copy_from_device(got_n.data(), *bn, 0, got_n.size() * 4).is_ok());
            SI_CHECK(cpu->copy_from_device(got_x.data(), *bx, 0, got_x.size() * 4).is_ok());
            SI_CHECK(cpu->copy_from_device(got_h.data(), *bh, 0, got_h.size() * 4).is_ok());

            std::vector<float> ref_n(hn_elems), ref_x(h_elems), ref_h = hh;
            const float bias = hp.add_one ? 1.0f : 0.0f;
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t c = 0; c < HC; ++c) {
                    const std::size_t off = (static_cast<std::size_t>(t) * HC + c) * H;
                    double ss = 0.0;
                    for (uint32_t d = 0; d < H; ++d) ss += static_cast<double>(hh[off + d]) * hh[off + d];
                    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / H) + hp.eps);
                    for (uint32_t d = 0; d < H; ++d) {
                        ref_n[off + d] = hh[off + d] * inv * (hw[static_cast<std::size_t>(c) * H + d] + bias);
                        ref_h[off + d] += hinj[static_cast<std::size_t>(t) * HC + c] * hy[static_cast<std::size_t>(t) * H + d];
                    }
                }
                for (uint32_t d = 0; d < H; ++d) {
                    float acc = 0.0f;
                    for (uint32_t c = 0; c < HC; ++c) {
                        const std::size_t off = (static_cast<std::size_t>(t) * HC + c) * H + d;
                        acc += (1.0f / (1.0f + std::exp(-hg[off]))) * ref_n[off];
                    }
                    ref_x[static_cast<std::size_t>(t) * H + d] = acc / static_cast<float>(HC);
                }
            }
            SI_CHECK(approx_equal(got_n, ref_n, 1e-5f, "cpu_hc_norm"));
            SI_CHECK(approx_equal(got_x, ref_x, 1e-5f, "cpu_hc_mix"));
            SI_CHECK(approx_equal(got_h, ref_h, 1e-5f, "cpu_hc_write"));

            for (bool sg : {false, true}) {
                std::vector<float> sy = hy, ref_sy = hy;
                std::vector<float> sgate(sg ? T : h_elems);
                for (std::size_t i = 0; i < sgate.size(); ++i) sgate[i] = 1.2f * std::sin(static_cast<float>(i) * 0.09f);
                auto bsg = *cpu->allocate(sgate.size() * 4);
                SI_CHECK(cpu->copy_to_device(*bsg, 0, sgate.data(), sgate.size() * 4).is_ok());
                SI_CHECK(cpu->copy_to_device(*by, 0, sy.data(), sy.size() * 4).is_ok());
                SI_CHECK(cpu->op_sigmoid_mul(stream, *bsg, *by, {.rows = T, .cols = H, .scalar_gate = sg}).is_ok());
                SI_CHECK(cpu->copy_from_device(sy.data(), *by, 0, sy.size() * 4).is_ok());
                for (uint32_t t = 0; t < T; ++t) {
                    for (uint32_t d = 0; d < H; ++d) {
                        const float gv = sg ? sgate[t] : sgate[static_cast<std::size_t>(t) * H + d];
                        ref_sy[static_cast<std::size_t>(t) * H + d] *= 1.0f / (1.0f + std::exp(-gv));
                    }
                }
                SI_CHECK(approx_equal(sy, ref_sy, 1e-5f, sg ? "cpu_sigmoid_mul_scalar" : "cpu_sigmoid_mul_elem"));
            }
        }
    }

    // Parallel 4-row SIMD gemm_f32 (trans_b=true): M=1,3,9, small/odd N=64,259, odd K=263, ldc & c_col_offset, beta=0/0.35
    {
        for (uint32_t N : {64u, 259u}) {
            const uint32_t K = 263u;
            std::vector<float> hb(static_cast<std::size_t>(N) * K);
            for (std::size_t i = 0; i < hb.size(); ++i) hb[i] = 0.25f * std::cos(static_cast<float>(i) * 0.013f + 0.1f);
            auto bb = *cpu->allocate(hb.size() * 4);
            SI_CHECK(cpu->copy_to_device(*bb, 0, hb.data(), hb.size() * 4).is_ok());

            for (uint32_t M : {1u, 3u, 9u}) {
                const uint32_t ldc = N + 11u;
                const uint32_t col_off = 5u;
                std::vector<float> ha(static_cast<std::size_t>(M) * K);
                std::vector<float> hc(static_cast<std::size_t>(M) * ldc, 0.4f);
                for (std::size_t i = 0; i < ha.size(); ++i) ha[i] = 0.3f * std::sin(static_cast<float>(i) * 0.021f - 0.2f);
                for (std::size_t i = 0; i < hc.size(); ++i) hc[i] = 0.15f * std::sin(static_cast<float>(i) * 0.07f);
                auto ba = *cpu->allocate(ha.size() * 4), bc = *cpu->allocate(hc.size() * 4);
                SI_CHECK(cpu->copy_to_device(*ba, 0, ha.data(), ha.size() * 4).is_ok());

                for (float beta : {0.0f, 0.35f}) {
                    std::vector<float> ref = hc;
                    const float alpha = 0.75f;
                    for (uint32_t m = 0; m < M; ++m) {
                        for (uint32_t j = 0; j < N; ++j) {
                            double acc = 0.0;
                            for (uint32_t k = 0; k < K; ++k) {
                                acc += static_cast<double>(ha[static_cast<std::size_t>(m) * K + k]) *
                                       static_cast<double>(hb[static_cast<std::size_t>(j) * K + k]);
                            }
                            const std::size_t idx = static_cast<std::size_t>(m) * ldc + col_off + j;
                            ref[idx] = (beta == 0.0f) ? (alpha * static_cast<float>(acc))
                                                      : (alpha * static_cast<float>(acc) + beta * ref[idx]);
                        }
                    }
                    SI_CHECK(cpu->copy_to_device(*bc, 0, hc.data(), hc.size() * 4).is_ok());
                    SI_CHECK(cpu->op_gemm(stream, *ba, *bb, *bc, {
                        .M = M, .N = N, .K = K, .trans_b = true, .alpha = alpha, .beta = beta,
                        .b_dtype = si::DType::F32, .ldc = ldc, .c_col_offset = col_off
                    }).is_ok());
                    std::vector<float> got(hc.size());
                    SI_CHECK(cpu->copy_from_device(got.data(), *bc, 0, got.size() * 4).is_ok());
                    SI_CHECK(approx_equal(got, ref, 1e-4f, "cpu_gemm_f32_trans_b_x4"));
                }
            }
        }
    }


    // CPU quantized op_gemm reuse_a_preq parity & invalidation (M=1 Q8_1 decode, M=24 Q8_0 packed mx4 / Q4_K / AVX-512 BF16)
    {
        const uint32_t K = 256u;
        const uint32_t N1 = 64u, N2 = 48u;
        auto make_q8_0 = [&](uint32_t rows, float phase) {
            std::vector<uint8_t> raw(static_cast<std::size_t>(rows) * si::dtype_nbytes(si::DType::Q8_0, K));
            std::vector<float> tmp(K);
            for (uint32_t r = 0u; r < rows; ++r) {
                for (uint32_t k = 0u; k < K; ++k) tmp[k] = 0.25f * std::sin(static_cast<float>(r * K + k) * 0.017f + phase);
                si::quantize_row_q8_0(tmp.data(), raw.data() + static_cast<std::size_t>(r) * si::dtype_nbytes(si::DType::Q8_0, K), K);
            }
            return raw;
        };
        auto make_q4_k = [&](uint32_t rows, float phase) {
            std::vector<uint8_t> raw(static_cast<std::size_t>(rows) * si::dtype_nbytes(si::DType::Q4_K, K));
            std::vector<float> tmp(K);
            for (uint32_t r = 0u; r < rows; ++r) {
                for (uint32_t k = 0u; k < K; ++k) tmp[k] = 0.25f * std::cos(static_cast<float>(r * K + k) * 0.019f + phase);
                si::quantize_row_q4_k(tmp.data(), raw.data() + static_cast<std::size_t>(r) * si::dtype_nbytes(si::DType::Q4_K, K), K);
            }
            return raw;
        };
        auto w1_raw = make_q8_0(N1, 0.1f);
        auto w2_raw = make_q8_0(N2, 1.3f);
        auto w3_raw = make_q4_k(N2, 2.7f);
        auto bw1 = *cpu->allocate(w1_raw.size());
        auto bw2 = *cpu->allocate(w2_raw.size());
        auto bw3 = *cpu->allocate(w3_raw.size());
        SI_CHECK(cpu->copy_to_device(*bw1, 0, w1_raw.data(), w1_raw.size()).is_ok());
        SI_CHECK(cpu->copy_to_device(*bw2, 0, w2_raw.data(), w2_raw.size()).is_ok());
        SI_CHECK(cpu->copy_to_device(*bw3, 0, w3_raw.data(), w3_raw.size()).is_ok());

        for (uint32_t M : {1u, 3u, 24u}) {
            std::vector<float> ha(static_cast<std::size_t>(M) * K);
            for (std::size_t i = 0; i < ha.size(); ++i) ha[i] = 0.35f * std::sin(static_cast<float>(i) * 0.031f - 0.4f);
            auto ba  = *cpu->allocate(ha.size() * 4u);
            auto bc1 = *cpu->allocate(static_cast<std::size_t>(M) * N1 * 4u);
            auto bc2_ref = *cpu->allocate(static_cast<std::size_t>(M) * N2 * 4u);
            auto bc2_reu = *cpu->allocate(static_cast<std::size_t>(M) * N2 * 4u);
            auto bc3_ref = *cpu->allocate(static_cast<std::size_t>(M) * N2 * 4u);
            auto bc3_reu = *cpu->allocate(static_cast<std::size_t>(M) * N2 * 4u);
            SI_CHECK(cpu->copy_to_device(*ba, 0, ha.data(), ha.size() * 4u).is_ok());

            // Reference calls (reuse_a_preq=false)
            SI_CHECK(cpu->op_gemm(stream, *ba, *bw2, *bc2_ref, {.M = M, .N = N2, .K = K, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok());
            SI_CHECK(cpu->op_gemm(stream, *ba, *bw3, *bc3_ref, {.M = M, .N = N2, .K = K, .trans_b = true, .b_dtype = si::DType::Q4_K}).is_ok());

            // Shared-input chain: W1(Q8_0, reuse=false) -> W2(Q8_0, reuse=true) -> W3(Q4_K, reuse=true)
            SI_CHECK(cpu->op_gemm(stream, *ba, *bw1, *bc1,     {.M = M, .N = N1, .K = K, .trans_b = true, .b_dtype = si::DType::Q8_0, .reuse_a_preq = false}).is_ok());
            SI_CHECK(cpu->op_gemm(stream, *ba, *bw2, *bc2_reu, {.M = M, .N = N2, .K = K, .trans_b = true, .b_dtype = si::DType::Q8_0, .reuse_a_preq = true}).is_ok());
            SI_CHECK(cpu->op_gemm(stream, *ba, *bw3, *bc3_reu, {.M = M, .N = N2, .K = K, .trans_b = true, .b_dtype = si::DType::Q4_K, .reuse_a_preq = true}).is_ok());

            std::vector<float> o2_ref(M * N2), o2_reu(M * N2), o3_ref(M * N2), o3_reu(M * N2);
            SI_CHECK(cpu->copy_from_device(o2_ref.data(), *bc2_ref, 0, o2_ref.size() * 4u).is_ok());
            SI_CHECK(cpu->copy_from_device(o2_reu.data(), *bc2_reu, 0, o2_reu.size() * 4u).is_ok());
            SI_CHECK(cpu->copy_from_device(o3_ref.data(), *bc3_ref, 0, o3_ref.size() * 4u).is_ok());
            SI_CHECK(cpu->copy_from_device(o3_reu.data(), *bc3_reu, 0, o3_reu.size() * 4u).is_ok());
            SI_CHECK(approx_equal(o2_reu, o2_ref, 0.0f, "cpu_reuse_a_preq_q8_0_exact"));
            SI_CHECK(approx_equal(o3_reu, o3_ref, 0.0f, "cpu_reuse_a_preq_q4_k_exact"));

            // Invalidation check: mutate A in-place, run reuse=false -> must NOT return stale cached result!
            for (float& v : ha) v = -2.0f * v + 0.1f;
            SI_CHECK(cpu->copy_to_device(*ba, 0, ha.data(), ha.size() * 4u).is_ok());
            SI_CHECK(cpu->op_gemm(stream, *ba, *bw2, *bc2_reu, {.M = M, .N = N2, .K = K, .trans_b = true, .b_dtype = si::DType::Q8_0, .reuse_a_preq = false}).is_ok());
            std::vector<float> o2_mut(M * N2);
            SI_CHECK(cpu->copy_from_device(o2_mut.data(), *bc2_reu, 0, o2_mut.size() * 4u).is_ok());
            float diff_mut = 0.0f;
            for (std::size_t i = 0; i < o2_mut.size(); ++i) diff_mut = std::max(diff_mut, std::fabs(o2_mut[i] - o2_ref[i]));
            SI_CHECK(diff_mut > 1e-1f);
        }
    }

    std::cout << "PASS test_cpu_ops\n";
    return 0;
}
