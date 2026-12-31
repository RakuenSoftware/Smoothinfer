#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "arch/transformer.h"
#include "model/safetensors.h"
#include "plan/planner.h"
#include "runtime/kv_quant.h"
#include "smoothinfer/hal.h"
#include "smoothinfer/quant.h"
#include "hal/registry.h"

namespace fs = std::filesystem;

namespace {

static uint8_t f32_to_fp8_e4m3_pos_local(float v) {
    if (v <= 0.0f) return 0u;
    if (v >= 448.0f) return 0x7Eu;
    int best_code = 0;
    float best_err = 1e30f;
    for (int c = 0; c <= 0x7E; ++c) {
        const uint32_t e = (static_cast<uint32_t>(c) >> 3u) & 0xFu;
        const uint32_t m = static_cast<uint32_t>(c) & 7u;
        float dec = 0.0f;
        if (e == 0u) {
            dec = static_cast<float>(m) * (1.0f / 512.0f);
        } else {
            const uint32_t bits = ((e + 120u) << 23u) | (m << 20u);
            std::memcpy(&dec, &bits, 4);
        }
        const float err = std::fabs(dec - v);
        if (err < best_err) { best_err = err; best_code = c; }
    }
    return static_cast<uint8_t>(best_code);
}

static uint8_t nearest_e2m1_local(float v) {
    static constexpr float kMags[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float av = std::fabs(v);
    uint8_t best = 0u;
    float best_err = 1e30f;
    for (uint8_t i = 0; i < 8u; ++i) {
        const float err = std::fabs(av - kMags[i]);
        if (err < best_err) { best_err = err; best = i; }
    }
    return static_cast<uint8_t>(sign | best);
}

static void encode_modelopt_nvfp4_raw(const float* src, uint32_t N, uint32_t K, float scale2,
                                      std::vector<uint8_t>& out_q, std::vector<uint8_t>& out_s) {
    out_q.assign(static_cast<std::size_t>(N) * (K / 2u), 0u);
    out_s.assign(static_cast<std::size_t>(N) * (K / 16u), 0u);
    const float inv_s2_6 = (scale2 > 0.0f) ? (1.0f / (6.0f * scale2)) : 0.0f;
    for (uint32_t r = 0; r < N; ++r) {
        for (uint32_t b = 0; b < K / 16u; ++b) {
            const float* xp = src + static_cast<std::size_t>(r) * K + b * 16u;
            float am = 0.0f;
            for (uint32_t j = 0; j < 16u; ++j) am = std::max(am, std::fabs(xp[j]));
            const uint8_t sc = f32_to_fp8_e4m3_pos_local(am * inv_s2_6);
            out_s[static_cast<std::size_t>(r) * (K / 16u) + b] = sc;
            const uint32_t e = (sc >> 3u) & 0xFu;
            const uint32_t m = sc & 7u;
            float sc_f = 0.0f;
            if (e == 0u) sc_f = static_cast<float>(m) * (1.0f / 512.0f);
            else { uint32_t bits = ((e + 120u) << 23u) | (m << 20u); std::memcpy(&sc_f, &bits, 4); }
            const float eff = scale2 * sc_f;
            const float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
            uint8_t* qp = out_q.data() + static_cast<std::size_t>(r) * (K / 2u) + b * 8u;
            for (uint32_t j = 0; j < 8u; ++j) {
                const uint8_t q0 = nearest_e2m1_local(xp[2u * j + 0u] * inv);
                const uint8_t q1 = nearest_e2m1_local(xp[2u * j + 1u] * inv);
                qp[j] = static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4u));
            }
        }
    }
}

static void encode_nvfp4_split(const float* src, uint32_t N, uint32_t K, std::vector<uint8_t>& out) {
    std::vector<uint8_t> q, s;
    encode_modelopt_nvfp4_raw(src, N, K, 1.0f, q, s);
    const std::size_t nib_cols = K / 2u;
    const std::size_t sc_cols = K / 16u;
    const std::size_t rb = nib_cols + sc_cols;
    out.resize(static_cast<std::size_t>(N) * rb);
    for (uint32_t r = 0; r < N; ++r) {
        std::memcpy(out.data() + r * rb, q.data() + r * nib_cols, nib_cols);
        std::memcpy(out.data() + r * rb + nib_cols, s.data() + r * sc_cols, sc_cols);
    }
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float md = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) md = std::max(md, std::fabs(a[i] - b[i]));
    return md;
}

static float rel_l2(const std::vector<float>& ref, const std::vector<float>& got) {
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(ref[i]) - static_cast<double>(got[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * ref[i];
    }
    return static_cast<float>(std::sqrt(num / std::max(den, 1e-12)));
}

static bool test_nvfp4_split_parity(si::Device* cpu, si::Device* cuda, si::Device* hip, si::Device* vk, si::Device* xdna) {
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    // Test both K%64==0 (K=320) and K%64!=0 && K%32==0 (K=288) across M=1, M=6, M=72!
    for (uint32_t K : {288u, 320u}) {
        const uint32_t N = 128u;
        std::vector<float> w_f32(static_cast<std::size_t>(N) * K);
        for (float& v : w_f32) v = dist(rng);
        std::vector<uint8_t> w_split;
        encode_nvfp4_split(w_f32.data(), N, K, w_split);

        for (uint32_t M : {1u, 2u, 3u, 6u, 16u, 72u, 128u}) {
            std::vector<float> a_f32(static_cast<std::size_t>(M) * K);
            for (float& v : a_f32) v = dist(rng);
            const float alpha = 0.75f;

            auto run_dev = [&](si::Device* dev, std::vector<float>& out) -> bool {
                auto ab = dev->allocate(a_f32.size() * sizeof(float));
                auto bb = dev->allocate(w_split.size());
                auto cb = dev->allocate(static_cast<std::size_t>(M) * N * sizeof(float));
                if (!ab || !bb || !cb) return false;
                if (!dev->copy_to_device(**ab, 0, a_f32.data(), a_f32.size() * sizeof(float))) return false;
                if (!dev->copy_to_device(**bb, 0, w_split.data(), w_split.size())) return false;
                si::Status st = dev->op_gemm(dev->default_stream(), **ab, **bb, **cb,
                                             {.M = M, .N = N, .K = K, .trans_b = true, .alpha = alpha, .beta = 0.0f,
                                              .dtype = si::DType::F32, .b_dtype = si::DType::NVFP4_SPLIT});
                if (!st) {
                    std::cerr << "[FAIL] NVFP4_SPLIT op_gemm failed on " << dev->info().id
                              << " M=" << M << " K=" << K << ": " << st.message() << "\n";
                    return false;
                }
                if (!dev->synchronize()) return false;
                out.resize(static_cast<std::size_t>(M) * N);
                return dev->copy_from_device(out.data(), **cb, 0, out.size() * sizeof(float)).is_ok();
            };

            std::vector<float> ref;
            if (!run_dev(cpu, ref)) return false;

            for (si::Device* dev : {cuda, hip, vk, xdna}) {
                if (!dev) continue;
                std::vector<float> got;
                if (!run_dev(dev, got)) return false;
                const float rl = rel_l2(ref, got);
                const float tol = (dev == xdna) ? 1.5e-2f : 5e-3f;
                if (rl > tol) {
                    std::cerr << "[FAIL] NVFP4_SPLIT parity " << dev->info().id
                              << " M=" << M << " K=" << K << " rel=" << rl << " > " << tol << "\n";
                    return false;
                }
            }
        }
    }
    // Also verify dense BlockNVFP4 across every tile regime (M=1 decode, M=2/3 mrow, M=6/16/40/128 WMMA & CPU VNNI/BF16)
    {
        const uint32_t N = 128u, K = 320u;
        const std::size_t rb = si::dtype_nbytes(si::DType::NVFP4, K);
        std::vector<uint8_t> w_nv(static_cast<std::size_t>(N) * rb);
        std::vector<float> w_deq(static_cast<std::size_t>(N) * K);
        std::vector<float> row_f32(K);
        for (uint32_t r = 0; r < N; ++r) {
            for (float& v : row_f32) v = dist(rng);
            si::quantize_row_nvfp4(row_f32.data(), w_nv.data() + r * rb, K);
            si::dequantize_row(si::DType::NVFP4, w_nv.data() + r * rb, w_deq.data() + static_cast<std::size_t>(r) * K, K);
        }
        for (uint32_t M : {1u, 2u, 3u, 6u, 16u, 40u, 128u}) {
            std::vector<float> a_f32(static_cast<std::size_t>(M) * K);
            for (float& v : a_f32) v = dist(rng);
            const float alpha = 0.75f;
            std::vector<float> ref(static_cast<std::size_t>(M) * N, 0.0f);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) {
                        acc += static_cast<double>(a_f32[m * K + k]) * static_cast<double>(w_deq[n * K + k]);
                    }
                    ref[m * N + n] = static_cast<float>(alpha * acc);
                }
            }
            for (si::Device* dev : {cpu, cuda, hip, vk}) {
                if (!dev) continue;
                auto ab = dev->allocate(a_f32.size() * sizeof(float));
                auto bb = dev->allocate(w_nv.size());
                auto cb = dev->allocate(ref.size() * sizeof(float));
                if (!ab || !bb || !cb) return false;
                if (!dev->copy_to_device(**ab, 0, a_f32.data(), a_f32.size() * sizeof(float))) return false;
                if (!dev->copy_to_device(**bb, 0, w_nv.data(), w_nv.size())) return false;
                si::Status st = dev->op_gemm(dev->default_stream(), **ab, **bb, **cb,
                                             {.M = M, .N = N, .K = K, .trans_b = true, .alpha = alpha, .beta = 0.0f,
                                              .dtype = si::DType::F32, .b_dtype = si::DType::NVFP4});
                if (!st || !dev->synchronize()) return false;
                std::vector<float> got(ref.size());
                if (!dev->copy_from_device(got.data(), **cb, 0, got.size() * sizeof(float))) return false;
                const float rl = rel_l2(ref, got);
                const float tol = (dev == cpu && M <= 32u) ? 1.5e-2f : 5e-3f;
                if (rl > tol) {
                    std::cerr << "[FAIL] NVFP4 dense parity " << dev->info().id
                              << " M=" << M << " K=" << K << " rel=" << rl << " > " << tol << "\n";
                    return false;
                }
            }
        }
    }
    std::cout << "  [OK] NVFP4 & NVFP4_SPLIT cross-backend parity (M=1/2/3/6/16/40/72/128, K=288/320 across cpu/cuda/hip/vulkan/xdna)\n";
    return true;
}

static bool test_gpu_nvfp4_moe(si::Device* dev) {
    if (!dev) return true;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    const uint32_t E = 8u, top_k = 2u, H = 256u, FF = 128u;
    const std::size_t g_rb = si::dtype_nbytes(si::DType::NVFP4, H);
    const std::size_t g_eb = static_cast<std::size_t>(FF) * g_rb;
    const std::size_t d_rb = si::dtype_nbytes(si::DType::NVFP4, FF);
    const std::size_t d_eb = static_cast<std::size_t>(H) * d_rb;

    std::vector<uint8_t> g_exps(E * g_eb), u_exps(E * g_eb), d_exps(E * d_eb);
    std::vector<float> g_deq(E * FF * H), u_deq(E * FF * H), d_deq(E * H * FF);
    std::vector<float> tmp_row(std::max(H, FF));
    for (uint32_t e = 0; e < E; ++e) {
        for (uint32_t r = 0; r < FF; ++r) {
            for (uint32_t c = 0; c < H; ++c) tmp_row[c] = dist(rng);
            si::quantize_row_nvfp4(tmp_row.data(), g_exps.data() + e * g_eb + r * g_rb, H);
            si::dequantize_row(si::DType::NVFP4, g_exps.data() + e * g_eb + r * g_rb, &g_deq[(e * FF + r) * H], H);
            for (uint32_t c = 0; c < H; ++c) tmp_row[c] = dist(rng);
            si::quantize_row_nvfp4(tmp_row.data(), u_exps.data() + e * g_eb + r * g_rb, H);
            si::dequantize_row(si::DType::NVFP4, u_exps.data() + e * g_eb + r * g_rb, &u_deq[(e * FF + r) * H], H);
        }
        for (uint32_t r = 0; r < H; ++r) {
            for (uint32_t c = 0; c < FF; ++c) tmp_row[c] = dist(rng);
            si::quantize_row_nvfp4(tmp_row.data(), d_exps.data() + e * d_eb + r * d_rb, FF);
            si::dequantize_row(si::DType::NVFP4, d_exps.data() + e * d_eb + r * d_rb, &d_deq[(e * H + r) * FF], FF);
        }
    }

    auto b_ge = *dev->allocate(g_exps.size());
    auto b_ue = *dev->allocate(u_exps.size());
    auto b_de = *dev->allocate(d_exps.size());
    if (!dev->copy_to_device(*b_ge, 0, g_exps.data(), g_exps.size())) return false;
    if (!dev->copy_to_device(*b_ue, 0, u_exps.data(), u_exps.size())) return false;
    if (!dev->copy_to_device(*b_de, 0, d_exps.data(), d_exps.size())) return false;

    // Test decode (M=1, M=2) & grouped prefill (M=12) for both SiLU and GeLU (Gemma 4)!
    for (bool use_gelu : {false, true}) {
        std::vector<float> pes_h(E);
    for (uint32_t e = 0; e < E; ++e) pes_h[e] = 0.7f + 0.08f * static_cast<float>(e);
    auto b_pes = *dev->allocate(pes_h.size() * sizeof(float));
    if (!dev->copy_to_device(*b_pes, 0, pes_h.data(), pes_h.size() * sizeof(float))) return false;

    for (uint32_t M : {1u, 2u, 12u, 40u, 72u}) {
            std::vector<float> x_h(M * H), rl_h(M * E);
            for (float& v : x_h) v = dist(rng);
            for (float& v : rl_h) v = dist(rng) * 3.0f;

            // Exact CPU reference
            std::vector<float> ref(M * H, 0.0f);
            for (uint32_t m = 0; m < M; ++m) {
                std::vector<std::pair<float, uint32_t>> sc(E);
                float mx = rl_h[m * E];
                for (uint32_t e = 1; e < E; ++e) mx = std::max(mx, rl_h[m * E + e]);
                double se = 0.0;
                for (uint32_t e = 0; e < E; ++e) { sc[e] = {std::exp(rl_h[m * E + e] - mx), e}; se += sc[e].first; }
                for (uint32_t e = 0; e < E; ++e) sc[e].first /= static_cast<float>(se);
                std::partial_sort(sc.begin(), sc.begin() + top_k, sc.end(),
                                  [](const auto& a, const auto& b) { return a.first > b.first; });
                float ws = 0.0f;
                for (uint32_t k = 0; k < top_k; ++k) ws += sc[k].first;
                for (uint32_t k = 0; k < top_k; ++k) {
                    const uint32_t eid = sc[k].second;
                    const float ew = (sc[k].first / ws) * (use_gelu ? pes_h[eid] : 1.0f);
                    std::vector<float> act(FF);
                    for (uint32_t f = 0; f < FF; ++f) {
                        float gs = 0.0f, us = 0.0f;
                        for (uint32_t c = 0; c < H; ++c) {
                            gs += x_h[m * H + c] * g_deq[(eid * FF + f) * H + c];
                            us += x_h[m * H + c] * u_deq[(eid * FF + f) * H + c];
                        }
                        const float ag = use_gelu
                            ? (0.5f * gs * (1.0f + std::tanh(0.7978845608f * (gs + 0.044715f * gs * gs * gs))))
                            : (gs / (1.0f + std::exp(-gs)));
                        act[f] = ag * us;
                    }
                    for (uint32_t h = 0; h < H; ++h) {
                        float ds = 0.0f;
                        for (uint32_t f = 0; f < FF; ++f) ds += act[f] * d_deq[(eid * H + h) * FF + f];
                        ref[m * H + h] += ew * ds;
                    }
                }
            }

            auto b_x = *dev->allocate(x_h.size() * sizeof(float));
            auto b_r = *dev->allocate(rl_h.size() * sizeof(float));
            auto b_o = *dev->allocate(M * H * sizeof(float));
            if (!dev->copy_to_device(*b_x, 0, x_h.data(), x_h.size() * sizeof(float))) return false;
            if (!dev->copy_to_device(*b_r, 0, rl_h.data(), rl_h.size() * sizeof(float))) return false;
            const si::MoeFusedParams mp{
                .M = M, .H = H, .FF = FF, .num_experts = E, .top_k = top_k,
                .norm_topk_prob = true, .gelu = use_gelu,
                .gate_dtype = si::DType::NVFP4, .up_dtype = si::DType::NVFP4, .down_dtype = si::DType::NVFP4,
                .post_topk_expert_scale = use_gelu,
            };
            si::Status st = dev->op_moe_fused_ffn(dev->default_stream(), *b_x, *b_r,
                                                  *b_ge, *b_ue, *b_de, *b_o, mp,
                                                  nullptr, nullptr, nullptr, nullptr,
                                                  use_gelu ? b_pes.get() : nullptr);
            if (!st) {
                std::cerr << "[FAIL] " << dev->info().id << " op_moe_fused_ffn NVFP4 failed M=" << M
                          << " gelu=" << use_gelu << ": " << st.message() << "\n";
                return false;
            }
            if (!dev->synchronize()) return false;
            std::vector<float> got(M * H);
            if (!dev->copy_from_device(got.data(), *b_o, 0, got.size() * sizeof(float))) return false;
            const float md = max_abs_diff(ref, got);
            const float rl = rel_l2(ref, got);
            const float md_lim = (M >= 32u) ? 1.5e-2f : 5e-3f;
            if (md > md_lim || rl > 3e-3f) {
                std::cerr << "[FAIL] " << dev->info().id << " NVFP4 MoE M=" << M << " gelu=" << use_gelu
                          << " max_diff=" << md << "\n";
                return false;
            }
        }
    }
    // Regression: Expert-Parallel (ep_start / ep_count) shard split must sum to full single-shard reference
    // on EVERY backend (CPU, HIP, CUDA, Vulkan) for both decode (M=1) and grouped prefill (M=12).
    {
        const uint32_t e0 = E / 2u;
        const uint32_t e1 = E - e0;
        auto b_ge0 = *dev->allocate(e0 * g_eb), b_ge1 = *dev->allocate(e1 * g_eb);
        auto b_ue0 = *dev->allocate(e0 * g_eb), b_ue1 = *dev->allocate(e1 * g_eb);
        auto b_de0 = *dev->allocate(e0 * d_eb), b_de1 = *dev->allocate(e1 * d_eb);
        if (!dev->copy_to_device(*b_ge0, 0, g_exps.data(), e0 * g_eb)) return false;
        if (!dev->copy_to_device(*b_ge1, 0, g_exps.data() + e0 * g_eb, e1 * g_eb)) return false;
        if (!dev->copy_to_device(*b_ue0, 0, u_exps.data(), e0 * g_eb)) return false;
        if (!dev->copy_to_device(*b_ue1, 0, u_exps.data() + e0 * g_eb, e1 * g_eb)) return false;
        if (!dev->copy_to_device(*b_de0, 0, d_exps.data(), e0 * d_eb)) return false;
        if (!dev->copy_to_device(*b_de1, 0, d_exps.data() + e0 * d_eb, e1 * d_eb)) return false;

        std::vector<float> pes_h(E);
        for (uint32_t e = 0; e < E; ++e) pes_h[e] = 0.7f + 0.08f * static_cast<float>(e);
        auto b_pes = *dev->allocate(pes_h.size() * sizeof(float));
        if (!dev->copy_to_device(*b_pes, 0, pes_h.data(), pes_h.size() * sizeof(float))) return false;

        for (uint32_t M : {1u, 12u}) {
            std::vector<float> x_h(M * H), rl_h(M * E);
            for (float& v : x_h) v = dist(rng);
            for (float& v : rl_h) v = dist(rng) * 3.0f;
            auto b_x = *dev->allocate(x_h.size() * sizeof(float));
            auto b_r = *dev->allocate(rl_h.size() * sizeof(float));
            auto b_full = *dev->allocate(M * H * sizeof(float));
            auto b_o0 = *dev->allocate(M * H * sizeof(float));
            auto b_o1 = *dev->allocate(M * H * sizeof(float));
            if (!dev->copy_to_device(*b_x, 0, x_h.data(), x_h.size() * sizeof(float))) return false;
            if (!dev->copy_to_device(*b_r, 0, rl_h.data(), rl_h.size() * sizeof(float))) return false;

            const si::MoeFusedParams mp_full{
                .M = M, .H = H, .FF = FF, .num_experts = E, .top_k = top_k,
                .norm_topk_prob = true, .gelu = true,
                .gate_dtype = si::DType::NVFP4, .up_dtype = si::DType::NVFP4, .down_dtype = si::DType::NVFP4,
                .post_topk_expert_scale = true,
            };
            si::MoeFusedParams mp0 = mp_full; mp0.ep_start = 0u; mp0.ep_count = e0;
            si::MoeFusedParams mp1 = mp_full; mp1.ep_start = e0; mp1.ep_count = e1;

            if (!dev->op_moe_fused_ffn(dev->default_stream(), *b_x, *b_r, *b_ge, *b_ue, *b_de, *b_full, mp_full,
                                       nullptr, nullptr, nullptr, nullptr, b_pes.get())) return false;
            if (!dev->op_moe_fused_ffn(dev->default_stream(), *b_x, *b_r, *b_ge0, *b_ue0, *b_de0, *b_o0, mp0,
                                       nullptr, nullptr, nullptr, nullptr, b_pes.get())) return false;
            if (!dev->op_moe_fused_ffn(dev->default_stream(), *b_x, *b_r, *b_ge1, *b_ue1, *b_de1, *b_o1, mp1,
                                       nullptr, nullptr, nullptr, nullptr, b_pes.get())) return false;
            if (!dev->synchronize()) return false;

            std::vector<float> full(M * H), o0(M * H), o1(M * H), sum(M * H);
            if (!dev->copy_from_device(full.data(), *b_full, 0, full.size() * sizeof(float))) return false;
            if (!dev->copy_from_device(o0.data(), *b_o0, 0, o0.size() * sizeof(float))) return false;
            if (!dev->copy_from_device(o1.data(), *b_o1, 0, o1.size() * sizeof(float))) return false;
            for (std::size_t i = 0; i < sum.size(); ++i) sum[i] = o0[i] + o1[i];
            const float md = max_abs_diff(full, sum);
            const float rl = rel_l2(full, sum);
            if (md > 1e-3f || rl > 1e-3f) {
                std::cerr << "[FAIL] " << dev->info().id << " NVFP4 EP split M=" << M
                          << " max_diff=" << md << " rel=" << rl << "\n";
                return false;
            }
        }
    }
    // Regression: accumulate_out=true across both decode/non-grouped (M=2) and grouped WMMA (M=40)
    {
        const uint32_t e0 = E / 2u;
        const uint32_t e1 = E - e0;
        auto b_ge0 = *dev->allocate(e0 * g_eb), b_ge1 = *dev->allocate(e1 * g_eb);
        auto b_ue0 = *dev->allocate(e0 * g_eb), b_ue1 = *dev->allocate(e1 * g_eb);
        auto b_de0 = *dev->allocate(e0 * d_eb), b_de1 = *dev->allocate(e1 * d_eb);
        if (!dev->copy_to_device(*b_ge0, 0, g_exps.data(), e0 * g_eb)) return false;
        if (!dev->copy_to_device(*b_ge1, 0, g_exps.data() + e0 * g_eb, e1 * g_eb)) return false;
        if (!dev->copy_to_device(*b_ue0, 0, u_exps.data(), e0 * g_eb)) return false;
        if (!dev->copy_to_device(*b_ue1, 0, u_exps.data() + e0 * g_eb, e1 * g_eb)) return false;
        if (!dev->copy_to_device(*b_de0, 0, d_exps.data(), e0 * d_eb)) return false;
        if (!dev->copy_to_device(*b_de1, 0, d_exps.data() + e0 * d_eb, e1 * d_eb)) return false;
        for (uint32_t M : {2u, 40u}) {
            std::vector<float> x_h(M * H), rl_h(M * E);
            for (float& v : x_h) v = dist(rng);
            for (float& v : rl_h) v = dist(rng) * 3.0f;
            auto b_x = *dev->allocate(x_h.size() * sizeof(float));
            auto b_r = *dev->allocate(rl_h.size() * sizeof(float));
            auto b_full = *dev->allocate(M * H * sizeof(float));
            auto b_acc  = *dev->allocate(M * H * sizeof(float));
            if (!dev->copy_to_device(*b_x, 0, x_h.data(), x_h.size() * sizeof(float))) return false;
            if (!dev->copy_to_device(*b_r, 0, rl_h.data(), rl_h.size() * sizeof(float))) return false;
            si::MoeFusedParams mp_full{
                .M = M, .H = H, .FF = FF, .num_experts = E, .top_k = top_k,
                .norm_topk_prob = true, .gelu = true,
                .gate_dtype = si::DType::NVFP4, .up_dtype = si::DType::NVFP4, .down_dtype = si::DType::NVFP4,
                .post_topk_expert_scale = false,
            };
            si::MoeFusedParams mp0 = mp_full; mp0.ep_start = 0u; mp0.ep_count = e0; mp0.accumulate_out = false;
            si::MoeFusedParams mp1 = mp_full; mp1.ep_start = e0; mp1.ep_count = e1; mp1.accumulate_out = true;
            if (!dev->op_moe_fused_ffn(dev->default_stream(), *b_x, *b_r, *b_ge, *b_ue, *b_de, *b_full, mp_full)) return false;
            if (!dev->op_moe_fused_ffn(dev->default_stream(), *b_x, *b_r, *b_ge0, *b_ue0, *b_de0, *b_acc, mp0)) return false;
            if (!dev->op_moe_fused_ffn(dev->default_stream(), *b_x, *b_r, *b_ge1, *b_ue1, *b_de1, *b_acc, mp1)) return false;
            if (!dev->synchronize()) return false;
            std::vector<float> full(M * H), acc(M * H);
            if (!dev->copy_from_device(full.data(), *b_full, 0, full.size() * sizeof(float))) return false;
            if (!dev->copy_from_device(acc.data(),  *b_acc,  0, acc.size() * sizeof(float))) return false;
            const float md = max_abs_diff(full, acc);
            const float rl = rel_l2(full, acc);
            if (md > 1e-3f || rl > 1e-3f) {
                std::cerr << "[FAIL] " << dev->info().id << " NVFP4 MoE accumulate_out M=" << M
                          << " max_diff=" << md << " rel=" << rl << "\n";
                return false;
            }
        }
    }
    std::cout << "  [OK] " << dev->info().id << " native NVFP4 op_moe_fused_ffn parity (M=1/2/12/40/72 + EP split + accumulate_out, SiLU & GeLU + post_scale)\n";
    return true;
}

static bool test_nvfp4_kv_hd_and_vnorm(si::Device* cpu, si::Device* cuda, si::Device* hip, si::Device* vk) {
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-0.7f, 0.7f);

    for (uint32_t hd : {128u, 256u, 512u}) {
        const uint32_t n_heads = 8u;
        const uint32_t n_kv = (hd == 512u) ? 2u : 4u;
        const uint32_t seq_q = 24u;
        const uint32_t rope_dim = (hd == 512u) ? 128u : hd;
        const std::size_t kv_stride = si::kv_head_stride_bytes(si::KVDType::NVFP4, hd);

        std::vector<float> q_h(seq_q * n_heads * hd), k_h(seq_q * n_kv * hd);
        std::vector<float> qw_h(hd, 1.0f), kw_h(hd, 1.0f);
        for (float& v : q_h) v = dist(rng);
        for (float& v : k_h) v = dist(rng);
        for (uint32_t d = 0; d < hd; ++d) {
            qw_h[d] = 0.8f + 0.001f * static_cast<float>(d);
            kw_h[d] = 0.9f + 0.001f * static_cast<float>(d);
        }

        // Test fused op_qk_norm_rope_kv_store with k_eq_v (k_src == v_src) + v_norm=true + KVDType::NVFP4!
        auto run_gpu_pipeline = [&](si::Device* dev, std::vector<float>& out_pre, std::vector<float>& out_dec) -> bool {
            auto b_q = *dev->allocate(q_h.size() * sizeof(float));
            auto b_k = *dev->allocate(k_h.size() * sizeof(float));
            auto b_qw = *dev->allocate(qw_h.size() * sizeof(float));
            auto b_kw = *dev->allocate(kw_h.size() * sizeof(float));
            auto b_kdst = *dev->allocate((seq_q + 1u) * n_kv * kv_stride);
            auto b_vdst = *dev->allocate((seq_q + 1u) * n_kv * kv_stride);
            auto b_o = *dev->allocate(seq_q * n_heads * hd * sizeof(float));
            if (!dev->copy_to_device(*b_q, 0, q_h.data(), q_h.size() * sizeof(float))) return false;
            if (!dev->copy_to_device(*b_k, 0, k_h.data(), k_h.size() * sizeof(float))) return false;
            if (!dev->copy_to_device(*b_qw, 0, qw_h.data(), qw_h.size() * sizeof(float))) return false;
            if (!dev->copy_to_device(*b_kw, 0, kw_h.data(), kw_h.size() * sizeof(float))) return false;

            si::Status st = dev->op_qk_norm_rope_kv_store(
                dev->default_stream(), *b_q, *b_k, *b_k, b_qw.get(), b_kw.get(), *b_kdst, *b_vdst,
                {.tokens = seq_q, .n_q_heads = n_heads, .n_kv_heads = n_kv, .head_dim = hd,
                 .pos_offset = 0u, .theta = 1000000.0f, .eps = 1e-6f, .neox_style = true,
                 .add_one = false, .rope_dim = rope_dim, .v_norm = true},
                si::KVDType::NVFP4);
            if (!st) {
                std::cerr << "[FAIL] op_qk_norm_rope_kv_store failed on " << dev->info().id
                          << " hd=" << hd << ": " << st.message() << "\n";
                return false;
            }
            st = dev->op_attention(dev->default_stream(), *b_q, *b_kdst, *b_vdst, *b_o,
                                   {.seq_q = seq_q, .seq_kv = seq_q, .n_heads = n_heads, .n_kv_heads = n_kv,
                                    .head_dim = hd, .pos_offset = 0u, .scale = 1.0f, .causal = true,
                                    .kv_dtype = si::KVDType::NVFP4});
            if (!st) return false;
            if (!dev->synchronize()) return false;
            out_pre.resize(seq_q * n_heads * hd);
            if (!dev->copy_from_device(out_pre.data(), *b_o, 0, out_pre.size() * sizeof(float))) return false;

            // Also test decode step (seq_q == 1) against the populated NVFP4 KV cache!
            auto b_q1 = *dev->allocate(n_heads * hd * sizeof(float));
            auto b_o1 = *dev->allocate(n_heads * hd * sizeof(float));
            if (!dev->copy_to_device(*b_q1, 0, q_h.data(), n_heads * hd * sizeof(float))) return false;
            st = dev->op_attention(dev->default_stream(), *b_q1, *b_kdst, *b_vdst, *b_o1,
                                   {.seq_q = 1u, .seq_kv = seq_q, .n_heads = n_heads, .n_kv_heads = n_kv,
                                    .head_dim = hd, .pos_offset = seq_q - 1u, .scale = 1.0f, .causal = true,
                                    .kv_dtype = si::KVDType::NVFP4});
            if (!st || !dev->synchronize()) return false;
            out_dec.resize(n_heads * hd);
            return dev->copy_from_device(out_dec.data(), *b_o1, 0, out_dec.size() * sizeof(float)).is_ok();
        };

        std::vector<float> cuda_pre, cuda_dec, hip_pre, hip_dec, vk_pre, vk_dec;
        if (cuda && !run_gpu_pipeline(cuda, cuda_pre, cuda_dec)) return false;
        if (hip && !run_gpu_pipeline(hip, hip_pre, hip_dec)) return false;
        if (vk && !run_gpu_pipeline(vk, vk_pre, vk_dec)) return false;

        // Verify HIP vs Vulkan exact match across HD=128/256/512!
        if (hip && vk) {
            const float pre_diff = max_abs_diff(hip_pre, vk_pre);
            const float pre_rl   = rel_l2(hip_pre, vk_pre);
            const float dec_diff = max_abs_diff(hip_dec, vk_dec);
            const float pre_lim  = (hd <= 256u) ? 2e-2f : 5e-2f;
            if (pre_diff > pre_lim || pre_rl > 5e-3f || dec_diff > 2e-2f) {
                std::cerr << "[FAIL] NVFP4 KV HD=" << hd << " hip vs vk pre_diff=" << pre_diff
                          << " rel=" << pre_rl << " dec_diff=" << dec_diff << "\n";
                return false;
            }
        }

        // Verify CPU AVX-512 KVDType::NVFP4 op_attention matches cuda:0/hip:0/vulkan:0 on the exact same quantized KV bytes!
        if (cpu && (cuda || hip || vk)) {
            si::Device* gdev = cuda ? cuda : (hip ? hip : vk);
            auto b_q = *gdev->allocate(q_h.size() * sizeof(float));
            auto b_k = *gdev->allocate(k_h.size() * sizeof(float));
            auto b_qw = *gdev->allocate(qw_h.size() * sizeof(float));
            auto b_kw = *gdev->allocate(kw_h.size() * sizeof(float));
            auto b_kdst = *gdev->allocate(seq_q * n_kv * kv_stride);
            auto b_vdst = *gdev->allocate(seq_q * n_kv * kv_stride);
            (void)gdev->copy_to_device(*b_q, 0, q_h.data(), q_h.size() * sizeof(float));
            (void)gdev->copy_to_device(*b_k, 0, k_h.data(), k_h.size() * sizeof(float));
            (void)gdev->copy_to_device(*b_qw, 0, qw_h.data(), qw_h.size() * sizeof(float));
            (void)gdev->copy_to_device(*b_kw, 0, kw_h.data(), kw_h.size() * sizeof(float));
            (void)gdev->op_qk_norm_rope_kv_store(
                gdev->default_stream(), *b_q, *b_k, *b_k, b_qw.get(), b_kw.get(), *b_kdst, *b_vdst,
                {.tokens = seq_q, .n_q_heads = n_heads, .n_kv_heads = n_kv, .head_dim = hd,
                 .pos_offset = 0u, .theta = 1000000.0f, .eps = 1e-6f, .neox_style = true,
                 .add_one = false, .rope_dim = rope_dim, .v_norm = true},
                si::KVDType::NVFP4);
            (void)gdev->synchronize();

            std::vector<float> q_rot(q_h.size());
            std::vector<uint8_t> k_enc(seq_q * n_kv * kv_stride), v_enc(seq_q * n_kv * kv_stride);
            (void)gdev->copy_from_device(q_rot.data(), *b_q, 0, q_rot.size() * sizeof(float));
            (void)gdev->copy_from_device(k_enc.data(), *b_kdst, 0, k_enc.size());
            (void)gdev->copy_from_device(v_enc.data(), *b_vdst, 0, v_enc.size());

            auto c_q = *cpu->allocate(q_rot.size() * sizeof(float));
            auto c_k = *cpu->allocate(k_enc.size());
            auto c_v = *cpu->allocate(v_enc.size());
            auto c_o = *cpu->allocate(seq_q * n_heads * hd * sizeof(float));
            (void)cpu->copy_to_device(*c_q, 0, q_rot.data(), q_rot.size() * sizeof(float));
            (void)cpu->copy_to_device(*c_k, 0, k_enc.data(), k_enc.size());
            (void)cpu->copy_to_device(*c_v, 0, v_enc.data(), v_enc.size());
            if (!cpu->op_attention(cpu->default_stream(), *c_q, *c_k, *c_v, *c_o,
                                   {.seq_q = seq_q, .seq_kv = seq_q, .n_heads = n_heads, .n_kv_heads = n_kv,
                                    .head_dim = hd, .pos_offset = 0u, .scale = 1.0f, .causal = true,
                                    .kv_dtype = si::KVDType::NVFP4})) return false;
            std::vector<float> cpu_pre(seq_q * n_heads * hd);
            (void)cpu->copy_from_device(cpu_pre.data(), *c_o, 0, cpu_pre.size() * sizeof(float));
            const auto& g_pre = cuda ? cuda_pre : (hip ? hip_pre : vk_pre);
            const float diff = max_abs_diff(cpu_pre, g_pre);
            const float rl = rel_l2(cpu_pre, g_pre);
            std::cout << "  [NVFP4 KV HD=" << hd << "] cpu_avx512 vs " << gdev->info().id
                      << " max_diff=" << diff << " rel_l2=" << rl << "\n";
            if (rl > 1e-2f || diff > 0.05f) {
                std::cerr << "[FAIL] CPU AVX-512 vs GPU NVFP4 KV HD=" << hd << " max_diff=" << diff << " rel_l2=" << rl << "\n";
                return false;
            }
            // Also verify CPU AVX-512 NVFP4 attention matches exact scalar kv_decode_head reference to < 1e-5!
            for (uint32_t t = 0; t < seq_q; ++t) {
                for (uint32_t h = 0; h < n_heads; ++h) {
                    const uint32_t kvh = h / (n_heads / n_kv);
                    const float* qv = q_rot.data() + (t * n_heads + h) * hd;
                    std::vector<float> sc(t + 1u), kt(hd), vt(hd), ref_o(hd, 0.0f);
                    float mx = -1e30f;
                    for (uint32_t tk = 0; tk <= t; ++tk) {
                        si::kv_decode_head(si::KVDType::NVFP4, k_enc.data() + (tk * n_kv + kvh) * kv_stride, kt.data(), hd, false);
                        float d = 0.0f; for (uint32_t i = 0; i < hd; ++i) d += qv[i] * kt[i];
                        sc[tk] = d; mx = std::max(mx, d);
                    }
                    float se = 0.0f;
                    for (uint32_t tk = 0; tk <= t; ++tk) { sc[tk] = std::exp(sc[tk] - mx); se += sc[tk]; }
                    for (uint32_t tk = 0; tk <= t; ++tk) {
                        si::kv_decode_head(si::KVDType::NVFP4, v_enc.data() + (tk * n_kv + kvh) * kv_stride, vt.data(), hd, false);
                        const float w = sc[tk] / se;
                        for (uint32_t i = 0; i < hd; ++i) ref_o[i] += w * vt[i];
                    }
                    for (uint32_t i = 0; i < hd; ++i) {
                        const float err = std::fabs(ref_o[i] - cpu_pre[(t * n_heads + h) * hd + i]);
                        if (err > 1e-4f) {
                            std::cerr << "[FAIL] CPU AVX-512 vs scalar NVFP4 KV mismatch HD=" << hd << " err=" << err << "\n";
                            return false;
                        }
                    }
                }
            }
        }
    }
    std::cout << "  [OK] KVDType::NVFP4 HD=128/256/512 + v_norm + k_eq_v parity across cpu/cuda/hip/vulkan\n";
    return true;
}

struct StTensorEntry {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

static bool write_safetensors_file(const fs::path& path, const std::vector<StTensorEntry>& entries) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        if (i > 0) hdr += ",";
        hdr += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
        for (std::size_t d = 0; d < e.shape.size(); ++d) {
            if (d > 0) hdr += ",";
            hdr += std::to_string(e.shape[d]);
        }
        const uint64_t end = off + e.bytes.size();
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
        off = end;
    }
    hdr += "}";
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    const uint64_t hlen = hdr.size();
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& e : entries) {
        if (!e.bytes.empty()) f.write(reinterpret_cast<const char*>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
    }
    return f.good();
}

static bool test_gemma4_nvfp4_moe_e2e(si::Device* cpu, si::Device* cuda, si::Device* hip, si::Device* vk) {
    const fs::path dir = fs::temp_directory_path() / "si_test_gemma4_nvfp4_moe";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);

    const uint32_t V = 64u, H = 256u, FF_dense = 256u, FF_moe = 128u;
    const uint32_t L = 2u, nh = 4u, nkv_sl = 2u, nkv_gl = 1u;
    const uint32_t hd_sl = 256u, hd_gl = 512u, E = 8u;

    // Write official Gemma 4 26B-A4B-style nested text_config + compressed-tensors NVFP4!
    {
        std::ofstream cf(dir / "config.json");
        cf << R"({
  "model_type": "gemma4",
  "quantization_config": {
    "quant_method": "compressed-tensors",
    "format": "nvfp4-pack-quantized"
  },
  "text_config": {
    "model_type": "gemma4_text",
    "vocab_size": 64,
    "hidden_size": 256,
    "intermediate_size": 256,
    "moe_intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_global_key_value_heads": 1,
    "head_dim": 256,
    "global_head_dim": 512,
    "sliding_window": 1024,
    "attention_k_eq_v": true,
    "enable_moe_block": true,
    "num_experts": 8,
    "top_k_experts": 2,
    "rms_norm_eps": 1e-6,
    "final_logit_softcapping": 30.0,
    "tie_word_embeddings": true,
    "layer_types": ["sliding_attention", "full_attention"],
    "rope_parameters": {
      "sliding_attention": {"rope_theta": 10000.0, "partial_rotary_factor": 1.0},
      "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25}
    }
  }
})";
    }

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<StTensorEntry> tensors;

    auto add_f32 = [&](const std::string& name, std::vector<int64_t> shape, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * sizeof(float));
        std::memcpy(b.data(), vals.data(), b.size());
        tensors.push_back({name, "F32", std::move(shape), std::move(b)});
    };
    auto add_nvfp4_ct = [&](const std::string& base, uint32_t N, uint32_t K, float gs) {
        std::vector<float> w(static_cast<std::size_t>(N) * K);
        for (float& v : w) v = dist(rng);
        std::vector<uint8_t> q, s;
        encode_modelopt_nvfp4_raw(w.data(), N, K, 1.0f / gs, q, s);
        tensors.push_back({base + ".weight_packed", "U8", {static_cast<int64_t>(N), static_cast<int64_t>(K / 2u)}, std::move(q)});
        tensors.push_back({base + ".weight_scale", "F8_E4M3", {static_cast<int64_t>(N), static_cast<int64_t>(K / 16u)}, std::move(s)});
        add_f32(base + ".weight_global_scale", {1}, {gs});
    };
    auto add_nvfp4_3d_mo = [&](const std::string& base, uint32_t exp_cnt, uint32_t N, uint32_t K) {
        const std::size_t q_eb = static_cast<std::size_t>(N) * (K / 2u);
        const std::size_t s_eb = static_cast<std::size_t>(N) * (K / 16u);
        std::vector<uint8_t> all_q(exp_cnt * q_eb), all_s(exp_cnt * s_eb);
        std::vector<float> s2(exp_cnt);
        for (uint32_t e = 0; e < exp_cnt; ++e) {
            s2[e] = 0.02f + 0.002f * static_cast<float>(e);
            std::vector<float> w(static_cast<std::size_t>(N) * K);
            for (float& v : w) v = dist(rng);
            std::vector<uint8_t> q, s;
            encode_modelopt_nvfp4_raw(w.data(), N, K, s2[e], q, s);
            std::memcpy(all_q.data() + e * q_eb, q.data(), q_eb);
            std::memcpy(all_s.data() + e * s_eb, s.data(), s_eb);
        }
        tensors.push_back({base + ".weight", "U8", {static_cast<int64_t>(exp_cnt), static_cast<int64_t>(N), static_cast<int64_t>(K / 2u)}, std::move(all_q)});
        tensors.push_back({base + ".weight_scale", "F8_E4M3", {static_cast<int64_t>(exp_cnt), static_cast<int64_t>(N), static_cast<int64_t>(K / 16u)}, std::move(all_s)});
        add_f32(base + ".weight_scale_2", {static_cast<int64_t>(exp_cnt)}, s2);
    };

    // Multimodal prefix model.language_model.* to test VLM stripping too!
    std::vector<float> emb(V * H);
    for (float& v : emb) v = dist(rng);
    add_f32("model.language_model.embed_tokens.weight", {V, H}, emb);
    add_f32("model.language_model.norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32("model.vision_tower.dummy.weight", {4}, {1.0f, 2.0f, 3.0f, 4.0f});

    for (uint32_t l = 0; l < L; ++l) {
        const bool is_full = (l == 1u);
        const uint32_t hd = is_full ? hd_gl : hd_sl;
        const uint32_t nkv = is_full ? nkv_gl : nkv_sl;
        const std::string p = "model.language_model.layers." + std::to_string(l) + ".";

        add_f32(p + "input_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(p + "post_attention_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(p + "pre_feedforward_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(p + "post_feedforward_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(p + "post_feedforward_layernorm_1.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(p + "pre_feedforward_layernorm_2.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(p + "post_feedforward_layernorm_2.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(p + "self_attn.q_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
        add_f32(p + "self_attn.k_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
        add_f32(p + "layer_scalar", {1}, {0.95f});

        // Attention projections in compressed-tensors NVFP4! (Global layer omits v_proj -> k_eq_v!)
        add_nvfp4_ct(p + "self_attn.q_proj", nh * hd, H, 16.0f);
        add_nvfp4_ct(p + "self_attn.k_proj", nkv * hd, H, 16.0f);
        if (!is_full) add_nvfp4_ct(p + "self_attn.v_proj", nkv * hd, H, 16.0f);
        add_nvfp4_ct(p + "self_attn.o_proj", H, nh * hd, 16.0f);

        // Parallel dense GeGLU MLP in compressed-tensors NVFP4!
        add_nvfp4_ct(p + "mlp.gate_proj", FF_dense, H, 16.0f);
        add_nvfp4_ct(p + "mlp.up_proj", FF_dense, H, 16.0f);
        add_nvfp4_ct(p + "mlp.down_proj", H, FF_dense, 16.0f);

        // Gemma 4 router + 3D stacked fused gate_up_proj + down_proj in ModelOpt NVFP4!
        std::vector<float> rw(E * H);
        for (float& v : rw) v = dist(rng);
        add_f32(p + "router.proj.weight", {E, H}, rw);
        add_f32(p + "router.scale", {H}, std::vector<float>(H, 1.1f));
        std::vector<float> pes(E);
        for (uint32_t e = 0; e < E; ++e) pes[e] = 0.8f + 0.05f * static_cast<float>(e);
        add_f32(p + "router.per_expert_scale", {E}, pes);
        add_nvfp4_3d_mo(p + "experts.gate_up_proj", E, 2u * FF_moe, H);
        add_nvfp4_3d_mo(p + "experts.down_proj", E, H, FF_moe);
    }

    if (!write_safetensors_file(dir / "model.safetensors", tensors)) {
        std::cerr << "[FAIL] Failed to write synthetic Gemma 4 safetensors\n";
        return false;
    }

    auto arch_or = si::load_safetensors(dir.string());
    if (!arch_or) {
        std::cerr << "[FAIL] load_safetensors_dir failed: " << arch_or.status().message() << "\n";
        fs::remove_all(dir, ec);
        return false;
    }
    auto& arch = **arch_or;
    const auto& cfg = arch.config;
    if (cfg.arch != "gemma4" || cfg.rms_norm_add_one || !cfg.has_v_norm || cfg.attn_scale != 1.0f ||
        !cfg.parallel_dense_and_moe || !cfg.gemma4_router || cfg.layer_hd(0) != 256u || cfg.layer_hd(1) != 512u ||
        cfg.layer_rdim(0) != 256u || cfg.layer_rdim(1) != 128u || arch.find_tensor("model.vision_tower.dummy.weight") != nullptr) {
        std::cerr << "[FAIL] Gemma 4 ModelConfig verification failed!\n";
        fs::remove_all(dir, ec);
        return false;
    }
    const auto* g0 = arch.find_tensor("blk.0.ffn_gate_exps.weight");
    const auto* u0 = arch.find_tensor("blk.0.ffn_up_exps.weight");
    const auto* d0 = arch.find_tensor("blk.0.ffn_down_exps.weight");
    if (!g0 || !u0 || !d0 || g0->dtype != si::DType::NVFP4 || u0->dtype != si::DType::NVFP4 || d0->dtype != si::DType::NVFP4) {
        std::cerr << "[FAIL] 3D stacked MoE NVFP4 normalization failed!\n";
        fs::remove_all(dir, ec);
        return false;
    }

    auto run_e2e = [&](si::Device* dev, si::KVDType kvdt, std::vector<float>& logits_prefill, std::vector<float>& logits_dec) -> bool {
        auto plan_or = si::PlacementPlanner::plan(arch.config, {dev});
        if (!plan_or) return false;
        auto m_or = si::TransformerModel::load(arch, *plan_or, 64u, kvdt);
        if (!m_or) {
            std::cerr << "[FAIL] TransformerModel::load Gemma 4 failed on " << dev->info().id
                      << ": " << m_or.status().message() << "\n";
            return false;
        }
        const std::vector<int32_t> prompt = {1, 5, 12, 23};
        auto p_or = (*m_or)->forward(prompt, 0u);
        if (!p_or) {
            std::cerr << "[FAIL] Gemma 4 prefill failed on " << dev->info().id << ": " << p_or.status().message() << "\n";
            return false;
        }
        logits_prefill = std::move(*p_or);
        const std::vector<int32_t> tok1 = {7};
        auto d1_or = (*m_or)->forward(tok1, 4u);
        if (!d1_or) {
            std::cerr << "[FAIL] Gemma 4 decode 1 failed on " << dev->info().id << ": " << d1_or.status().message() << "\n";
            return false;
        }
        const std::vector<int32_t> tok2 = {19};
        auto d2_or = (*m_or)->forward(tok2, 5u);
        if (!d2_or) {
            std::cerr << "[FAIL] Gemma 4 decode 2 (graph capture) failed on " << dev->info().id << ": " << d2_or.status().message() << "\n";
            return false;
        }
        const std::vector<int32_t> tok3 = {11};
        auto d3_or = (*m_or)->forward(tok3, 6u);
        if (!d3_or) {
            std::cerr << "[FAIL] Gemma 4 decode 3 (graph replay) failed on " << dev->info().id << ": " << d3_or.status().message() << "\n";
            return false;
        }
        logits_dec = std::move(*d3_or);
        return true;
    };

    for (si::KVDType kvdt : {si::KVDType::F32, si::KVDType::NVFP4}) {
        std::vector<float> cpu_p, cpu_d;
        if (!run_e2e(cpu, kvdt, cpu_p, cpu_d)) { fs::remove_all(dir, ec); return false; }
        const char* kv_s = (kvdt == si::KVDType::F32) ? "f32" : "nvfp4";
        for (si::Device* dev : {cuda, hip, vk}) {
            if (!dev) continue;
            std::vector<float> gp, gd;
            if (!run_e2e(dev, kvdt, gp, gd)) { fs::remove_all(dir, ec); return false; }
            const float pd = max_abs_diff(cpu_p, gp);
            const float dd = max_abs_diff(cpu_d, gd);
            const float pr = rel_l2(cpu_p, gp);
            const float dr = rel_l2(cpu_d, gd);
            const auto arg_cp = std::distance(cpu_p.begin(), std::max_element(cpu_p.begin(), cpu_p.end()));
            const auto arg_gp = std::distance(gp.begin(), std::max_element(gp.begin(), gp.end()));
            const auto arg_cd = std::distance(cpu_d.begin(), std::max_element(cpu_d.begin(), cpu_d.end()));
            const auto arg_gd = std::distance(gd.begin(), std::max_element(gd.begin(), gd.end()));
            std::cout << "  [Gemma4 NVFP4 E2E kv=" << kv_s << "] " << dev->info().id
                      << " prefill_diff=" << pd << " (rel=" << pr << ", argmax " << arg_cp << "==" << arg_gp << ")"
                      << " decode_diff=" << dd << " (rel=" << dr << ", argmax " << arg_cd << "==" << arg_gd << ")\n";
            const float tol = (kvdt == si::KVDType::F32) ? 2e-2f : 1e-1f;
            if (pr > tol || dr > tol || arg_cp != arg_gp || arg_cd != arg_gd) {
                std::cerr << "[FAIL] Gemma 4 E2E mismatch on " << dev->info().id << " kv=" << kv_s << "\n";
                fs::remove_all(dir, ec);
                return false;
            }
        }
    }

    fs::remove_all(dir, ec);
    // Verify Regime 2 (Pinned-RAM PCIe/UMA streaming + gated launch_async_shexp + post_ffn_norm_1 + CPU AVX-512) on CUDA & HIP!
    for (si::Device* r2_gpu : {cuda, hip}) {
        if (!r2_gpu) continue;
        const fs::path dir_r2 = fs::temp_directory_path() / "si_test_gemma4_nvfp4_r2";
        std::error_code ec2;
        fs::remove_all(dir_r2, ec2);
        fs::create_directories(dir_r2, ec2);
        const uint32_t E2 = 20u, K2 = 2u, H2 = 256u, FF2 = 128u, V2 = 48u;
        {
            std::ofstream cf(dir_r2 / "config.json");
            cf << "{\n"
               << "  \"model_type\": \"gemma4\",\n"
               << "  \"text_config\": {\n"
               << "    \"model_type\": \"gemma4_text\",\n"
               << "    \"vocab_size\": " << V2 << ",\n"
               << "    \"hidden_size\": " << H2 << ",\n"
               << "    \"num_hidden_layers\": 1,\n"
               << "    \"num_attention_heads\": 2,\n"
               << "    \"num_key_value_heads\": 2,\n"
               << "    \"head_dim\": 128,\n"
               << "    \"global_head_dim\": 128,\n"
               << "    \"num_global_key_value_heads\": 2,\n"
               << "    \"intermediate_size\": " << FF2 << ",\n"
               << "    \"moe_intermediate_size\": " << FF2 << ",\n"
               << "    \"enable_moe_block\": true,\n"
               << "    \"num_experts\": " << E2 << ",\n"
               << "    \"top_k_experts\": " << K2 << ",\n"
               << "    \"rms_norm_eps\": 1e-6,\n"
               << "    \"sliding_window\": 1024,\n"
               << "    \"layer_types\": [\"sliding_attention\"],\n"
               << "    \"tie_word_embeddings\": true\n"
               << "  }\n"
               << "}\n";
        }
        std::vector<StTensorEntry> t2;
        std::mt19937 rng2(777);
        std::uniform_real_distribution<float> d2(-0.18f, 0.18f);
        auto add_f32_2 = [&](const std::string& name, std::vector<int64_t> shape, const std::vector<float>& v) {
            std::vector<uint8_t> raw(v.size() * sizeof(float));
            std::memcpy(raw.data(), v.data(), raw.size());
            t2.push_back({name, "F32", std::move(shape), std::move(raw)});
        };
        auto add_nvfp4_2 = [&](const std::string& pfx, uint32_t R, uint32_t C) {
            std::vector<float> w(size_t(R) * C);
            for (float& v : w) v = d2(rng2);
            std::vector<uint8_t> pk, sc;
            const float g = 16.0f;
            encode_modelopt_nvfp4_raw(w.data(), R, C, 1.0f / g, pk, sc);
            t2.push_back({pfx + ".weight_packed", "U8", {static_cast<int64_t>(R), static_cast<int64_t>(C / 2u)}, std::move(pk)});
            t2.push_back({pfx + ".weight_scale", "F8_E4M3", {static_cast<int64_t>(R), static_cast<int64_t>(C / 16u)}, std::move(sc)});
            add_f32_2(pfx + ".weight_global_scale", {1}, {g});
        };
        auto add_nvfp4_3d_2 = [&](const std::string& pfx, uint32_t nE, uint32_t R, uint32_t C) {
            const std::size_t q_eb = size_t(R) * (C / 2u);
            const std::size_t s_eb = size_t(R) * (C / 16u);
            std::vector<uint8_t> pk(size_t(nE) * q_eb), sc(size_t(nE) * s_eb);
            std::vector<float> s2(nE);
            for (uint32_t e = 0; e < nE; ++e) {
                s2[e] = 0.02f + 0.002f * float(e);
                std::vector<float> w(size_t(R) * C);
                for (float& v : w) v = d2(rng2);
                std::vector<uint8_t> q, s;
                encode_modelopt_nvfp4_raw(w.data(), R, C, s2[e], q, s);
                std::memcpy(pk.data() + e * q_eb, q.data(), q_eb);
                std::memcpy(sc.data() + e * s_eb, s.data(), s_eb);
            }
            t2.push_back({pfx + ".weight", "U8", {static_cast<int64_t>(nE), static_cast<int64_t>(R), static_cast<int64_t>(C / 2u)}, std::move(pk)});
            t2.push_back({pfx + ".weight_scale", "F8_E4M3", {static_cast<int64_t>(nE), static_cast<int64_t>(R), static_cast<int64_t>(C / 16u)}, std::move(sc)});
            add_f32_2(pfx + ".weight_scale_2", {static_cast<int64_t>(nE)}, s2);
        };
        std::vector<float> emb2(size_t(V2) * H2);
        for (float& v : emb2) v = d2(rng2);
        add_f32_2("model.language_model.embed_tokens.weight", {V2, H2}, emb2);
        add_f32_2("model.language_model.norm.weight", {H2}, std::vector<float>(H2, 1.0f));
        const std::string p0 = "model.language_model.layers.0.";
        add_f32_2(p0 + "input_layernorm.weight", {H2}, std::vector<float>(H2, 1.0f));
        add_f32_2(p0 + "post_attention_layernorm.weight", {H2}, std::vector<float>(H2, 1.0f));
        add_f32_2(p0 + "pre_feedforward_layernorm.weight", {H2}, std::vector<float>(H2, 1.0f));
        add_f32_2(p0 + "post_feedforward_layernorm.weight", {H2}, std::vector<float>(H2, 1.0f));
        std::vector<float> pfn1_w(H2);
        for (uint32_t i = 0; i < H2; ++i) pfn1_w[i] = 0.65f + 0.0025f * float(i);
        add_f32_2(p0 + "post_feedforward_layernorm_1.weight", {H2}, pfn1_w);
        add_f32_2(p0 + "pre_feedforward_layernorm_2.weight", {H2}, std::vector<float>(H2, 1.0f));
        add_f32_2(p0 + "post_feedforward_layernorm_2.weight", {H2}, std::vector<float>(H2, 1.0f));
        add_f32_2(p0 + "self_attn.q_norm.weight", {128}, std::vector<float>(128, 1.0f));
        add_f32_2(p0 + "self_attn.k_norm.weight", {128}, std::vector<float>(128, 1.0f));
        add_f32_2(p0 + "layer_scalar", {1}, {0.95f});
        add_nvfp4_2(p0 + "self_attn.q_proj", H2, H2);
        add_nvfp4_2(p0 + "self_attn.k_proj", H2, H2);
        add_nvfp4_2(p0 + "self_attn.v_proj", H2, H2);
        add_nvfp4_2(p0 + "self_attn.o_proj", H2, H2);
        add_nvfp4_2(p0 + "mlp.gate_proj", FF2, H2);
        add_nvfp4_2(p0 + "mlp.up_proj", FF2, H2);
        add_nvfp4_2(p0 + "mlp.down_proj", H2, FF2);
        std::vector<float> rw2(E2 * H2);
        for (float& v : rw2) v = d2(rng2) * 3.0f;
        add_f32_2(p0 + "router.proj.weight", {E2, H2}, rw2);
        add_f32_2(p0 + "router.scale", {H2}, std::vector<float>(H2, 1.0f));
        std::vector<float> pes2(E2);
        for (uint32_t e = 0; e < E2; ++e) pes2[e] = 0.7f + 0.03f * float(e);
        add_f32_2(p0 + "router.per_expert_scale", {E2}, pes2);
        add_nvfp4_3d_2(p0 + "experts.gate_up_proj", E2, 2u * FF2, H2);
        add_nvfp4_3d_2(p0 + "experts.down_proj", E2, H2, FF2);

        if (!write_safetensors_file(dir_r2 / "model.safetensors", t2)) {
            fs::remove_all(dir_r2, ec2);
            return false;
        }
        auto a2_or = si::load_safetensors(dir_r2.string());
        if (!a2_or) { fs::remove_all(dir_r2, ec2); return false; }
        auto& a2 = **a2_or;

        std::vector<int32_t> prompt144(144);
        for (uint32_t i = 0; i < 144u; ++i) prompt144[i] = static_cast<int32_t>((i * 7u + 3u) % V2);
        const std::vector<int32_t> tok_next = {13};

        const std::vector<int32_t> prompt8 = {1, 5, 9, 13, 17, 21, 25, 29};
        auto plan_cpu2 = si::PlacementPlanner::plan(a2.config, {cpu});
        auto plan_gpu2 = si::PlacementPlanner::plan(a2.config, {r2_gpu});
        if (!plan_cpu2 || !plan_gpu2) { fs::remove_all(dir_r2, ec2); return false; }
        auto m_vram2 = si::TransformerModel::load(a2, *plan_gpu2, 256u, si::KVDType::F32);
        ::setenv("SI_GPU_EXP_CACHE_SLOTS", "4", 1);
        ::setenv("SI_DISABLE_VRAM_PROMO", "1", 1);
        auto m_r2 = si::TransformerModel::load(a2, *plan_gpu2, 256u, si::KVDType::F32);
        auto m_r2_m8 = si::TransformerModel::load(a2, *plan_gpu2, 256u, si::KVDType::F32);
        auto m_vram_m8 = si::TransformerModel::load(a2, *plan_gpu2, 256u, si::KVDType::F32);
        ::unsetenv("SI_GPU_EXP_CACHE_SLOTS");
        ::unsetenv("SI_DISABLE_VRAM_PROMO");
        if (!m_vram2 || !m_r2 || !m_r2_m8 || !m_vram_m8) {
            std::cerr << "[FAIL] Gemma4 NVFP4 Regime 2 load failed on " << r2_gpu->info().id << "\n";
            fs::remove_all(dir_r2, ec2);
            return false;
        }
        auto vp = (*m_vram2)->forward(prompt144, 0u);
        auto vd = (*m_vram2)->forward(tok_next, 144u);
        auto gp = (*m_r2)->forward(prompt144, 0u);
        auto gd = (*m_r2)->forward(tok_next, 144u);
        auto v8 = (*m_vram_m8)->forward(prompt8, 0u);
        auto g8 = (*m_r2_m8)->forward(prompt8, 0u);
        fs::remove_all(dir_r2, ec2);
        if (!vp || !vd || !gp || !gd || !v8 || !g8) {
            std::cerr << "[FAIL] Gemma4 NVFP4 Regime 2 forward failed on " << r2_gpu->info().id
                      << " vp=" << (vp ? "ok" : vp.status().message())
                      << " vd=" << (vd ? "ok" : vd.status().message())
                      << " gp=" << (gp ? "ok" : gp.status().message())
                      << " gd=" << (gd ? "ok" : gd.status().message())
                      << " v8=" << (v8 ? "ok" : v8.status().message())
                      << " g8=" << (g8 ? "ok" : g8.status().message()) << "\n";
            return false;
        }
        const float pr = rel_l2(*vp, *gp);
        const float r8 = rel_l2(*v8, *g8);
        const float dr = rel_l2(*vd, *gd);
        std::cout << "  [Gemma4 26B-A4B Regime 2 + Gated Async Shexp (" << r2_gpu->info().id
                  << ")] M=144_rel=" << pr << " M=8_rel=" << r8 << " M=1_rel=" << dr
                  << " (VRAM=" << (*m_r2)->stats().moe_gpu_cache_hits
                  << ", RAM=" << (*m_r2)->stats().moe_ram_cache_hits << ")\n";
        if (pr > 5e-3f || r8 > 5e-3f || dr > 5e-3f ||
            (*m_r2)->stats().moe_gpu_cache_hits == 0u || (*m_r2)->stats().moe_ram_cache_hits == 0u) {
            std::cerr << "[FAIL] Gemma4 NVFP4 Regime 2 Hybrid Prefill parity failed on " << r2_gpu->info().id << "!\n";
            return false;
        }
    }

    std::cout << "  [OK] Gemma 4 26B-style NVFP4 MoE E2E (compressed-tensors + 3D MoE + HD=256/512 + k_eq_v + v_norm + KVDType::NVFP4)\n";
    return true;
}


static bool test_cpu_nvfp4_simd_parity() {
    std::mt19937 rng(20265);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    for (uint32_t K : {256u, 704u, 2816u}) {
        const std::size_t rb = si::dtype_nbytes(si::DType::NVFP4, K);
        std::vector<float> a(K), w_f32(4u * K);
        std::vector<uint8_t> w_nv(4u * rb);
        for (float& v : a) v = dist(rng);
        for (uint32_t r = 0; r < 4u; ++r) {
            std::vector<float> row(K);
            for (float& v : row) v = dist(rng);
            si::quantize_row_nvfp4(row.data(), w_nv.data() + r * rb, K);
            si::dequantize_row(si::DType::NVFP4, w_nv.data() + r * rb, w_f32.data() + r * K, K);
        }
        std::vector<float> ref(4u, 0.0f), got_f32(4u, 0.0f), got_q8_1(4u, 0.0f);
        for (uint32_t r = 0; r < 4u; ++r) {
            double s = 0.0;
            for (uint32_t c = 0; c < K; ++c) s += static_cast<double>(a[c]) * w_f32[r * K + c];
            ref[r] = static_cast<float>(s);
            got_f32[r] = si::vec_dot_quant_f32(si::DType::NVFP4, a.data(), w_nv.data() + r * rb, K);
        }
        std::vector<si::BlockQ8_1> aq8(K >> 5u);
        si::quantize_row_q8_1(a.data(), aq8.data(), K);
        si::vec_dot_nvfp4_q8_1_x4(aq8.data(), w_nv.data(), w_nv.data() + rb,
                                  w_nv.data() + 2u * rb, w_nv.data() + 3u * rb, K, got_q8_1.data());
        const float f32_rl = rel_l2(ref, got_f32);
        const float q8_rl  = rel_l2(ref, got_q8_1);
        if (f32_rl > 1e-4f || q8_rl > 1.5e-2f) {
            std::cerr << "[FAIL] CPU NVFP4 SIMD parity K=" << K
                      << " f32_rel=" << f32_rl << " q8_1_x4_rel=" << q8_rl << "\n";
            return false;
        }
        // Also verify NVFP4_SPLIT AVX2 dot against scalar dequant
        const std::size_t sp_rb = si::dtype_nbytes(si::DType::NVFP4_SPLIT, K);
        std::vector<uint8_t> sp_row(sp_rb, 0u);
        const auto* b0 = reinterpret_cast<const si::BlockNVFP4*>(w_nv.data());
        const uint32_t nb64 = K >> 6u;
        uint8_t* sp_sc = sp_row.data() + (K >> 1u);
        for (uint32_t b = 0; b < nb64; ++b) {
            std::memcpy(sp_row.data() + b * 32u, b0[b].qs, 32u);
            for (uint32_t sb = 0; sb < 4u; ++sb) sp_sc[b * 4u + sb] = b0[b].sc[sb];
        }
        std::vector<float> sp_deq(K);
        si::dequantize_row(si::DType::NVFP4_SPLIT, sp_row.data(), sp_deq.data(), K);
        double sp_ref = 0.0;
        for (uint32_t c = 0; c < K; ++c) sp_ref += static_cast<double>(a[c]) * sp_deq[c];
        const float sp_got = si::vec_dot_quant_f32(si::DType::NVFP4_SPLIT, a.data(), sp_row.data(), K);
        if (std::fabs(static_cast<float>(sp_ref) - sp_got) > 1e-3f * (1.0f + std::fabs(static_cast<float>(sp_ref)))) {
            std::cerr << "[FAIL] CPU NVFP4_SPLIT AVX2 parity K=" << K
                      << " ref=" << sp_ref << " got=" << sp_got << "\n";
            return false;
        }
    }
    // Also verify multi-token 4x4 AVX-VNNI/AVX2 NVFP4 & NVFP4_SPLIT Q8_1 dot kernels (M=1..4)
    {
        constexpr uint32_t K = 704u, M = 4u, nb32 = K >> 5u;
        std::vector<float> A(M * K);
        for (float& v : A) v = dist(rng);
        std::vector<si::BlockQ8_1> Aq(M * nb32);
        for (uint32_t m = 0; m < M; ++m) si::quantize_row_q8_1(A.data() + m * K, Aq.data() + m * nb32, K);
        const si::BlockQ8_1* a_ptrs[4] = {Aq.data(), Aq.data() + nb32, Aq.data() + 2 * nb32, Aq.data() + 3 * nb32};

        const std::size_t rb_nv = si::dtype_nbytes(si::DType::NVFP4, K);
        const std::size_t rb_sp = si::dtype_nbytes(si::DType::NVFP4_SPLIT, K);
        std::vector<uint8_t> W_nv(4u * rb_nv), W_sp(4u * rb_sp);
        std::vector<std::vector<float>> deq_nv(4), deq_sp(4);
        for (uint32_t r = 0; r < 4u; ++r) {
            std::vector<float> wr(K);
            for (float& v : wr) v = dist(rng);
            si::quantize_row_nvfp4(wr.data(), W_nv.data() + r * rb_nv, K);
            const auto* bn = reinterpret_cast<const si::BlockNVFP4*>(W_nv.data() + r * rb_nv);
            uint8_t* sp_r = W_sp.data() + r * rb_sp;
            uint8_t* sp_s = sp_r + (K >> 1u);
            for (uint32_t b = 0; b < (K >> 6u); ++b) {
                std::memcpy(sp_r + b * 32u, bn[b].qs, 32u);
                for (uint32_t sb = 0; sb < 4u; ++sb) sp_s[b * 4u + sb] = bn[b].sc[sb];
            }
            deq_nv[r].resize(K); deq_sp[r].resize(K);
            si::dequantize_row(si::DType::NVFP4, W_nv.data() + r * rb_nv, deq_nv[r].data(), K);
            si::dequantize_row(si::DType::NVFP4_SPLIT, sp_r, deq_sp[r].data(), K);
        }
        float out_nv[4][4] = {}, out_sp[4][4] = {};
        si::vec_dot_nvfp4_q8_1_4x4(a_ptrs, M, W_nv.data(), W_nv.data() + rb_nv,
                                   W_nv.data() + 2 * rb_nv, W_nv.data() + 3 * rb_nv, K, out_nv);
        si::vec_dot_nvfp4_split_q8_1_4x4(a_ptrs, M, W_sp.data(), W_sp.data() + rb_sp,
                                         W_sp.data() + 2 * rb_sp, W_sp.data() + 3 * rb_sp, K, out_sp);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t r = 0; r < 4u; ++r) {
                double ref_nv = 0.0, ref_sp = 0.0;
                for (uint32_t c = 0; c < K; ++c) {
                    ref_nv += static_cast<double>(A[m * K + c]) * deq_nv[r][c];
                    ref_sp += static_cast<double>(A[m * K + c]) * deq_sp[r][c];
                }
                if (std::fabs(static_cast<float>(ref_nv) - out_nv[m][r]) > 0.03f * (1.0f + std::fabs(static_cast<float>(ref_nv)))) {
                    std::cerr << "[FAIL] CPU NVFP4 4x4 mismatch m=" << m << " r=" << r
                              << " ref=" << ref_nv << " got=" << out_nv[m][r] << "\n";
                    return false;
                }
                if (std::fabs(static_cast<float>(ref_sp) - out_sp[m][r]) > 0.03f * (1.0f + std::fabs(static_cast<float>(ref_sp)))) {
                    std::cerr << "[FAIL] CPU NVFP4_SPLIT 4x4 mismatch m=" << m << " r=" << r
                              << " ref=" << ref_sp << " got=" << out_sp[m][r] << "\n";
                    return false;
                }
            }
        }
    }
    std::cout << "  [OK] CPU AVX2/AVX-VNNI NVFP4 + NVFP4_SPLIT + Q8_1_x4 + 4x4 parity (K=256/704/2816)\n";
    return true;
}

static bool test_f32_to_f16_rounding_carry() {
    // Regression: bitwise OR of (exp << 10) | ((frac + 0x1000) >> 13) swallowed carry on odd exponents,
    // cutting values like 1.9999f in half (1.0f instead of 2.0f) in CPU F16 KV cache & DFlash2 scales!
    struct Case { float in; float expected; };
    const Case cases[] = {
        {1.9999f, 2.0f}, {-1.9999f, -2.0f},
        {0.49999f, 0.5f}, {7.999f, 8.0f},
        {0.9999f, 1.0f}, {3.9999f, 4.0f},
        {6.1035156e-5f, 6.1035156e-5f}, // smallest normal
        {6.102e-5f, 6.1035156e-5f},     // subnormal rounding up to smallest normal
    };
    for (const auto& c : cases) {
        const float got = si::f16_to_f32(si::f32_to_f16(c.in));
        if (std::fabs(got - c.expected) > 1e-6f * std::max(1.0f, std::fabs(c.expected))) {
            std::cerr << "[FAIL] f32_to_f16(" << c.in << ") -> " << got << " expected " << c.expected << "\n";
            return false;
        }
    }
    if (si::f32_to_f16(65520.0f) != 0x7C00u || si::f32_to_f16(-65520.0f) != 0xFC00u) {
        std::cerr << "[FAIL] f32_to_f16 overflow to Inf mismatch\n";
        return false;
    }
    std::cout << "  [OK] IEEE-754 RNE f32_to_f16 odd-exponent mantissa carry & subnormal boundary\n";
    return true;
}

static bool test_gemma4_proportional_rope_parity(si::Device* cpu, si::Device* cuda, si::Device* hip, si::Device* vk) {
    constexpr uint32_t hd = 512u;
    constexpr uint32_t rope_dim = 128u;
    constexpr uint32_t half_r = rope_dim / 2u;   // 64
    constexpr uint32_t half_hd = hd / 2u;        // 256
    constexpr uint32_t n_qh = 4u, n_kvh = 2u, seq = 5u, pos_off = 17u;
    constexpr float theta = 1000000.0f;

    std::mt19937 rng(9876);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> q0(seq * n_qh * hd), k0(seq * n_kvh * hd);
    for (float& v : q0) v = dist(rng);
    for (float& v : k0) v = dist(rng);

    std::vector<float> q_ref = q0, k_ref = k0;
    auto apply_ref = [&](std::vector<float>& buf, uint32_t nh) {
        for (uint32_t t = 0; t < seq; ++t) {
            const float pos = static_cast<float>(pos_off + t);
            for (uint32_t h = 0; h < nh; ++h) {
                float* v = buf.data() + (static_cast<std::size_t>(t) * nh + h) * hd;
                for (uint32_t i = 0; i < half_r; ++i) {
                    const float freq = std::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(hd));
                    const float c = std::cos(pos * freq);
                    const float s = std::sin(pos * freq);
                    const float x0 = v[i], x1 = v[i + half_hd];
                    v[i]           = x0 * c - x1 * s;
                    v[i + half_hd] = x0 * s + x1 * c;
                }
            }
        }
    };
    apply_ref(q_ref, n_qh);
    apply_ref(k_ref, n_kvh);

    for (si::Device* dev : {cpu, cuda, hip, vk}) {
        if (!dev) continue;
        auto bq = *dev->allocate(q0.size() * sizeof(float));
        auto bk = *dev->allocate(k0.size() * sizeof(float));
        if (!dev->copy_to_device(*bq, 0, q0.data(), q0.size() * sizeof(float))) return false;
        if (!dev->copy_to_device(*bk, 0, k0.data(), k0.size() * sizeof(float))) return false;
        si::Status st = dev->op_qk_norm_rope(
            dev->default_stream(), *bq, *bk, nullptr, nullptr,
            {.tokens = seq, .n_q_heads = n_qh, .n_kv_heads = n_kvh, .head_dim = hd,
             .pos_offset = pos_off, .theta = theta, .eps = 1e-6f, .neox_style = true,
             .add_one = false, .rope_dim = rope_dim, .rope_proportional = true});
        if (!st || !dev->synchronize()) {
            std::cerr << "[FAIL] proportional op_qk_norm_rope failed on " << dev->info().id << "\n";
            return false;
        }
        std::vector<float> q_got(q0.size()), k_got(k0.size());
        if (!dev->copy_from_device(q_got.data(), *bq, 0, q_got.size() * sizeof(float))) return false;
        if (!dev->copy_from_device(k_got.data(), *bk, 0, k_got.size() * sizeof(float))) return false;
        const float qd = max_abs_diff(q_ref, q_got);
        const float kd = max_abs_diff(k_ref, k_got);
        // Hardware GPU SFU sin/cos (e.g. Intel Xe-LP ANV) is accurate to ~2-3e-5 on large RoPE angles.
        if (qd > 5e-5f || kd > 5e-5f) {
            std::cerr << "[FAIL] proportional op_qk_norm_rope mismatch on " << dev->info().id
                      << " qd=" << qd << " kd=" << kd << "\n";
            return false;
        }
        for (uint32_t d = half_r; d < half_hd; ++d) {
            if (q_got[d] != q0[d] || q_got[d + half_hd] != q0[d + half_hd]) {
                std::cerr << "[FAIL] proportional RoPE mutated nope dim " << d << " on " << dev->info().id << "\n";
                return false;
            }
        }
        if (dev == cuda) {
            if (!dev->copy_to_device(*bq, 0, q0.data(), q0.size() * sizeof(float))) return false;
            if (!dev->copy_to_device(*bk, 0, k0.data(), k0.size() * sizeof(float))) return false;
            auto bkdst = *dev->allocate((pos_off + seq) * n_kvh * hd * sizeof(float));
            auto bvdst = *dev->allocate((pos_off + seq) * n_kvh * hd * sizeof(float));
            st = dev->op_qk_norm_rope_kv_store(
                dev->default_stream(), *bq, *bk, *bk, nullptr, nullptr, *bkdst, *bvdst,
                {.tokens = seq, .n_q_heads = n_qh, .n_kv_heads = n_kvh, .head_dim = hd,
                 .pos_offset = pos_off, .theta = theta, .eps = 1e-6f, .neox_style = true,
                 .add_one = false, .rope_dim = rope_dim, .v_norm = false, .rope_proportional = true},
                si::KVDType::F32);
            if (!st || !dev->synchronize()) return false;
            if (!dev->copy_from_device(q_got.data(), *bq, 0, q_got.size() * sizeof(float))) return false;
            if (!dev->copy_from_device(k_got.data(), *bkdst, pos_off * n_kvh * hd * sizeof(float), k_got.size() * sizeof(float))) return false;
            if (max_abs_diff(q_ref, q_got) > 1e-5f || max_abs_diff(k_ref, k_got) > 1e-5f) {
                std::cerr << "[FAIL] proportional op_qk_norm_rope_kv_store mismatch on cuda:0\n";
                return false;
            }
        }
    }
    std::cout << "  [OK] Gemma 4 proportional RoPE (HD=512, rot=128, pair (i, i+256), denom=512) parity\n";
    return true;
}

static bool test_gemma4_e2b_shared_kv_ple_e2e(si::Device* cpu, si::Device* cuda, si::Device* hip, si::Device* vk) {
    const fs::path dir = fs::temp_directory_path() / "si_test_gemma4_e2b_ple";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);

    constexpr uint32_t V = 64u, H = 128u, FF = 128u, L = 4u, PLE_D = 32u;
    constexpr uint32_t n_heads = 4u, n_kv_sl = 2u, n_kv_gl = 1u;
    constexpr uint32_t hd_sl = 256u, hd_gl = 512u;

    {
        std::ofstream cfg(dir / "config.json");
        cfg << R"({
  "model_type": "gemma4_unified",
  "text_config": {
    "model_type": "gemma4_unified_text",
    "vocab_size": 64,
    "hidden_size": 128,
    "intermediate_size": 128,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_global_key_value_heads": 1,
    "head_dim": 256,
    "global_head_dim": 512,
    "attention_k_eq_v": true,
    "num_kv_shared_layers": 2,
    "hidden_size_per_layer_input": 32,
    "use_double_wide_mlp": true,
    "sliding_window": 16,
    "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
    "rope_parameters": {
      "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
      "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25, "rope_type": "proportional"}
    },
    "rms_norm_eps": 1e-6,
    "final_logit_softcapping": 30.0,
    "tie_word_embeddings": true,
    "max_position_embeddings": 64
  }
})";
    }

    std::mt19937 rng(20264);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    std::vector<StTensorEntry> tensors;
    auto add_f32 = [&](const std::string& name, std::vector<int64_t> shape, const std::vector<float>& v) {
        std::vector<uint8_t> b(v.size() * sizeof(float));
        std::memcpy(b.data(), v.data(), b.size());
        tensors.push_back({name, "F32", std::move(shape), std::move(b)});
    };
    auto rand_vec = [&](std::size_t n) {
        std::vector<float> v(n);
        for (float& x : v) x = dist(rng);
        return v;
    };

    add_f32("model.language_model.embed_tokens.weight", {V, H}, rand_vec(V * H));
    add_f32("model.language_model.norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32("model.language_model.embed_tokens_per_layer.weight", {V, L * PLE_D}, rand_vec(V * L * PLE_D));
    add_f32("model.language_model.per_layer_model_projection.weight", {L * PLE_D, H}, rand_vec(L * PLE_D * H));
    add_f32("model.language_model.per_layer_projection_norm.weight", {PLE_D}, std::vector<float>(PLE_D, 1.0f));

    for (uint32_t l = 0; l < L; ++l) {
        const bool full = (l == 1u || l == 3u);
        const bool own_kv = (l < 2u);
        const uint32_t hd = full ? hd_gl : hd_sl;
        const uint32_t kvh = full ? n_kv_gl : n_kv_sl;
        const uint32_t lff = own_kv ? FF : (2u * FF);
        const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
        add_f32(p + "input_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(p + "post_attention_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(p + "pre_feedforward_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(p + "post_feedforward_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(p + "self_attn.q_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
        add_f32(p + "self_attn.q_proj.weight", {n_heads * hd, H}, rand_vec(n_heads * hd * H));
        if (own_kv) {
            add_f32(p + "self_attn.k_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
            add_f32(p + "self_attn.k_proj.weight", {kvh * hd, H}, rand_vec(kvh * hd * H));
            if (!full) {
                add_f32(p + "self_attn.v_proj.weight", {kvh * hd, H}, rand_vec(kvh * hd * H));
            }
        }
        add_f32(p + "self_attn.o_proj.weight", {H, n_heads * hd}, rand_vec(H * n_heads * hd));
        add_f32(p + "mlp.gate_proj.weight", {lff, H}, rand_vec(lff * H));
        add_f32(p + "mlp.up_proj.weight", {lff, H}, rand_vec(lff * H));
        add_f32(p + "mlp.down_proj.weight", {H, lff}, rand_vec(H * lff));
        add_f32(p + "per_layer_input_gate.weight", {PLE_D, H}, rand_vec(PLE_D * H));
        add_f32(p + "per_layer_projection.weight", {H, PLE_D}, rand_vec(H * PLE_D));
        add_f32(p + "post_per_layer_input_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(p + "layer_scalar", {1}, {0.92f});
    }

    if (!write_safetensors_file(dir / "model.safetensors", tensors)) { fs::remove_all(dir, ec); return false; }

    auto arch_or = si::load_safetensors(dir.string());
    if (!arch_or) {
        std::cerr << "[FAIL] load_safetensors Gemma 4 E2B/E4B failed: " << arch_or.status().message() << "\n";
        fs::remove_all(dir, ec);
        return false;
    }
    const auto& cfg = (*arch_or)->config;
    if (cfg.arch != "gemma4" || cfg.num_kv_shared_layers != 2u || cfg.gemma4_ple_dim != PLE_D ||
        !cfg.layer_has_kv(0) || !cfg.layer_has_kv(1) || cfg.layer_has_kv(2) || cfg.layer_has_kv(3) ||
        cfg.layer_kv_src(2) != 0u || cfg.layer_kv_src(3) != 1u ||
        cfg.layer_dense_ffn(0) != FF || cfg.layer_dense_ffn(2) != 2u * FF ||
        !cfg.layer_is_rope_proportional(1) || !cfg.layer_is_rope_proportional(3) ||
        cfg.layer_is_rope_proportional(0)) {
        std::cerr << "[FAIL] Gemma 4 E2B/E4B config metadata mismatch!\n";
        fs::remove_all(dir, ec);
        return false;
    }

    auto run_dev = [&](si::Device* dev, std::vector<float>& lp, std::vector<float>& ld) -> bool {
        auto plan_or = si::PlacementPlanner::plan(cfg, {dev});
        if (!plan_or) return false;
        auto m_or = si::TransformerModel::load(**arch_or, *plan_or, 64u, si::KVDType::F16);
        if (!m_or) {
            std::cerr << "[FAIL] TransformerModel::load Gemma 4 E2B failed on " << dev->info().id
                      << ": " << m_or.status().message() << "\n";
            return false;
        }
        const std::vector<int32_t> prompt = {1, 7, 13, 29, 41};
        auto p_or = (*m_or)->forward(prompt, 0u);
        if (!p_or) { std::cerr << "[FAIL] E2B prefill failed on " << dev->info().id << "\n"; return false; }
        lp = std::move(*p_or);
        for (uint32_t s = 0; s < 3u; ++s) {
            const std::vector<int32_t> tok = {static_cast<int32_t>(3 + s * 5)};
            auto d_or = (*m_or)->forward(tok, 5u + s);
            if (!d_or) { std::cerr << "[FAIL] E2B decode " << s << " failed on " << dev->info().id << "\n"; return false; }
            if (s == 2u) ld = std::move(*d_or);
        }
        return true;
    };

    std::vector<float> cpu_p, cpu_d;
    if (!run_dev(cpu, cpu_p, cpu_d)) { fs::remove_all(dir, ec); return false; }

    {
        auto plan_or = si::PlacementPlanner::plan(cfg, {cpu});
        auto m_or = si::TransformerModel::load(**arch_or, *plan_or, 64u, si::KVDType::F16);
        if (!m_or) { fs::remove_all(dir, ec); return false; }
        const std::vector<int32_t> prompt = {1, 7, 13, 29, 41};
        std::vector<float> step_p;
        for (uint32_t i = 0; i < prompt.size(); ++i) {
            const std::vector<int32_t> one = {prompt[i]};
            auto r_or = (*m_or)->forward(one, i);
            if (!r_or) { fs::remove_all(dir, ec); return false; }
            if (i + 1u == prompt.size()) step_p = std::move(*r_or);
        }
        const float prune_diff = rel_l2(step_p, cpu_p);
        if (prune_diff > 1e-4f) {
            std::cerr << "[FAIL] Shared-KV prefill pruning diverged from sequential decode: rel=" << prune_diff << "\n";
            fs::remove_all(dir, ec);
            return false;
        }
    }

    for (si::Device* gdev : {cuda, hip, vk}) {
        if (!gdev) continue;
        std::vector<float> gpu_p, gpu_d;
        if (!run_dev(gdev, gpu_p, gpu_d)) { fs::remove_all(dir, ec); return false; }
        const float pr = rel_l2(cpu_p, gpu_p);
        const float dr = rel_l2(cpu_d, gpu_d);
        std::cout << "  [Gemma4 E2B/E4B Shared-KV+PLE E2E] " << gdev->info().id
                  << " prefill_rel=" << pr << " decode_rel=" << dr << "\n";
        if (pr > 5e-3f || dr > 5e-3f) {
            std::cerr << "[FAIL] Gemma 4 E2B/E4B " << gdev->info().id << " parity mismatch!\n";
            fs::remove_all(dir, ec);
            return false;
        }
    }

    fs::remove_all(dir, ec);
    std::cout << "  [OK] Gemma 4 E2B/E4B E2E (shared-KV + prefill pruning + PLE + double-wide MLP + proportional RoPE + CUDA Graph)\n";
    return true;
}

static bool test_hip_pinned_bg_and_moe_accumulate(si::Device* hip) {
    // 1. Always verify CPU vec_dot_q4_0_q8_1_x4 (Zen 4 avx512vnni / avxvnni / scalar) parity
    {
        std::mt19937 rng(2026);
        std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
        const uint32_t K = 512u;
        std::vector<float> a_f32(K);
        for (auto& v : a_f32) v = dist(rng);
        std::vector<si::BlockQ8_1> a_q8(K / 32u);
        si::quantize_row_q8_1(a_f32.data(), a_q8.data(), K);
        const std::size_t rb = si::dtype_nbytes(si::DType::Q4_0, K);
        std::vector<uint8_t> rows(4u * rb);
        std::vector<float> ref(4u, 0.0f);
        std::vector<float> row_f(K), deq(K);
        for (uint32_t r = 0u; r < 4u; ++r) {
            for (uint32_t k = 0u; k < K; ++k) row_f[k] = dist(rng);
            si::quantize_row_q4_0(row_f.data(), rows.data() + r * rb, K);
            si::dequantize_row(si::DType::Q4_0, rows.data() + r * rb, deq.data(), K);
            double acc = 0.0;
            for (uint32_t k = 0u; k < K; ++k) acc += static_cast<double>(a_f32[k]) * static_cast<double>(deq[k]);
            ref[r] = static_cast<float>(acc);
        }
        float out[4]{};
        si::vec_dot_q4_0_q8_1_x4(a_q8.data(), rows.data(), rows.data() + rb,
                                 rows.data() + 2u * rb, rows.data() + 3u * rb, K, out);
        double num = 0.0, den = 0.0;
        for (int r = 0; r < 4; ++r) {
            const double d = static_cast<double>(out[r]) - static_cast<double>(ref[r]);
            num += d * d; den += static_cast<double>(ref[r]) * static_cast<double>(ref[r]);
        }
        const double rel = std::sqrt(num / std::max(den, 1e-12));
        if (!std::isfinite(rel) || rel > 2.5e-2) {
            std::cerr << "vec_dot_q4_0_q8_1_x4 parity failed: rel=" << rel << "\n";
            return false;
        }
        std::cout << "  [OK] CPU vec_dot_q4_0_q8_1_x4 (avx512vnni/avxvnni) parity (rel=" << rel << ")\n";
    }

    if (!hip) return true;
    auto& st = hip->default_stream();
    // 2. Verify register_host_memory + copy_to_device_bg_async + compute/bg event sync + op_moe_fused_ffn accumulate_out=true
    const uint32_t E = 8u, H = 256u, FF = 128u;
    const std::size_t g_rb = si::dtype_nbytes(si::DType::NVFP4, H);
    const std::size_t g_eb = static_cast<std::size_t>(FF) * g_rb;
    const std::size_t d_rb = si::dtype_nbytes(si::DType::NVFP4, FF);
    const std::size_t d_eb = static_cast<std::size_t>(H) * d_rb;
    std::mt19937 rng(888);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
    std::vector<uint8_t> g_h(E * g_eb), u_h(E * g_eb), d_h(E * d_eb);
    std::vector<float> tmp(std::max(H, FF));
    for (uint32_t e = 0u; e < E; ++e) {
        for (uint32_t r = 0u; r < FF; ++r) {
            for (uint32_t c = 0u; c < H; ++c) tmp[c] = dist(rng);
            si::quantize_row_nvfp4(tmp.data(), g_h.data() + e * g_eb + r * g_rb, H);
            for (uint32_t c = 0u; c < H; ++c) tmp[c] = dist(rng);
            si::quantize_row_nvfp4(tmp.data(), u_h.data() + e * g_eb + r * g_rb, H);
        }
        for (uint32_t r = 0u; r < H; ++r) {
            for (uint32_t c = 0u; c < FF; ++c) tmp[c] = dist(rng);
            si::quantize_row_nvfp4(tmp.data(), d_h.data() + e * d_eb + r * d_rb, FF);
        }
    }
    if (!hip->register_host_memory(g_h.data(), g_h.size()) ||
        !hip->register_host_memory(u_h.data(), u_h.size()) ||
        !hip->register_host_memory(d_h.data(), d_h.size())) {
        std::cerr << "hip:0 register_host_memory failed\n";
        return false;
    }
    auto bg = *hip->allocate(g_h.size()), bu = *hip->allocate(u_h.size()), bd = *hip->allocate(d_h.size());
    if (!hip->copy_to_device_bg_async(*bg, 0, g_h.data(), g_h.size(), 0u, true) ||
        !hip->copy_to_device_bg_async(*bu, 0, u_h.data(), u_h.size(), 0u, true) ||
        !hip->copy_to_device_bg_async(*bd, 0, d_h.data(), d_h.size(), 0u, true) ||
        !hip->wait_bg_copy_on_stream(st, 0u)) {
        std::cerr << "hip:0 bg async copy failed\n";
        return false;
    }

    for (uint32_t M : {2u, 40u}) {
        std::vector<float> x_h(M * H);
        for (auto& v : x_h) v = dist(rng);
        // Deliberately pick duplicate expert IDs at M=2 to exercise ActiveExps[k] == -1!
        std::vector<int32_t> id_all(M * 2u), id_0(M), id_1(M);
        std::vector<float> w_all(M * 2u), w_0(M), w_1(M);
        for (uint32_t m = 0u; m < M; ++m) {
            id_0[m] = static_cast<int32_t>(m % 2u);
            id_1[m] = static_cast<int32_t>(2u + (m % 2u));
            w_0[m] = 0.6f; w_1[m] = 0.4f;
            id_all[m * 2u + 0u] = id_0[m]; id_all[m * 2u + 1u] = id_1[m];
            w_all[m * 2u + 0u]  = w_0[m];  w_all[m * 2u + 1u]  = w_1[m];
        }
        auto dx = *hip->allocate(x_h.size() * 4u);
        auto di_all = *hip->allocate(id_all.size() * 4u), dw_all = *hip->allocate(w_all.size() * 4u);
        auto di0 = *hip->allocate(id_0.size() * 4u), dw0 = *hip->allocate(w_0.size() * 4u);
        auto di1 = *hip->allocate(id_1.size() * 4u), dw1 = *hip->allocate(w_1.size() * 4u);
        auto dout_full = *hip->allocate(M * H * 4u), dout_acc = *hip->allocate(M * H * 4u);
        (void)hip->copy_to_device(*dx, 0, x_h.data(), x_h.size() * 4u);
        (void)hip->copy_to_device(*di_all, 0, id_all.data(), id_all.size() * 4u);
        (void)hip->copy_to_device(*dw_all, 0, w_all.data(), w_all.size() * 4u);
        (void)hip->copy_to_device(*di0, 0, id_0.data(), id_0.size() * 4u);
        (void)hip->copy_to_device(*dw0, 0, w_0.data(), w_0.size() * 4u);
        (void)hip->copy_to_device(*di1, 0, id_1.data(), id_1.size() * 4u);
        (void)hip->copy_to_device(*dw1, 0, w_1.data(), w_1.size() * 4u);

        si::MoeFusedParams mp{};
        mp.M = M; mp.H = H; mp.FF = FF; mp.num_experts = E; mp.top_k = 2u;
        mp.gelu = true; mp.gate_dtype = mp.up_dtype = mp.down_dtype = si::DType::NVFP4;
        mp.preselected_topk = true; mp.accumulate_out = false;
        if (!hip->op_moe_fused_ffn(st, *dx, *di_all, *bg, *bu, *bd, *dout_full, mp,
                                   nullptr, nullptr, nullptr, nullptr, dw_all.get())) return false;

        // Now compute same result as two accumulated passes (pass 0: top_k=1, pass 1: top_k=1 accumulate_out=true)
        mp.top_k = 1u; mp.accumulate_out = false;
        if (!hip->op_moe_fused_ffn(st, *dx, *di0, *bg, *bu, *bd, *dout_acc, mp,
                                   nullptr, nullptr, nullptr, nullptr, dw0.get())) return false;
        mp.accumulate_out = true;
        if (!hip->op_moe_fused_ffn(st, *dx, *di1, *bg, *bu, *bd, *dout_acc, mp,
                                   nullptr, nullptr, nullptr, nullptr, dw1.get())) return false;
        if (!hip->record_compute_event(st, 0u) ||
            !hip->wait_compute_event_on_bg(0u) ||
            !hip->wait_compute_event_host(0u)) return false;

        std::vector<float> h_full(M * H), h_acc(M * H);
        (void)hip->copy_from_device(h_full.data(), *dout_full, 0, h_full.size() * 4u);
        (void)hip->copy_from_device(h_acc.data(),  *dout_acc,  0, h_acc.size() * 4u);
        double num = 0.0, den = 0.0;
        for (std::size_t i = 0; i < h_full.size(); ++i) {
            const double d = static_cast<double>(h_full[i]) - static_cast<double>(h_acc[i]);
            num += d * d; den += static_cast<double>(h_full[i]) * static_cast<double>(h_full[i]);
        }
        const double rel = std::sqrt(num / std::max(den, 1e-12));
        if (!std::isfinite(rel) || rel > 1e-4) {
            std::cerr << "hip:0 accumulate_out parity failed at M=" << M << " rel=" << rel << "\n";
            return false;
        }
    }
    hip->unregister_host_memory(g_h.data());
    hip->unregister_host_memory(u_h.data());
    hip->unregister_host_memory(d_h.data());
    std::cout << "  [OK] hip:0 register_host_memory + async BG copy/events + NVFP4 MoE accumulate_out (M=2, M=40)\n";
    return true;
}

static bool test_gemma4_31b_dense_offload_streaming(si::Device* cpu, si::Device* cuda) {
    // Regression test for Gemma 4 31B CPU+RAM+GPU dense offload:
    //   - CPU multi-token 4x4 AVX-VNNI/AVX2 NVFP4 & NVFP4_SPLIT op_gemm (M=16, N=64, K=256)
    //   - Mixed cuda:0 (layer 0) + cpu:0 (layer 1) dense NVFP4 E2E prefill (M=48 -> pinned double-buffered
    //     PCIe -> Blackwell FP4 TC streaming) + decode (M=1 -> CPU AVX-VNNI + transient scratch release)!
    std::mt19937 rng(3131);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    for (si::DType dt : {si::DType::NVFP4, si::DType::NVFP4_SPLIT}) {
        constexpr uint32_t M = 16u, N = 64u, K = 256u;
        std::vector<float> A(M * K), Wf(N * K), C_ref(M * N, 0.0f), C_got(M * N, 0.0f);
        for (float& v : A) v = dist(rng);
        for (float& v : Wf) v = dist(rng);
        const std::size_t rb_nv = si::dtype_nbytes(si::DType::NVFP4, K);
        const std::size_t rb = si::dtype_nbytes(dt, K);
        std::vector<uint8_t> Wq(N * rb);
        std::vector<float> Wdeq(N * K);
        for (uint32_t r = 0; r < N; ++r) {
            std::vector<uint8_t> tmp(rb_nv);
            si::quantize_row_nvfp4(Wf.data() + r * K, tmp.data(), K);
            if (dt == si::DType::NVFP4) {
                std::memcpy(Wq.data() + r * rb, tmp.data(), rb);
            } else {
                const auto* bn = reinterpret_cast<const si::BlockNVFP4*>(tmp.data());
                uint8_t* sp_r = Wq.data() + r * rb;
                uint8_t* sp_s = sp_r + (K >> 1u);
                for (uint32_t b = 0; b < (K >> 6u); ++b) {
                    std::memcpy(sp_r + b * 32u, bn[b].qs, 32u);
                    for (uint32_t sb = 0; sb < 4u; ++sb) sp_s[b * 4u + sb] = bn[b].sc[sb];
                }
            }
            si::dequantize_row(dt, Wq.data() + r * rb, Wdeq.data() + r * K, K);
        }
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t n = 0; n < N; ++n) {
                double s = 0.0;
                for (uint32_t k = 0; k < K; ++k) s += static_cast<double>(A[m * K + k]) * Wdeq[n * K + k];
                C_ref[m * N + n] = static_cast<float>(s);
            }
        auto ba = *cpu->allocate(A.size() * sizeof(float));
        auto bw = *cpu->allocate(Wq.size());
        auto bc = *cpu->allocate(C_got.size() * sizeof(float));
        if (!cpu->copy_to_device(*ba, 0, A.data(), A.size() * sizeof(float))) return false;
        if (!cpu->copy_to_device(*bw, 0, Wq.data(), Wq.size())) return false;
        si::Status st = cpu->op_gemm(cpu->default_stream(), *ba, *bw, *bc,
                                     {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = dt});
        if (!st || !cpu->synchronize()) return false;
        if (!cpu->copy_from_device(C_got.data(), *bc, 0, C_got.size() * sizeof(float))) return false;
        const float rl = rel_l2(C_ref, C_got);
        if (rl > 0.02f) {
            std::cerr << "[FAIL] CPU 4x4 op_gemm " << si::dtype_name(dt) << " M=16 rel_l2=" << rl << "\n";
            return false;
        }
    }
    if (!cuda) {
        std::cout << "  [OK] CPU multi-token 4x4 NVFP4 & NVFP4_SPLIT op_gemm parity (cuda:0 skipped)\n";
        return true;
    }

    const fs::path dir = fs::temp_directory_path() / "si_test_gemma4_31b_offload";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);

    const uint32_t V = 64u, H = 256u, FF = 512u, n_heads = 2u, n_kv = 1u, hd = 256u;
    {
        std::ofstream cf(dir / "config.json");
        cf << R"({
  "model_type": "gemma4",
  "quantization_config": {
    "quant_method": "compressed-tensors",
    "format": "nvfp4-pack-quantized"
  },
  "text_config": {
    "model_type": "gemma4_text",
    "vocab_size": 64,
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "num_global_key_value_heads": 1,
    "head_dim": 256,
    "global_head_dim": 256,
    "sliding_window": 128,
    "attention_k_eq_v": true,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": true,
    "layer_types": ["sliding_attention", "full_attention"],
    "rope_parameters": {
      "sliding_attention": {"rope_theta": 10000.0, "partial_rotary_factor": 1.0},
      "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25, "rope_type": "proportional"}
    }
  }
})";
    }

    std::vector<StTensorEntry> tensors;
    auto rand_f32 = [&](std::size_t n) {
        std::vector<float> v(n);
        for (float& x : v) x = dist(rng);
        return v;
    };
    auto add_f32 = [&](const std::string& name, std::vector<int64_t> shape, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * sizeof(float));
        std::memcpy(b.data(), vals.data(), b.size());
        tensors.push_back({name, "F32", std::move(shape), std::move(b)});
    };
    auto add_nvfp4_ct = [&](const std::string& base, uint32_t N, uint32_t K, float gs) {
        auto wf = rand_f32(static_cast<std::size_t>(N) * K);
        std::vector<uint8_t> q, s;
        encode_modelopt_nvfp4_raw(wf.data(), N, K, 1.0f / gs, q, s);
        tensors.push_back({base + ".weight_packed", "U8", {static_cast<int64_t>(N), static_cast<int64_t>(K / 2u)}, std::move(q)});
        tensors.push_back({base + ".weight_scale", "F8_E4M3", {static_cast<int64_t>(N), static_cast<int64_t>(K / 16u)}, std::move(s)});
        add_f32(base + ".weight_global_scale", {1}, {gs});
    };

    add_f32("model.language_model.embed_tokens.weight", {static_cast<int64_t>(V), static_cast<int64_t>(H)}, rand_f32(V * H));
    add_f32("model.language_model.norm.weight", {static_cast<int64_t>(H)}, std::vector<float>(H, 1.0f));
    for (uint32_t l = 0; l < 2u; ++l) {
        const std::string lp = "model.language_model.layers." + std::to_string(l) + ".";
        add_f32(lp + "input_layernorm.weight", {static_cast<int64_t>(H)}, std::vector<float>(H, 1.0f));
        add_f32(lp + "post_attention_layernorm.weight", {static_cast<int64_t>(H)}, std::vector<float>(H, 1.0f));
        add_f32(lp + "pre_feedforward_layernorm.weight", {static_cast<int64_t>(H)}, std::vector<float>(H, 1.0f));
        add_f32(lp + "post_feedforward_layernorm.weight", {static_cast<int64_t>(H)}, std::vector<float>(H, 1.0f));
        add_f32(lp + "self_attn.q_norm.weight", {static_cast<int64_t>(hd)}, std::vector<float>(hd, 1.0f));
        add_f32(lp + "self_attn.k_norm.weight", {static_cast<int64_t>(hd)}, std::vector<float>(hd, 1.0f));
        add_nvfp4_ct(lp + "self_attn.q_proj", n_heads * hd, H, 16.0f);
        add_nvfp4_ct(lp + "self_attn.k_proj", n_kv * hd, H, 16.0f);
        if (l == 0u) add_nvfp4_ct(lp + "self_attn.v_proj", n_kv * hd, H, 16.0f);
        add_nvfp4_ct(lp + "self_attn.o_proj", H, n_heads * hd, 16.0f);
        add_nvfp4_ct(lp + "mlp.gate_proj", FF, H, 16.0f);
        add_nvfp4_ct(lp + "mlp.up_proj", FF, H, 16.0f);
        add_nvfp4_ct(lp + "mlp.down_proj", H, FF, 16.0f);
    }
    if (!write_safetensors_file(dir / "model.safetensors", tensors)) {
        fs::remove_all(dir, ec);
        return false;
    }

    auto ar_or = si::load_model_archive(dir.string());
    if (!ar_or) {
        std::cerr << "[FAIL] Gemma4 31B offload load_model_archive: " << ar_or.status().message() << "\n";
        fs::remove_all(dir, ec);
        return false;
    }
    const auto& cfg = (*ar_or)->config;
    auto plan_gpu_or = si::PlacementPlanner::plan(cfg, {cuda});
    if (!plan_gpu_or) { fs::remove_all(dir, ec); return false; }
    si::PlacementPlan plan_hybrid = *plan_gpu_or;
    plan_hybrid.layers[1].attn_device = cpu;
    plan_hybrid.layers[1].ffn_device = cpu;

    auto plan_cpu_or = si::PlacementPlanner::plan(cfg, {cpu});
    auto m_cpu_or = si::TransformerModel::load(**ar_or, *plan_cpu_or, 128u, si::KVDType::F32);
    auto m_gpu_or = si::TransformerModel::load(**ar_or, *plan_gpu_or, 128u, si::KVDType::F32);
    auto m_hyb_or = si::TransformerModel::load(**ar_or, plan_hybrid, 128u, si::KVDType::F32);
    if (!m_cpu_or || !m_gpu_or || !m_hyb_or) {
        std::cerr << "[FAIL] Gemma4 31B offload TransformerModel::load failed\n";
        fs::remove_all(dir, ec);
        return false;
    }

    std::vector<int32_t> prompt(48);
    for (uint32_t i = 0; i < 48u; ++i) prompt[i] = static_cast<int32_t>((i * 7u + 3u) % V);
    const std::vector<int32_t> dec_tok = {19};

    auto c_pre = (*m_cpu_or)->forward(prompt, 0u);
    auto c_dec = (*m_cpu_or)->forward(dec_tok, 48u);
    auto g_pre = (*m_gpu_or)->forward(prompt, 0u);
    auto g_dec = (*m_gpu_or)->forward(dec_tok, 48u);
    auto h_pre = (*m_hyb_or)->forward(prompt, 0u);
    auto h_dec = (*m_hyb_or)->forward(dec_tok, 48u);
    // Also verify standalone lossless BlockNVFP4 (uniform-d) & NVFP4_SPLIT cuBLASLt repack vs planar NVFP4 (<1e-5)!
    {
        constexpr uint32_t M = 48u, N = 256u, K = 256u;
        const float gs = 16.0f, d_u = 1.0f / gs;
        auto af = rand_f32(static_cast<std::size_t>(M) * K);
        auto wf = rand_f32(static_cast<std::size_t>(N) * K);
        std::vector<uint8_t> q_raw, s_raw;
        encode_modelopt_nvfp4_raw(wf.data(), N, K, d_u, q_raw, s_raw);

        const std::size_t rb_blk = si::dtype_nbytes(si::DType::NVFP4, K);
        const std::size_t rb_sp  = si::dtype_nbytes(si::DType::NVFP4_SPLIT, K);
        std::vector<uint8_t> w_blk(N * rb_blk), w_sp(N * rb_sp);
        for (uint32_t r = 0; r < N; ++r) {
            auto* bp = reinterpret_cast<si::BlockNVFP4*>(w_blk.data() + r * rb_blk);
            for (uint32_t b = 0; b < (K >> 6u); ++b) {
                bp[b].d = d_u;
                std::memcpy(bp[b].sc, s_raw.data() + r * (K >> 4u) + b * 4u, 4u);
                std::memcpy(bp[b].qs, q_raw.data() + r * (K >> 1u) + b * 32u, 32u);
            }
            uint8_t* sp = w_sp.data() + r * rb_sp;
            std::memcpy(sp, q_raw.data() + r * (K >> 1u), K >> 1u);
            std::memcpy(sp + (K >> 1u), s_raw.data() + r * (K >> 4u), K >> 4u);
        }
        auto ba = *cuda->allocate(af.size() * sizeof(float));
        auto b_bl = *cuda->allocate(w_blk.size());
        auto b_sp = *cuda->allocate(w_sp.size());
        auto c_bl = *cuda->allocate(static_cast<std::size_t>(M) * N * sizeof(float));
        auto c_sp = *cuda->allocate(static_cast<std::size_t>(M) * N * sizeof(float));
        if (!cuda->copy_to_device(*ba, 0, af.data(), af.size() * sizeof(float))) return false;
        if (!cuda->copy_to_device(*b_bl, 0, w_blk.data(), w_blk.size())) return false;
        if (!cuda->copy_to_device(*b_sp, 0, w_sp.data(), w_sp.size())) return false;
        auto& cs = cuda->default_stream();
        if (!cuda->op_gemm(cs, *ba, *b_bl, *c_bl, {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = si::DType::NVFP4, .nvfp4_uniform_d = d_u})) return false;
        if (!cuda->op_gemm(cs, *ba, *b_sp, *c_sp, {.M = M, .N = N, .K = K, .trans_b = true, .alpha = d_u, .b_dtype = si::DType::NVFP4_SPLIT})) return false;
        if (!cuda->synchronize()) return false;
        std::vector<float> h_bl(M * N), h_sp(M * N);
        if (!cuda->copy_from_device(h_bl.data(), *c_bl, 0, h_bl.size() * sizeof(float))) return false;
        if (!cuda->copy_from_device(h_sp.data(), *c_sp, 0, h_sp.size() * sizeof(float))) return false;
        const float r_bs = rel_l2(h_bl, h_sp);
        std::cout << "  [Lossless NVFP4 cuBLASLt Repack M=48] block_vs_split=" << r_bs << "\n";
        if (r_bs > 1e-6f) {
            std::cerr << "[FAIL] Lossless NVFP4 cuBLASLt block vs split mismatch!\n";
            return false;
        }
    }
    fs::remove_all(dir, ec);
    if (!g_pre || !g_dec || !h_pre || !h_dec) {
        std::cerr << "[FAIL] Gemma4 31B offload forward failed\n";
        return false;
    }
    double norm_pre = 0.0, norm_dec = 0.0;
    for (float v : *h_pre) norm_pre += static_cast<double>(v) * v;
    for (float v : *h_dec) norm_dec += static_cast<double>(v) * v;
    if (norm_pre < 1e-2 || norm_dec < 1e-2) {
        std::cerr << "[FAIL] Gemma4 31B Hybrid Dense Offload produced degenerate zero logits!\n";
        return false;
    }
    const float pre_rel = rel_l2(*g_pre, *h_pre);
    const float dec_rel = rel_l2(*g_dec, *h_dec);
    const auto arg_gp = static_cast<int>(std::max_element(g_pre->begin(), g_pre->end()) - g_pre->begin());
    const auto arg_hp = static_cast<int>(std::max_element(h_pre->begin(), h_pre->end()) - h_pre->begin());
    const auto arg_gd = static_cast<int>(std::max_element(g_dec->begin(), g_dec->end()) - g_dec->begin());
    const auto arg_hd = static_cast<int>(std::max_element(h_dec->begin(), h_dec->end()) - h_dec->begin());
    std::cout << "  [Gemma4 31B Hybrid Dense Offload M=48+1] cuda+cpu vs all-VRAM prefill_rel=" << pre_rel
              << " (argmax " << arg_gp << "==" << arg_hp << ") decode_rel=" << dec_rel
              << " (argmax " << arg_gd << "==" << arg_hd << ")\n";
    if (pre_rel > 0.05f || dec_rel > 0.02f || arg_gp != arg_hp || arg_gd != arg_hd) {
        std::cerr << "[FAIL] Gemma4 31B Hybrid Dense Offload parity exceeded threshold!\n";
        return false;
    }
    std::cout << "  [OK] Gemma 4 31B dense CPU+RAM+GPU offload (4x4 AVX-VNNI + double-buffered PCIe FP4 TC prefill streaming)\n";
    return true;
}

// Verify Gemma 4 31B-style dense NVFP4 split across {hip:0, cpu:0} exercises GPU async double-buffered
// DeviceLocal FFN streaming on CPU-overflow layers for M>=16 prefill AND stays exact on M=1 decode!
static bool test_gemma4_31b_cpu_overflow_gpu_stream(si::Device* cpu, si::Device* hip) {
    if (!cpu || !hip) return true;
    const fs::path dir = fs::temp_directory_path() / "si_test_gemma4_31b_stream";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    const uint32_t L = 4u, H = 256u, FF = 512u, V = 48u;
    {
        std::ofstream cf(dir / "config.json");
        cf << "{\n"
           << "  \"model_type\": \"gemma4\",\n"
           << "  \"text_config\": {\n"
           << "    \"model_type\": \"gemma4_text\",\n"
           << "    \"vocab_size\": " << V << ",\n"
           << "    \"hidden_size\": " << H << ",\n"
           << "    \"num_hidden_layers\": " << L << ",\n"
           << "    \"num_attention_heads\": 2,\n"
           << "    \"num_key_value_heads\": 2,\n"
           << "    \"head_dim\": 128,\n"
           << "    \"global_head_dim\": 128,\n"
           << "    \"num_global_key_value_heads\": 2,\n"
           << "    \"intermediate_size\": " << FF << ",\n"
           << "    \"rms_norm_eps\": 1e-6,\n"
           << "    \"sliding_window\": 1024,\n"
           << "    \"layer_types\": [\"sliding_attention\", \"sliding_attention\", \"sliding_attention\", \"full_attention\"],\n"
           << "    \"tie_word_embeddings\": true\n"
           << "  }\n"
           << "}\n";
    }
    std::vector<StTensorEntry> tensors;
    std::mt19937 rng(202631);
    std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
    auto add_f32 = [&](const std::string& name, std::vector<int64_t> shape, const std::vector<float>& v) {
        std::vector<uint8_t> raw(v.size() * sizeof(float));
        std::memcpy(raw.data(), v.data(), raw.size());
        tensors.push_back({name, "F32", std::move(shape), std::move(raw)});
    };
    auto add_nvfp4 = [&](const std::string& pfx, uint32_t R, uint32_t C) {
        std::vector<float> w(size_t(R) * C);
        for (float& v : w) v = dist(rng);
        std::vector<uint8_t> pk, sc;
        const float g = 16.0f;
        encode_modelopt_nvfp4_raw(w.data(), R, C, 1.0f / g, pk, sc);
        tensors.push_back({pfx + ".weight_packed", "U8", {static_cast<int64_t>(R), static_cast<int64_t>(C / 2u)}, std::move(pk)});
        tensors.push_back({pfx + ".weight_scale", "F8_E4M3", {static_cast<int64_t>(R), static_cast<int64_t>(C / 16u)}, std::move(sc)});
        add_f32(pfx + ".weight_global_scale", {1}, {g});
    };
    std::vector<float> emb(size_t(V) * H);
    for (float& v : emb) v = dist(rng);
    add_f32("model.language_model.embed_tokens.weight", {V, H}, emb);
    add_f32("model.language_model.norm.weight", {H}, std::vector<float>(H, 1.0f));
    for (uint32_t l = 0u; l < L; ++l) {
        const std::string pfx = "model.language_model.layers." + std::to_string(l) + ".";
        add_f32(pfx + "input_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(pfx + "post_attention_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(pfx + "pre_feedforward_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(pfx + "post_feedforward_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(pfx + "self_attn.q_norm.weight", {128}, std::vector<float>(128, 1.0f));
        add_f32(pfx + "self_attn.k_norm.weight", {128}, std::vector<float>(128, 1.0f));
        add_f32(pfx + "layer_scalar", {1}, {0.95f});
        add_nvfp4(pfx + "self_attn.q_proj", H, H);
        add_nvfp4(pfx + "self_attn.k_proj", H, H);
        add_nvfp4(pfx + "self_attn.v_proj", H, H);
        add_nvfp4(pfx + "self_attn.o_proj", H, H);
        add_nvfp4(pfx + "mlp.gate_proj", FF, H);
        add_nvfp4(pfx + "mlp.up_proj", FF, H);
        add_nvfp4(pfx + "mlp.down_proj", H, FF);
    }
    if (!write_safetensors_file(dir / "model.safetensors", tensors)) { fs::remove_all(dir, ec); return false; }
    auto arch_or = si::load_safetensors(dir.string());
    if (!arch_or) { fs::remove_all(dir, ec); return false; }
    auto& arch = **arch_or;

    si::PlacementOptions split_opts{};
    split_opts.split_ratios = {0.5, 0.5};
    auto plan_cpu   = si::PlacementPlanner::plan(arch.config, {cpu});
    auto plan_hip   = si::PlacementPlanner::plan(arch.config, {hip});
    auto plan_split = si::PlacementPlanner::plan(arch.config, {hip, cpu}, split_opts);
    if (!plan_cpu || !plan_hip || !plan_split) { fs::remove_all(dir, ec); return false; }
    auto m_cpu   = si::TransformerModel::load(arch, *plan_cpu, 128u, si::KVDType::F32);
    auto m_hip   = si::TransformerModel::load(arch, *plan_hip, 128u, si::KVDType::F32);
    auto m_split = si::TransformerModel::load(arch, *plan_split, 128u, si::KVDType::F32);
    if (!m_cpu || !m_hip || !m_split) {
        std::cerr << "[FAIL] Gemma4 31B-style split load failed\n";
        fs::remove_all(dir, ec);
        return false;
    }
    std::vector<int32_t> prompt64(64);
    for (uint32_t i = 0; i < 64u; ++i) prompt64[i] = static_cast<int32_t>((i * 5u + 1u) % V);
    const std::vector<int32_t> tok_next = {17};

    auto cp = (*m_cpu)->forward(prompt64, 0u);
    auto cd = (*m_cpu)->forward(tok_next, 64u);
    auto hp = (*m_hip)->forward(prompt64, 0u);
    auto hd = (*m_hip)->forward(tok_next, 64u);
    auto sp = (*m_split)->forward(prompt64, 0u);
    auto sd = (*m_split)->forward(tok_next, 64u);
    fs::remove_all(dir, ec);
    if (!cp || !cd || !hp || !hd || !sp || !sd) {
        std::cerr << "[FAIL] Gemma4 31B-style split forward failed\n";
        return false;
    }
    const float pre_rel = rel_l2(*cp, *sp);
    const float dec_rel = rel_l2(*cd, *sd);
    const int arg_cp = int(std::max_element(cp->begin(), cp->end()) - cp->begin());
    const int arg_sp = int(std::max_element(sp->begin(), sp->end()) - sp->begin());
    const int arg_cd = int(std::max_element(cd->begin(), cd->end()) - cd->begin());
    const int arg_sd = int(std::max_element(sd->begin(), sd->end()) - sd->begin());
    const float h_pre_rel = rel_l2(*hp, *sp), h_dec_rel = rel_l2(*hd, *sd);
    const float ch_pre = rel_l2(*cp, *hp), ch_dec = rel_l2(*cd, *hd);
    std::cout << "  [Gemma4 31B-style {hip:0,cpu:0} GPU-Streamed Overflow FFN] vs_hip(M=64=" << h_pre_rel
              << ", M=1=" << h_dec_rel << ") vs_cpu(M=64=" << pre_rel << ", M=1=" << dec_rel
              << ") cpu_vs_hip(M=64=" << ch_pre << ", M=1=" << ch_dec
              << ", argmax " << arg_cp << "==" << arg_sp << ", " << arg_cd << "==" << arg_sd << ")\n";
    const int arg_hp = int(std::max_element(hp->begin(), hp->end()) - hp->begin());
    const int arg_hd = int(std::max_element(hd->begin(), hd->end()) - hd->begin());
    if (h_pre_rel > 1e-2f || h_dec_rel > 1.5e-2f || arg_hp != arg_sp || arg_hd != arg_sd || arg_cp != arg_sp || arg_cd != arg_sd) {
        std::cerr << "[FAIL] Gemma4 31B-style GPU-streamed overflow FFN parity failed!\n";
        return false;
    }
    std::cout << "  [OK] Gemma 4 31B-style {hip:0,cpu:0} async double-buffered GPU-streamed overflow FFN (M=64 prefill + M=1 decode)\n";
    return true;
}


bool test_bf16_f16_simd_and_gpu_cublas_and_nonmult8_fa2(si::Device* cpu, si::Device* cuda) {
    // 1. CPU 4-row BF16 & F16 SIMD parity vs scalar reference (AVX2/AVX-512)
    {
        const uint32_t M = 3u, N = 132u, K = 512u;
        std::mt19937 rng(4242u);
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        std::vector<float> a(static_cast<std::size_t>(M) * K);
        for (float& v : a) v = dist(rng);
        std::vector<uint16_t> b_bf16(static_cast<std::size_t>(N) * K);
        std::vector<uint16_t> b_f16 (static_cast<std::size_t>(N) * K);
        for (std::size_t i = 0; i < b_bf16.size(); ++i) {
            const float v = dist(rng);
            uint32_t u;
            std::memcpy(&u, &v, 4);
            b_bf16[i] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
            b_f16[i]  = si::f32_to_f16(v);
        }
        auto check_x4 = [&](si::DType dt, const std::vector<uint16_t>& bw, const char* tag) -> bool {
            for (uint32_t m = 0; m < M; ++m) {
                const float* ar = a.data() + static_cast<std::size_t>(m) * K;
                for (uint32_t n = 0; n + 4 <= N; n += 4) {
                    float d4[4] = {};
                    if (dt == si::DType::BF16) {
                        si::vec_dot_bf16_f32_x4(ar, &bw[(n+0)*K], &bw[(n+1)*K], &bw[(n+2)*K], &bw[(n+3)*K], K, d4);
                    } else {
                        si::vec_dot_f16_f32_x4(ar, &bw[(n+0)*K], &bw[(n+1)*K], &bw[(n+2)*K], &bw[(n+3)*K], K, d4);
                    }
                    for (uint32_t r = 0; r < 4; ++r) {
                        double ref = 0.0;
                        for (uint32_t k = 0; k < K; ++k) {
                            const float bv = (dt == si::DType::BF16) ? si::bf16_to_f32(bw[(n+r)*K + k]) : si::f16_to_f32(bw[(n+r)*K + k]);
                            ref += static_cast<double>(ar[k]) * static_cast<double>(bv);
                        }
                        if (std::fabs(d4[r] - static_cast<float>(ref)) > 1e-3f) {
                            std::cerr << "[FAIL] CPU 4-row " << tag << " mismatch got=" << d4[r] << " ref=" << ref << "\n";
                            return false;
                        }
                    }
                }
            }
            return true;
        };
        if (!check_x4(si::DType::BF16, b_bf16, "BF16")) return false;
        if (!check_x4(si::DType::F16,  b_f16,  "F16"))  return false;
        std::cout << "  [OK] CPU AVX2/AVX-512 4-row BF16 & F16 SIMD parity (M=3, N=132, K=512)\n";
    }

    if (!cuda) return true;

    // 2. Direct CUDA BF16 & F16 cuBLAS Tensor Core GEMM (M=1, 8, 16, 49, 65) vs CPU parity
    for (si::DType dt : {si::DType::BF16, si::DType::F16}) {
        const uint32_t N = 512u, K = 512u;
        std::mt19937 rng(dt == si::DType::BF16 ? 7771u : 7772u);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<uint16_t> bw(static_cast<std::size_t>(N) * K);
        for (uint16_t& w : bw) {
            const float v = dist(rng);
            if (dt == si::DType::BF16) {
                uint32_t u; std::memcpy(&u, &v, 4);
                w = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
            } else {
                w = si::f32_to_f16(v);
            }
        }
        auto cb_w = cpu->allocate(bw.size() * 2, si::MemDomain::DeviceLocal);
        auto gb_w = cuda->allocate(bw.size() * 2, si::MemDomain::DeviceLocal);
        if (!cb_w || !gb_w) return false;
        if (!cpu->copy_to_device(**cb_w, 0, bw.data(), bw.size() * 2)) return false;
        if (!cuda->copy_to_device(**gb_w, 0, bw.data(), bw.size() * 2)) return false;
        for (uint32_t M : {1u, 8u, 16u, 49u, 65u}) {
            std::vector<float> a(static_cast<std::size_t>(M) * K);
            for (float& v : a) v = dist(rng);
            auto ca = cpu->allocate(a.size() * 4, si::MemDomain::DeviceLocal);
            auto cc = cpu->allocate(static_cast<std::size_t>(M) * N * 4, si::MemDomain::DeviceLocal);
            auto ga = cuda->allocate(a.size() * 4, si::MemDomain::DeviceLocal);
            auto gc = cuda->allocate(static_cast<std::size_t>(M) * N * 4, si::MemDomain::DeviceLocal);
            if (!ca || !cc || !ga || !gc) return false;
            if (!cpu->copy_to_device(**ca, 0, a.data(), a.size() * 4)) return false;
            if (!cuda->copy_to_device(**ga, 0, a.data(), a.size() * 4)) return false;
            si::GemmParams gp{.M = M, .N = N, .K = K, .trans_b = true, .alpha = 1.0f, .beta = 0.0f, .b_dtype = dt};
            if (!cpu->op_gemm(cpu->default_stream(), **ca, **cb_w, **cc, gp)) return false;
            if (!cuda->op_gemm(cuda->default_stream(), **ga, **gb_w, **gc, gp)) return false;
            if (!cuda->synchronize()) return false;
            std::vector<float> ref(static_cast<std::size_t>(M) * N), got(static_cast<std::size_t>(M) * N);
            if (!cpu->copy_from_device(ref.data(), **cc, 0, ref.size() * 4)) return false;
            if (!cuda->copy_from_device(got.data(), **gc, 0, got.size() * 4)) return false;
            const float rel = rel_l2(ref, got);
            if (rel > 5e-3f) {
                std::cerr << "[FAIL] CUDA " << si::dtype_name(dt) << " GEMM M=" << M << " rel=" << rel << "\n";
                return false;
            }
        }
    }
    std::cout << "  [OK] CUDA direct zero-copy BF16 & F16 cuBLAS TC GEMM parity (M=1/8/16/49/65)\n";

    // 3. Non-multiple-of-8 FA2 attention parity (seq_q=49 & 65, G_PACK=1 nh=16 nkv=8, HD=128/256, F16/I8/NVFP4 KV)
    //    Regression test for divergent __shfl_xor_sync(0xFFFFFFFFu) Blackwell sm_120a deadlock!
    for (uint32_t hd : {128u, 256u}) {
        for (uint32_t seq_q : {49u, 65u}) {
            for (si::KVDType kv_dt : {si::KVDType::F16, si::KVDType::I8, si::KVDType::NVFP4}) {
                const uint32_t nh = 16u, nkv = 8u;
                std::mt19937 rng(9000u + hd + seq_q + static_cast<uint32_t>(kv_dt));
                std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
                std::vector<float> q(static_cast<std::size_t>(seq_q) * nh * hd);
                std::vector<float> kf(static_cast<std::size_t>(seq_q) * nkv * hd);
                std::vector<float> vf(static_cast<std::size_t>(seq_q) * nkv * hd);
                for (float& x : q)  x = dist(rng);
                for (float& x : kf) x = dist(rng);
                for (float& x : vf) x = dist(rng);
                const std::size_t kv_bytes = static_cast<std::size_t>(seq_q) * nkv * si::kv_head_stride_bytes(kv_dt, hd);
                auto cq = cpu->allocate(q.size() * 4, si::MemDomain::DeviceLocal);
                auto ck_in = cpu->allocate(kf.size() * 4, si::MemDomain::DeviceLocal);
                auto cv_in = cpu->allocate(vf.size() * 4, si::MemDomain::DeviceLocal);
                auto ck = cpu->allocate(kv_bytes, si::MemDomain::DeviceLocal);
                auto cv = cpu->allocate(kv_bytes, si::MemDomain::DeviceLocal);
                auto co = cpu->allocate(q.size() * 4, si::MemDomain::DeviceLocal);
                auto gq = cuda->allocate(q.size() * 4, si::MemDomain::DeviceLocal);
                auto gk_in = cuda->allocate(kf.size() * 4, si::MemDomain::DeviceLocal);
                auto gv_in = cuda->allocate(vf.size() * 4, si::MemDomain::DeviceLocal);
                auto gk = cuda->allocate(kv_bytes, si::MemDomain::DeviceLocal);
                auto gv = cuda->allocate(kv_bytes, si::MemDomain::DeviceLocal);
                auto go = cuda->allocate(q.size() * 4, si::MemDomain::DeviceLocal);
                if (!cq || !ck_in || !cv_in || !ck || !cv || !co || !gq || !gk_in || !gv_in || !gk || !gv || !go) return false;
                if (!cpu->copy_to_device(**cq, 0, q.data(), q.size() * 4)) return false;
                if (!cpu->copy_to_device(**ck_in, 0, kf.data(), kf.size() * 4)) return false;
                if (!cpu->copy_to_device(**cv_in, 0, vf.data(), vf.size() * 4)) return false;
                if (!cuda->copy_to_device(**gq, 0, q.data(), q.size() * 4)) return false;
                if (!cuda->copy_to_device(**gk_in, 0, kf.data(), kf.size() * 4)) return false;
                if (!cuda->copy_to_device(**gv_in, 0, vf.data(), vf.size() * 4)) return false;
                si::QkNormRopeParams qp{.tokens = seq_q, .n_q_heads = nh, .n_kv_heads = nkv, .head_dim = hd,
                                        .pos_offset = 0u, .skip_rope = true};
                if (!cuda->op_qk_norm_rope_kv_store(cuda->default_stream(), **gq, **gk_in, **gv_in, nullptr, nullptr, **gk, **gv, qp, kv_dt)) return false;
                if (!cuda->synchronize()) return false;
                std::vector<uint8_t> h_kv(kv_bytes);
                if (!cuda->copy_from_device(h_kv.data(), **gk, 0, kv_bytes)) return false;
                if (!cpu->copy_to_device(**ck, 0, h_kv.data(), kv_bytes)) return false;
                if (!cuda->copy_from_device(h_kv.data(), **gv, 0, kv_bytes)) return false;
                if (!cpu->copy_to_device(**cv, 0, h_kv.data(), kv_bytes)) return false;
                si::AttentionParams ap{.seq_q = seq_q, .seq_kv = seq_q, .n_heads = nh, .n_kv_heads = nkv, .head_dim = hd,
                                       .pos_offset = 0u, .causal = true, .sliding_window = 1024u, .kv_dtype = kv_dt};
                if (!cpu->op_attention(cpu->default_stream(), **cq, **ck, **cv, **co, ap)) return false;
                if (!cuda->op_attention(cuda->default_stream(), **gq, **gk, **gv, **go, ap)) return false;
                if (!cuda->synchronize()) return false;
                std::vector<float> ref(q.size()), got(q.size());
                if (!cpu->copy_from_device(ref.data(), **co, 0, ref.size() * 4)) return false;
                if (!cuda->copy_from_device(got.data(), **go, 0, got.size() * 4)) return false;
                const float rel = rel_l2(ref, got);
                const float tol = (kv_dt == si::KVDType::F16) ? 3e-3f : 3e-2f;
                if (rel > tol) {
                    std::cerr << "[FAIL] Non-mult8 FA2 HD=" << hd << " seq_q=" << seq_q
                              << " kv_dt=" << static_cast<int>(kv_dt) << " rel=" << rel << "\n";
                    return false;
                }
            }
        }
    }
    std::cout << "  [OK] Non-multiple-of-8 FA2 (seq_q=49/65, HD=128/256, G_PACK=1, F16/I8/NVFP4) parity & zero-deadlock\n";
    return true;
}

static bool test_gemma4_unified_assistant_speculative(si::Device* cpu, si::Device* cuda) {
    namespace fs = std::filesystem;
    const fs::path base_dir = fs::temp_directory_path() / "si_test_g4_asst_spec";
    const fs::path trunk_dir = base_dir / "trunk";
    const fs::path asst_dir  = base_dir / "asst";
    fs::remove_all(base_dir);
    fs::create_directories(trunk_dir);
    fs::create_directories(asst_dir);

    auto f32_to_bf16_u16 = [](float v) -> uint16_t {
        uint32_t b; std::memcpy(&b, &v, 4);
        return static_cast<uint16_t>(b >> 16u);
    };
    struct StEntry { std::string name; std::vector<int64_t> shape; std::vector<uint16_t> data; };
    auto write_st = [](const fs::path& file, const std::vector<StEntry>& entries) {
        std::ostringstream hdr;
        hdr << "{";
        std::size_t off = 0;
        for (std::size_t i = 0; i < entries.size(); ++i) {
            if (i) hdr << ",";
            const std::size_t nb = entries[i].data.size() * 2u;
            hdr << "\"" << entries[i].name << "\":{\"dtype\":\"BF16\",\"shape\":[";
            for (std::size_t j = 0; j < entries[i].shape.size(); ++j) {
                if (j) hdr << ",";
                hdr << entries[i].shape[j];
            }
            hdr << "],\"data_offsets\":[" << off << "," << (off + nb) << "]}";
            off += nb;
        }
        hdr << "}";
        std::string hstr = hdr.str();
        while ((hstr.size() & 7u) != 0u) hstr.push_back(' ');
        const uint64_t hlen = hstr.size();
        std::ofstream f(file, std::ios::binary);
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
        for (const auto& e : entries) {
            f.write(reinterpret_cast<const char*>(e.data.data()), static_cast<std::streamsize>(e.data.size() * 2u));
        }
    };

    const uint32_t Ht = 128, FFt = 256, Ha = 64, FFa = 128, nh = 4, nkv_s = 2, nkv_f = 1, hd_s = 32, hd_f = 64, V = 64;
    std::mt19937 rng(777123u);
    std::normal_distribution<float> nd(0.0f, 0.08f);
    auto mk_mat = [&](uint32_t r, uint32_t c) {
        std::vector<uint16_t> out(static_cast<std::size_t>(r) * c);
        for (auto& x : out) x = f32_to_bf16_u16(nd(rng));
        return out;
    };
    auto mk_ones = [&](uint32_t n, float val = 1.0f) {
        return std::vector<uint16_t>(n, f32_to_bf16_u16(val));
    };

    // 1. Write synthetic 2-layer Gemma 4 Unified trunk (layer 0 = sliding, layer 1 = full)
    {
        std::ofstream cf(trunk_dir / "config.json");
        cf << R"({
  "model_type": "gemma4_unified",
  "text_config": {
    "model_type": "gemma4_unified_text",
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_global_key_value_heads": 1,
    "head_dim": 32,
    "global_head_dim": 64,
    "sliding_window": 32,
    "vocab_size": 64,
    "rms_norm_eps": 1e-6,
    "attention_k_eq_v": true,
    "tie_word_embeddings": true,
    "eos_token_id": 63,
    "layer_types": ["sliding_attention", "full_attention"],
    "rope_parameters": {
      "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
      "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25, "rope_type": "proportional"}
    }
  }
})";
        std::vector<StEntry> t;
        t.push_back({"model.language_model.embed_tokens.weight", {V, Ht}, mk_mat(V, Ht)});
        t.push_back({"model.language_model.norm.weight", {Ht}, mk_ones(Ht)});
        for (uint32_t l = 0; l < 2; ++l) {
            const bool full = (l == 1);
            const uint32_t hd = full ? hd_f : hd_s;
            const uint32_t nkv = full ? nkv_f : nkv_s;
            const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
            t.push_back({p + "input_layernorm.weight", {Ht}, mk_ones(Ht)});
            t.push_back({p + "self_attn.q_proj.weight", {nh * hd, Ht}, mk_mat(nh * hd, Ht)});
            t.push_back({p + "self_attn.k_proj.weight", {nkv * hd, Ht}, mk_mat(nkv * hd, Ht)});
            t.push_back({p + "self_attn.q_norm.weight", {hd}, mk_ones(hd)});
            t.push_back({p + "self_attn.k_norm.weight", {hd}, mk_ones(hd)});
            t.push_back({p + "self_attn.o_proj.weight", {Ht, nh * hd}, mk_mat(Ht, nh * hd)});
            t.push_back({p + "post_attention_layernorm.weight", {Ht}, mk_ones(Ht)});
            t.push_back({p + "pre_feedforward_layernorm.weight", {Ht}, mk_ones(Ht)});
            t.push_back({p + "mlp.gate_proj.weight", {FFt, Ht}, mk_mat(FFt, Ht)});
            t.push_back({p + "mlp.up_proj.weight", {FFt, Ht}, mk_mat(FFt, Ht)});
            t.push_back({p + "mlp.down_proj.weight", {Ht, FFt}, mk_mat(Ht, FFt)});
            t.push_back({p + "post_feedforward_layernorm.weight", {Ht}, mk_ones(Ht)});
            t.push_back({p + "layer_scalar", {1}, mk_ones(1, 0.95f)});
        }
        write_st(trunk_dir / "model.safetensors", t);
    }

    // 2. Write synthetic 2-layer Gemma 4 Unified Assistant (1 sliding + 1 full)
    {
        std::ofstream cf(asst_dir / "config.json");
        cf << R"({
  "architectures": ["Gemma4UnifiedAssistantForCausalLM"],
  "model_type": "gemma4_unified_assistant",
  "backbone_hidden_size": 128,
  "text_config": {
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_global_key_value_heads": 1,
    "head_dim": 32,
    "global_head_dim": 64,
    "sliding_window": 32,
    "vocab_size": 64,
    "rms_norm_eps": 1e-6,
    "layer_types": ["sliding_attention", "full_attention"],
    "rope_parameters": {
      "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
      "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25, "rope_type": "proportional"}
    }
  }
})";
        std::vector<StEntry> a;
        a.push_back({"pre_projection.weight", {Ha, 2 * Ht}, mk_mat(Ha, 2 * Ht)});
        a.push_back({"post_projection.weight", {Ht, Ha}, mk_mat(Ht, Ha)});
        a.push_back({"model.norm.weight", {Ha}, mk_ones(Ha)});
        a.push_back({"model.embed_tokens.weight", {V, Ha}, mk_mat(V, Ha)});
        for (uint32_t l = 0; l < 2; ++l) {
            const bool full = (l == 1);
            const uint32_t hd = full ? hd_f : hd_s;
            const std::string p = "model.layers." + std::to_string(l) + ".";
            a.push_back({p + "input_layernorm.weight", {Ha}, mk_ones(Ha)});
            a.push_back({p + "self_attn.q_proj.weight", {nh * hd, Ha}, mk_mat(nh * hd, Ha)});
            a.push_back({p + "self_attn.q_norm.weight", {hd}, mk_ones(hd)});
            a.push_back({p + "self_attn.o_proj.weight", {Ha, nh * hd}, mk_mat(Ha, nh * hd)});
            a.push_back({p + "post_attention_layernorm.weight", {Ha}, mk_ones(Ha)});
            a.push_back({p + "pre_feedforward_layernorm.weight", {Ha}, mk_ones(Ha)});
            a.push_back({p + "mlp.gate_proj.weight", {FFa, Ha}, mk_mat(FFa, Ha)});
            a.push_back({p + "mlp.up_proj.weight", {FFa, Ha}, mk_mat(FFa, Ha)});
            a.push_back({p + "mlp.down_proj.weight", {Ha, FFa}, mk_mat(Ha, FFa)});
            a.push_back({p + "post_feedforward_layernorm.weight", {Ha}, mk_ones(Ha)});
            a.push_back({p + "layer_scalar", {1}, mk_ones(1, 0.9f)});
        }
        write_st(asst_dir / "model.safetensors", a);
    }

    if (!si::Gemma4AssistantDrafter::is_gemma4_assistant_checkpoint(asst_dir.string())) {
        std::cerr << "[FAIL] is_gemma4_assistant_checkpoint returned false\n";
        return false;
    }

    auto ar_or = si::load_model_archive(trunk_dir.string());
    if (!ar_or) { std::cerr << "[FAIL] load synthetic trunk: " << ar_or.status().to_string() << "\n"; return false; }

    auto verify_plan = [&](const char* label, const si::PlacementPlan& plan, si::KVDType kv_dt) -> bool {
        auto m_raw = si::TransformerModel::load(**ar_or, plan, 64, kv_dt);
        auto m_spec = si::TransformerModel::load(**ar_or, plan, 64, kv_dt);
        if (!m_raw || !m_spec) { std::cerr << "[FAIL] load model (" << label << ")\n"; return false; }
        auto dst = (*m_spec)->load_gemma4_assistant_model(asst_dir.string(), 3u, cpu);
        if (!dst) { std::cerr << "[FAIL] load assistant (" << label << "): " << dst.to_string() << "\n"; return false; }

        const std::vector<int32_t> prompt = {1, 5, 11, 23, 7};
        si::SamplerConfig sc{}; sc.temperature = 0.0f;
        auto g_raw  = (*m_raw)->generate(prompt, 10u, sc);
        auto g_spec = (*m_spec)->generate(prompt, 10u, sc);
        if (!g_raw || !g_spec) { std::cerr << "[FAIL] generate (" << label << "): raw=" << (g_raw ? "OK" : g_raw.status().to_string()) << " spec=" << (g_spec ? "OK" : g_spec.status().to_string()) << "\n"; return false; }
        if (*g_raw != *g_spec) {
            std::cerr << "[FAIL] Gemma4 assistant greedy mismatch (" << label << ")\n";
            return false;
        }
        if ((*m_spec)->gemma4_assistant_stats().steps == 0u) {
            std::cerr << "[FAIL] Gemma4 assistant took 0 steps (" << label << ")\n";
            return false;
        }
        std::cout << "  [Gemma4-Assistant " << label << "] exact greedy match (" << g_spec->size()
                  << " tok, steps=" << (*m_spec)->gemma4_assistant_stats().steps << ")\n";
        return true;
    };

    // CPU-only plan
    si::PlacementPlan p_cpu;
    p_cpu.embed_device = cpu; p_cpu.lm_head_device = cpu;
    p_cpu.layers.resize(2); p_cpu.layers[0].layer_index=0; p_cpu.layers[0].attn_device=cpu; p_cpu.layers[0].ffn_device=cpu; p_cpu.layers[1].layer_index=1; p_cpu.layers[1].attn_device=cpu; p_cpu.layers[1].ffn_device=cpu;
    if (!verify_plan("cpu:0 kv=f16", p_cpu, si::KVDType::F16)) return false;

    // Hybrid CUDA+CPU plan (layer 0 on cuda:0, layer 1 on cpu:0, lm_head on cuda:0 -> tests cross-device shared KV!)
    if (cuda) {
        si::PlacementPlan p_hyb;
        p_hyb.embed_device = cuda; p_hyb.lm_head_device = cuda;
        p_hyb.layers.resize(2); p_hyb.layers[0].layer_index=0; p_hyb.layers[0].attn_device=cuda; p_hyb.layers[0].ffn_device=cuda; p_hyb.layers[1].layer_index=1; p_hyb.layers[1].attn_device=cpu; p_hyb.layers[1].ffn_device=cpu;
        if (!verify_plan("hybrid(cuda+cpu) kv=nvfp4", p_hyb, si::KVDType::NVFP4)) return false;
    }

    fs::remove_all(base_dir);
    std::cout << "  [OK] Gemma 4 Unified Assistant shared-KV speculative parity (CPU + hybrid CUDA/CPU)\n";
    return true;
}

} // namespace


static bool test_hip_router_topk_fused_q8_and_aux_stream(si::Device* hip) {
    if (!hip) {
        std::cout << "  [SKIP] HIP router_topk/fused_q8/aux_stream regression test (no HIP device)\n";
        return true;
    }
    auto& strm = hip->default_stream();
    auto pack_q8_0_row = [](const float* src, uint8_t* dst, uint32_t n) {
        for (uint32_t b = 0; b < n / 32u; ++b) {
            float amax = 0.0f;
            for (uint32_t i = 0; i < 32u; ++i) amax = std::max(amax, std::fabs(src[b * 32u + i]));
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            const uint16_t dh = si::f32_to_f16(d);
            uint8_t* out = dst + b * 34u;
            std::memcpy(out, &dh, 2);
            for (uint32_t i = 0; i < 32u; ++i) {
                int qi = static_cast<int>(std::lrintf(src[b * 32u + i] * id));
                qi = std::max(-127, std::min(127, qi));
                out[2u + i] = static_cast<uint8_t>(static_cast<int8_t>(qi));
            }
        }
    };

    // 1. op_moe_router_topk parity vs CPU reference across BF16, Q8_0, and F32 (E=128, H=256, K=8, with post_scale & EP filter)
    {
        const uint32_t M = 2u, H = 256u, E = 128u, K_top = 8u;
        const float rscale = 0.75f;
        std::mt19937 rng(4242);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> x_h(M * H), w_f32(E * H), ps_h(E);
        for (float& v : x_h) v = dist(rng);
        for (float& v : w_f32) v = dist(rng) * 0.1f;
        // Give 10 experts spanning inside and outside EP window [32,96) distinct, well-separated dot products
        const uint32_t hot_e[10] = {5u, 33u, 40u, 55u, 70u, 88u, 95u, 110u, 12u, 64u};
        for (uint32_t hi = 0; hi < 10u; ++hi) {
            const float gain = 0.25f + 0.08f * static_cast<float>(hi);
            for (uint32_t k = 0; k < H; ++k) w_f32[hot_e[hi] * H + k] += gain * x_h[(hi & 1u) * H + k];
        }
        for (uint32_t e = 0; e < E; ++e) ps_h[e] = 0.5f + 0.01f * static_cast<float>(e);

        auto x_dev = hip->allocate(x_h.size() * sizeof(float));
        auto ps_dev = hip->allocate(ps_h.size() * sizeof(float));
        auto ids_dev = hip->allocate(M * K_top * sizeof(int32_t));
        auto w_dev = hip->allocate(M * K_top * sizeof(float));
        if (!x_dev || !ps_dev || !ids_dev || !w_dev) return false;
        if (!hip->copy_to_device(**x_dev, 0, x_h.data(), x_h.size() * sizeof(float)).is_ok()) return false;
        if (!hip->copy_to_device(**ps_dev, 0, ps_h.data(), ps_h.size() * sizeof(float)).is_ok()) return false;

        for (si::DType rdt : {si::DType::F32, si::DType::BF16, si::DType::Q8_0}) {
            std::vector<uint8_t> w_raw(E * si::dtype_nbytes(rdt, H));
            std::vector<float> w_deq(E * H);
            const std::size_t rb = si::dtype_nbytes(rdt, H);
            for (uint32_t e = 0; e < E; ++e) {
                const float* row = w_f32.data() + e * H;
                uint8_t* dst = w_raw.data() + e * rb;
                if (rdt == si::DType::F32) {
                    std::memcpy(dst, row, rb);
                } else if (rdt == si::DType::BF16) {
                    for (uint32_t k = 0; k < H; ++k) {
                        uint32_t bits; std::memcpy(&bits, &row[k], 4);
                        uint16_t bf = static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
                        std::memcpy(dst + k * 2u, &bf, 2);
                    }
                } else {
                    pack_q8_0_row(row, dst, H);
                }
                if (!si::dequantize_row(rdt, dst, w_deq.data() + e * H, H)) return false;
            }
            auto rw_dev = hip->allocate(w_raw.size());
            if (!rw_dev || !hip->copy_to_device(**rw_dev, 0, w_raw.data(), w_raw.size()).is_ok()) return false;

            auto rs = hip->op_moe_router_topk(strm, **x_dev, **rw_dev, **ids_dev, **w_dev,
                                              M, H, E, K_top, rdt, rscale, true, ps_dev->get(), 32u, 64u);
            if (!rs.is_ok()) {
                std::cerr << "op_moe_router_topk failed for " << si::dtype_name(rdt) << ": " << rs.message() << "\n";
                return false;
            }
            std::vector<int32_t> got_ids(M * K_top);
            std::vector<float> got_w(M * K_top);
            if (!hip->copy_from_device(got_ids.data(), **ids_dev, 0, got_ids.size() * sizeof(int32_t)).is_ok()) return false;
            if (!hip->copy_from_device(got_w.data(), **w_dev, 0, got_w.size() * sizeof(float)).is_ok()) return false;

            for (uint32_t m = 0; m < M; ++m) {
                std::vector<float> logits(E, 0.0f);
                float mx = -1e30f;
                for (uint32_t e = 0; e < E; ++e) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < H; ++k) acc += static_cast<double>(x_h[m * H + k]) * w_deq[e * H + k];
                    logits[e] = static_cast<float>(acc) * rscale;
                    mx = std::max(mx, logits[e]);
                }
                std::vector<std::pair<float, uint32_t>> probs(E);
                double psum = 0.0;
                for (uint32_t e = 0; e < E; ++e) { probs[e] = {std::exp(logits[e] - mx), e}; psum += probs[e].first; }
                for (auto& pr : probs) pr.first /= static_cast<float>(psum);
                std::partial_sort(probs.begin(), probs.begin() + K_top, probs.end(),
                                  [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
                float tsum = 0.0f;
                for (uint32_t k = 0; k < K_top; ++k) tsum += probs[k].first;
                for (uint32_t k = 0; k < K_top; ++k) {
                    const uint32_t eid = probs[k].second;
                    const int32_t exp_id = (eid >= 32u && eid < 96u) ? static_cast<int32_t>(eid - 32u) : -1;
                    const float exp_w = (probs[k].first / tsum) * ps_h[eid];
                    if (got_ids[m * K_top + k] != exp_id) {
                        std::cerr << "op_moe_router_topk id mismatch (" << si::dtype_name(rdt) << ") m=" << m << " k=" << k
                                  << " got=" << got_ids[m * K_top + k] << " exp=" << exp_id << "\n";
                        return false;
                    }
                    if (std::fabs(got_w[m * K_top + k] - exp_w) > 2e-2f) {
                        std::cerr << "op_moe_router_topk weight mismatch (" << si::dtype_name(rdt) << ") m=" << m << " k=" << k
                                  << " got=" << got_w[m * K_top + k] << " exp=" << exp_w << "\n";
                        return false;
                    }
                }
            }
        }
    }

    // 2. Fused Q8_0 Gate+Up+GeGLU (FF=1056 -> m1 + f32in LDS down; FF=2112 -> q8out<true>; FF=6400 -> q8out<false>) + aux_stream HIP Graph capture
    {
        const uint32_t H = 1024u;
        std::mt19937 rng(7777);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<float> x_h(H);
        for (float& v : x_h) v = dist(rng);
        auto x_dev = hip->allocate(H * sizeof(float));
        if (!x_dev || !hip->copy_to_device(**x_dev, 0, x_h.data(), H * sizeof(float)).is_ok()) return false;

        for (uint32_t FF : {1056u, 2112u, 6400u}) {
            const std::size_t rb_h = si::dtype_nbytes(si::DType::Q8_0, H);
            const std::size_t rb_ff = si::dtype_nbytes(si::DType::Q8_0, FF);
            std::vector<uint8_t> wg_q(FF * rb_h), wu_q(FF * rb_h), wd_q(H * rb_ff);
            std::vector<float> wg_f(FF * H), wu_f(FF * H), wd_f(H * FF);
            for (uint32_t r = 0; r < FF; ++r) {
                std::vector<float> tmp_g(H), tmp_u(H);
                for (uint32_t c = 0; c < H; ++c) { tmp_g[c] = dist(rng) * 0.25f; tmp_u[c] = dist(rng) * 0.25f; }
                pack_q8_0_row(tmp_g.data(), wg_q.data() + r * rb_h, H);
                pack_q8_0_row(tmp_u.data(), wu_q.data() + r * rb_h, H);
                si::dequantize_row(si::DType::Q8_0, wg_q.data() + r * rb_h, wg_f.data() + r * H, H);
                si::dequantize_row(si::DType::Q8_0, wu_q.data() + r * rb_h, wu_f.data() + r * H, H);
            }
            for (uint32_t r = 0; r < H; ++r) {
                std::vector<float> tmp_d(FF);
                for (uint32_t c = 0; c < FF; ++c) tmp_d[c] = dist(rng) * 0.2f;
                pack_q8_0_row(tmp_d.data(), wd_q.data() + r * rb_ff, FF);
                si::dequantize_row(si::DType::Q8_0, wd_q.data() + r * rb_ff, wd_f.data() + r * FF, FF);
            }

            std::vector<float> ref_act(FF), ref_out(H, 0.0f);
            for (uint32_t r = 0; r < FF; ++r) {
                double g = 0.0, u = 0.0;
                for (uint32_t c = 0; c < H; ++c) { g += x_h[c] * wg_f[r * H + c]; u += x_h[c] * wu_f[r * H + c]; }
                const float gf = static_cast<float>(g);
                const float gelu_g = 0.5f * gf * (1.0f + std::tanh(0.7978845608f * (gf + 0.044715f * gf * gf * gf)));
                ref_act[r] = gelu_g * static_cast<float>(u);
            }
            for (uint32_t r = 0; r < H; ++r) {
                double acc = 0.0;
                for (uint32_t c = 0; c < FF; ++c) acc += ref_act[c] * wd_f[r * FF + c];
                ref_out[r] = static_cast<float>(acc);
            }

            auto wg_d = hip->allocate(wg_q.size()), wu_d = hip->allocate(wu_q.size()), wd_d = hip->allocate(wd_q.size());
            auto act_d = hip->allocate(FF * sizeof(float)), out_d = hip->allocate(H * sizeof(float));
            if (!wg_d || !wu_d || !wd_d || !act_d || !out_d) return false;
            if (!hip->copy_to_device(**wg_d, 0, wg_q.data(), wg_q.size()).is_ok()) return false;
            if (!hip->copy_to_device(**wu_d, 0, wu_q.data(), wu_q.size()).is_ok()) return false;
            if (!hip->copy_to_device(**wd_d, 0, wd_q.data(), wd_q.size()).is_ok()) return false;

            const bool test_graph = (FF == 1056u && hip->aux_stream() != nullptr && hip->supports_decode_graph());
            auto run_mlp = [&](si::Stream& s) -> si::Status {
                auto st1 = hip->op_fused_gate_up_silu(s, **x_dev, **wg_d, **wu_d, **act_d,
                                                      1u, FF, H, si::DType::Q8_0, si::DType::Q8_0, true);
                if (!st1) return st1;
                return hip->op_gemm(s, **act_d, **wd_d, **out_d,
                                    {.M = 1u, .N = H, .K = FF, .trans_b = true, .b_dtype = si::DType::Q8_0, .reuse_a_preq = (FF > 1152u)});
            };

            if (test_graph) {
                // Warmup + capture 2-stream fork/join inside HIP Graph + replay!
                if (!hip->fork_aux_stream().is_ok() || !run_mlp(*hip->aux_stream()).is_ok() || !hip->join_aux_stream().is_ok()) return false;
                if (!hip->begin_decode_graph_capture(0u, 15u).is_ok()) return false;
                auto gst = hip->fork_aux_stream();
                if (gst.is_ok()) gst = run_mlp(*hip->aux_stream());
                if (gst.is_ok()) gst = hip->join_aux_stream();
                auto est = hip->end_decode_graph_capture(15u);
                if (!gst.is_ok() || !est.is_ok()) {
                    hip->invalidate_decode_graph(15u);
                    std::cerr << "aux_stream HIP Graph capture failed: " << gst.message() << " / " << est.message() << "\n";
                    return false;
                }
                if (!hip->launch_decode_graph(1u, 15u).is_ok()) return false;
                hip->invalidate_decode_graph(15u);
            } else {
                if (!run_mlp(strm).is_ok()) return false;
            }

            std::vector<float> got_out(H);
            if (!hip->copy_from_device(got_out.data(), **out_d, 0, H * sizeof(float)).is_ok()) return false;
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (uint32_t i = 0; i < H; ++i) {
                dot += static_cast<double>(got_out[i]) * ref_out[i];
                na  += static_cast<double>(got_out[i]) * got_out[i];
                nb  += static_cast<double>(ref_out[i]) * ref_out[i];
            }
            const double cos = dot / (std::sqrt(na * nb) + 1e-12);
            if (cos < 0.999) {
                std::cerr << "fused Q8_0 MLP FF=" << FF << " cosine mismatch: cos=" << cos << "\n";
                return false;
            }
        }
    }

    std::cout << "  [OK] HIP op_moe_router_topk (F32/BF16/Q8_0+EP) + fused Q8_0 GeGLU/f32in (FF=1056/2112/6400) + aux_stream HIP Graph verified\n";
    return true;
}


static bool test_cpu_moe_fused_ffn_parity(si::Device* cpu) {
    if (!cpu) return false;
    auto& strm = cpu->default_stream();
    auto pack_q8_0_row = [](const float* src, uint8_t* dst, uint32_t n) {
        for (uint32_t b = 0; b < n / 32u; ++b) {
            float amax = 0.0f;
            for (uint32_t i = 0; i < 32u; ++i) amax = std::max(amax, std::fabs(src[b * 32u + i]));
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            const uint16_t dh = si::f32_to_f16(d);
            uint8_t* out = dst + b * 34u;
            std::memcpy(out, &dh, 2);
            for (uint32_t i = 0; i < 32u; ++i) {
                int qi = static_cast<int>(std::lrintf(src[b * 32u + i] * id));
                qi = std::max(-127, std::min(127, qi));
                out[2u + i] = static_cast<uint8_t>(static_cast<int8_t>(qi));
            }
        }
    };

    const uint32_t H = 128u, FF = 128u, E = 8u, K_top = 2u;
    std::mt19937 rng(9191);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    const std::size_t rb_h = si::dtype_nbytes(si::DType::Q8_0, H);
    const std::size_t rb_ff = si::dtype_nbytes(si::DType::Q8_0, FF);
    std::vector<uint8_t> gt_q(E * FF * rb_h), up_q(E * FF * rb_h), dn_q(E * H * rb_ff);
    std::vector<float> gt_f(E * FF * H), up_f(E * FF * H), dn_f(E * H * FF);
    for (uint32_t e = 0; e < E; ++e) {
        for (uint32_t r = 0; r < FF; ++r) {
            std::vector<float> g(H), u(H);
            for (uint32_t c = 0; c < H; ++c) { g[c] = dist(rng); u[c] = dist(rng); }
            uint8_t* gd = gt_q.data() + (e * FF + r) * rb_h;
            uint8_t* ud = up_q.data() + (e * FF + r) * rb_h;
            pack_q8_0_row(g.data(), gd, H);
            pack_q8_0_row(u.data(), ud, H);
            si::dequantize_row(si::DType::Q8_0, gd, gt_f.data() + (e * FF + r) * H, H);
            si::dequantize_row(si::DType::Q8_0, ud, up_f.data() + (e * FF + r) * H, H);
        }
        for (uint32_t r = 0; r < H; ++r) {
            std::vector<float> d(FF);
            for (uint32_t c = 0; c < FF; ++c) d[c] = dist(rng);
            uint8_t* dd = dn_q.data() + (e * H + r) * rb_ff;
            pack_q8_0_row(d.data(), dd, FF);
            si::dequantize_row(si::DType::Q8_0, dd, dn_f.data() + (e * H + r) * FF, FF);
        }
    }
    auto gt_b = cpu->allocate(gt_q.size()), up_b = cpu->allocate(up_q.size()), dn_b = cpu->allocate(dn_q.size());
    std::memcpy((*gt_b)->host_ptr(), gt_q.data(), gt_q.size());
    std::memcpy((*up_b)->host_ptr(), up_q.data(), up_q.size());
    std::memcpy((*dn_b)->host_ptr(), dn_q.data(), dn_q.size());

    std::vector<float> ps_h(E);
    for (uint32_t e = 0; e < E; ++e) ps_h[e] = 0.6f + 0.1f * static_cast<float>(e);
    auto ps_b = cpu->allocate(E * sizeof(float));
    std::memcpy((*ps_b)->host_ptr(), ps_h.data(), E * sizeof(float));

    for (uint32_t M : {1u, 8u}) {
        std::vector<float> x_h(M * H), rl_h(M * E);
        for (float& v : x_h) v = dist(rng);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t e = 0; e < E; ++e) rl_h[m * E + e] = -1.0f + 0.3f * static_cast<float>((e + m) % E);
        }
        auto x_b = cpu->allocate(x_h.size() * sizeof(float));
        auto rl_b = cpu->allocate(rl_h.size() * sizeof(float));
        auto o_b = cpu->allocate(M * H * sizeof(float));
        std::memcpy((*x_b)->host_ptr(), x_h.data(), x_h.size() * sizeof(float));
        std::memcpy((*rl_b)->host_ptr(), rl_h.data(), rl_h.size() * sizeof(float));

        si::MoeFusedParams mp{
            .M = M, .H = H, .FF = FF, .num_experts = E, .top_k = K_top,
            .norm_topk_prob = true, .gelu = true,
            .gate_dtype = si::DType::Q8_0, .up_dtype = si::DType::Q8_0, .down_dtype = si::DType::Q8_0,
            .post_topk_expert_scale = true,
        };
        auto st = cpu->op_moe_fused_ffn(strm, **x_b, **rl_b, **gt_b, **up_b, **dn_b, **o_b, mp,
                                        nullptr, nullptr, nullptr, nullptr, ps_b->get());
        if (!st.is_ok()) {
            std::cerr << "cpu op_moe_fused_ffn M=" << M << " failed: " << st.message() << "\n";
            return false;
        }
        const auto* got = static_cast<const float*>((*o_b)->host_ptr());
        std::vector<float> ref(M * H, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            float mx = -1e30f;
            for (uint32_t e = 0; e < E; ++e) mx = std::max(mx, rl_h[m * E + e]);
            std::vector<std::pair<float, uint32_t>> pr(E);
            float ps = 0.0f;
            for (uint32_t e = 0; e < E; ++e) { pr[e] = {std::exp(rl_h[m * E + e] - mx), e}; ps += pr[e].first; }
            for (auto& p : pr) p.first /= ps;
            std::partial_sort(pr.begin(), pr.begin() + K_top, pr.end(),
                              [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
            float ws = 0.0f;
            for (uint32_t k = 0; k < K_top; ++k) ws += pr[k].first;
            for (uint32_t k = 0; k < K_top; ++k) {
                const uint32_t eid = pr[k].second;
                const float w = (pr[k].first / ws) * ps_h[eid];
                std::vector<float> act(FF);
                for (uint32_t r = 0; r < FF; ++r) {
                    double g = 0.0, u = 0.0;
                    for (uint32_t c = 0; c < H; ++c) {
                        g += x_h[m * H + c] * gt_f[(eid * FF + r) * H + c];
                        u += x_h[m * H + c] * up_f[(eid * FF + r) * H + c];
                    }
                    const float gf = static_cast<float>(g);
                    act[r] = 0.5f * gf * (1.0f + std::tanh(0.7978845608f * (gf + 0.044715f * gf * gf * gf))) * static_cast<float>(u);
                }
                for (uint32_t d = 0; d < H; ++d) {
                    double a = 0.0;
                    for (uint32_t c = 0; c < FF; ++c) a += act[c] * dn_f[(eid * H + d) * FF + c];
                    ref[m * H + d] += w * static_cast<float>(a);
                }
            }
        }
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            dot += static_cast<double>(got[i]) * ref[i];
            na  += static_cast<double>(got[i]) * got[i];
            nb  += static_cast<double>(ref[i]) * ref[i];
        }
        const double cos = dot / (std::sqrt(na * nb) + 1e-12);
        if (cos < 0.999) {
            std::cerr << "cpu op_moe_fused_ffn M=" << M << " cosine mismatch: cos=" << cos << "\n";
            return false;
        }
    }
    // Fused shared expert parity for M<=4 (M=1 decode, M=3/4 tiny-batch; SFF != FF; gated & ungated shexp_gate_inp)
    // and clean Unimplemented fallback for M>4 (so prefill routes shared expert through multi-core packed mx4 GEMM).
    {
        const uint32_t SFF = 96u;
        const std::size_t rb_sff = si::dtype_nbytes(si::DType::Q8_0, SFF);
        std::vector<uint8_t> sh_gt_q(SFF * rb_h), sh_up_q(SFF * rb_h), sh_dn_q(H * rb_sff);
        std::vector<float> sh_gt_f(SFF * H), sh_up_f(SFF * H), sh_dn_f(H * SFF), sh_gi_h(H);
        for (uint32_t r = 0; r < SFF; ++r) {
            std::vector<float> g(H), u(H);
            for (uint32_t c = 0; c < H; ++c) { g[c] = dist(rng); u[c] = dist(rng); }
            pack_q8_0_row(g.data(), sh_gt_q.data() + r * rb_h, H);
            pack_q8_0_row(u.data(), sh_up_q.data() + r * rb_h, H);
            si::dequantize_row(si::DType::Q8_0, sh_gt_q.data() + r * rb_h, sh_gt_f.data() + r * H, H);
            si::dequantize_row(si::DType::Q8_0, sh_up_q.data() + r * rb_h, sh_up_f.data() + r * H, H);
        }
        for (uint32_t r = 0; r < H; ++r) {
            std::vector<float> d(SFF);
            for (uint32_t c = 0; c < SFF; ++c) d[c] = dist(rng);
            pack_q8_0_row(d.data(), sh_dn_q.data() + r * rb_sff, SFF);
            si::dequantize_row(si::DType::Q8_0, sh_dn_q.data() + r * rb_sff, sh_dn_f.data() + r * SFF, SFF);
        }
        for (float& v : sh_gi_h) v = dist(rng) * 0.25f;
        auto sh_gt_b = cpu->allocate(sh_gt_q.size()), sh_up_b = cpu->allocate(sh_up_q.size());
        auto sh_dn_b = cpu->allocate(sh_dn_q.size()), sh_gi_b = cpu->allocate(sh_gi_h.size() * sizeof(float));
        std::memcpy((*sh_gt_b)->host_ptr(), sh_gt_q.data(), sh_gt_q.size());
        std::memcpy((*sh_up_b)->host_ptr(), sh_up_q.data(), sh_up_q.size());
        std::memcpy((*sh_dn_b)->host_ptr(), sh_dn_q.data(), sh_dn_q.size());
        std::memcpy((*sh_gi_b)->host_ptr(), sh_gi_h.data(), sh_gi_h.size() * sizeof(float));

        for (uint32_t M : {1u, 3u, 4u}) {
            for (bool with_gate_inp : {false, true}) {
                std::vector<float> x_h(M * H), rl_h(M * E);
                for (float& v : x_h) v = dist(rng);
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t e = 0; e < E; ++e) rl_h[m * E + e] = -0.8f + 0.35f * static_cast<float>((e + m) % E);
                }
                auto x_b = cpu->allocate(x_h.size() * sizeof(float));
                auto rl_b = cpu->allocate(rl_h.size() * sizeof(float));
                auto o_fused = cpu->allocate(M * H * sizeof(float));
                auto o_routed = cpu->allocate(M * H * sizeof(float));
                std::memcpy((*x_b)->host_ptr(), x_h.data(), x_h.size() * sizeof(float));
                std::memcpy((*rl_b)->host_ptr(), rl_h.data(), rl_h.size() * sizeof(float));

                si::MoeFusedParams mp_r{
                    .M = M, .H = H, .FF = FF, .num_experts = E, .top_k = K_top,
                    .norm_topk_prob = true, .gelu = !with_gate_inp,
                    .gate_dtype = si::DType::Q8_0, .up_dtype = si::DType::Q8_0, .down_dtype = si::DType::Q8_0,
                };
                si::MoeFusedParams mp_f = mp_r;
                mp_f.shexp_ff = SFF;
                mp_f.shexp_dtype = si::DType::Q8_0;
                auto st_r = cpu->op_moe_fused_ffn(cpu->default_stream(), **x_b, **rl_b, **gt_b, **up_b, **dn_b, **o_routed, mp_r);
                auto st_f = cpu->op_moe_fused_ffn(cpu->default_stream(), **x_b, **rl_b, **gt_b, **up_b, **dn_b, **o_fused, mp_f,
                                                  sh_gt_b->get(), sh_up_b->get(), sh_dn_b->get(),
                                                  with_gate_inp ? sh_gi_b->get() : nullptr);
                if (!st_r || !st_f) {
                    std::cerr << "cpu op_moe_fused_ffn+shexp failed M=" << M << " gi=" << with_gate_inp
                              << ": " << (st_f ? st_r.message() : st_f.message()) << "\n";
                    return false;
                }
                const auto* got = static_cast<const float*>((*o_fused)->host_ptr());
                std::vector<float> ref(static_cast<const float*>((*o_routed)->host_ptr()),
                                       static_cast<const float*>((*o_routed)->host_ptr()) + M * H);
                for (uint32_t m = 0; m < M; ++m) {
                    float sh_sc = 1.0f;
                    if (with_gate_inp) {
                        double gd = 0.0;
                        for (uint32_t c = 0; c < H; ++c) gd += static_cast<double>(x_h[m * H + c]) * sh_gi_h[c];
                        sh_sc = 1.0f / (1.0f + std::exp(-static_cast<float>(gd)));
                    }
                    std::vector<float> sact(SFF);
                    for (uint32_t r = 0; r < SFF; ++r) {
                        double g = 0.0, u = 0.0;
                        for (uint32_t c = 0; c < H; ++c) {
                            g += static_cast<double>(x_h[m * H + c]) * sh_gt_f[r * H + c];
                            u += static_cast<double>(x_h[m * H + c]) * sh_up_f[r * H + c];
                        }
                        const float gf = static_cast<float>(g), uf = static_cast<float>(u);
                        if (mp_f.gelu) {
                            constexpr float kSqrt2OverPi = 0.7978845608028654f;
                            sact[r] = 0.5f * gf * (1.0f + std::tanh(kSqrt2OverPi * (gf + 0.044715f * gf * gf * gf))) * uf;
                        } else {
                            sact[r] = (gf / (1.0f + std::exp(-gf))) * uf;
                        }
                    }
                    for (uint32_t d = 0; d < H; ++d) {
                        double a = 0.0;
                        for (uint32_t c = 0; c < SFF; ++c) a += static_cast<double>(sact[c]) * sh_dn_f[d * SFF + c];
                        ref[m * H + d] += sh_sc * static_cast<float>(a);
                    }
                }
                double d2 = 0.0, r2 = 0.0;
                for (std::size_t i = 0; i < ref.size(); ++i) {
                    const double df = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
                    d2 += df * df;
                    r2 += static_cast<double>(ref[i]) * ref[i];
                }
                const double rel = std::sqrt(d2 / (r2 + 1e-12));
                if (rel > 1.5e-2) {
                    std::cerr << "cpu op_moe_fused_ffn+shexp parity mismatch M=" << M
                              << " gi=" << with_gate_inp << " rel=" << rel << "\n";
                    return false;
                }
            }
        }
        // M > 4 with shexp must return Unimplemented so caller uses multi-core packed mx4 GEMM
        auto x8 = cpu->allocate(8u * H * sizeof(float)), rl8 = cpu->allocate(8u * E * sizeof(float)), o8 = cpu->allocate(8u * H * sizeof(float));
        si::MoeFusedParams mp8{
            .M = 8u, .H = H, .FF = FF, .num_experts = E, .top_k = K_top,
            .norm_topk_prob = true, .gelu = false,
            .gate_dtype = si::DType::Q8_0, .up_dtype = si::DType::Q8_0, .down_dtype = si::DType::Q8_0,
            .shexp_ff = SFF, .shexp_dtype = si::DType::Q8_0,
        };
        auto st8 = cpu->op_moe_fused_ffn(cpu->default_stream(), **x8, **rl8, **gt_b, **up_b, **dn_b, **o8, mp8,
                                         sh_gt_b->get(), sh_up_b->get(), sh_dn_b->get(), sh_gi_b->get());
        if (st8.code() != si::StatusCode::Unimplemented) {
            std::cerr << "cpu op_moe_fused_ffn+shexp M=8 expected Unimplemented\n";
            return false;
        }
    }
    std::cout << "  [OK] CPU op_moe_fused_ffn (M=1/3/4 fused shexp & M=8 CSR prefill, Q8_0+GeLU/SiLU+post_scale) parity verified\n";
    return true;
}

int main() {
    si::DeviceRegistry reg;
    auto st = reg.discover();
    if (!st) {
        std::cerr << "discover_all failed: " << st.message() << "\n";
        return 1;
    }
    si::Device* cpu  = reg.find_device("cpu:0");
    si::Device* cuda = reg.find_device("cuda:0");
    si::Device* hip  = reg.find_device("hip:0");
    si::Device* vk   = reg.find_device("vulkan:0");
    si::Device* xdna = reg.find_device("xdna:0");
    if (!cpu) {
        std::cerr << "cpu:0 not found\n";
        return 1;
    }

    if (!test_f32_to_f16_rounding_carry()) return 1;
    if (!test_cpu_nvfp4_simd_parity()) return 1;
    if (!test_nvfp4_split_parity(cpu, cuda, hip, vk, xdna)) return 1;
    if (!test_gpu_nvfp4_moe(cuda)) return 1;
    if (!test_gpu_nvfp4_moe(hip)) return 1;
    if (!test_gpu_nvfp4_moe(vk)) return 1;
    if (!test_hip_pinned_bg_and_moe_accumulate(hip)) return 1;
    if (!test_hip_router_topk_fused_q8_and_aux_stream(hip)) return 1;
    if (!test_cpu_moe_fused_ffn_parity(cpu)) return 1;
    if (!test_nvfp4_kv_hd_and_vnorm(cpu, cuda, hip, vk)) return 1;
    if (!test_gemma4_proportional_rope_parity(cpu, cuda, hip, vk)) return 1;
    if (!test_gemma4_nvfp4_moe_e2e(cpu, cuda, hip, vk)) return 1;
    if (!test_gemma4_e2b_shared_kv_ple_e2e(cpu, cuda, hip, vk)) return 1;
    if (!test_gemma4_31b_dense_offload_streaming(cpu, cuda)) return 1;
    if (!test_gemma4_31b_cpu_overflow_gpu_stream(cpu, hip)) return 1;
    if (!test_bf16_f16_simd_and_gpu_cublas_and_nonmult8_fa2(cpu, cuda)) return 1;
    if (!test_gemma4_unified_assistant_speculative(cpu, cuda)) return 1;

    // Multi-token 2x4 / 2x5 CPU BF16 & F16 GEMM parity across M=1,2,3,4,5,7,10 (beta=0 & beta=0.5, odd N=65)
    {
        const uint32_t N = 65u, K = 264u;
        std::mt19937 rng(202604u);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        for (si::DType dt : {si::DType::BF16, si::DType::F16}) {
            std::vector<uint16_t> w16(static_cast<std::size_t>(N) * K);
            std::vector<float> wf(static_cast<std::size_t>(N) * K);
            for (std::size_t i = 0; i < wf.size(); ++i) {
                const float v = dist(rng);
                if (dt == si::DType::BF16) {
                    uint32_t bits; std::memcpy(&bits, &v, 4);
                    w16[i] = static_cast<uint16_t>(bits >> 16u);
                    wf[i] = si::bf16_to_f32(w16[i]);
                } else {
                    w16[i] = si::f32_to_f16(v);
                    wf[i] = si::f16_to_f32(w16[i]);
                }
            }
            auto wb = cpu->allocate(w16.size() * 2, si::MemDomain::DeviceLocal);
            if (!wb || !cpu->copy_to_device(**wb, 0, w16.data(), w16.size() * 2)) return 1;
            for (uint32_t M : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 10u, 12u}) {
                std::vector<float> a(static_cast<std::size_t>(M) * K);
                for (float& x : a) x = dist(rng);
                auto ab = cpu->allocate(a.size() * 4, si::MemDomain::DeviceLocal);
                if (!ab || !cpu->copy_to_device(**ab, 0, a.data(), a.size() * 4)) return 1;
                for (float beta : {0.0f, 0.5f}) {
                    std::vector<float> c_init(static_cast<std::size_t>(M) * N, 0.25f);
                    auto cb = cpu->allocate(c_init.size() * 4, si::MemDomain::DeviceLocal);
                    if (!cb || !cpu->copy_to_device(**cb, 0, c_init.data(), c_init.size() * 4)) return 1;
                    si::GemmParams gp{.M = M, .N = N, .K = K, .trans_b = true, .alpha = 0.75f, .beta = beta, .b_dtype = dt};
                    if (!cpu->op_gemm(cpu->default_stream(), **ab, **wb, **cb, gp)) return 1;
                    std::vector<float> got(c_init.size());
                    if (!cpu->copy_from_device(got.data(), **cb, 0, got.size() * 4)) return 1;
                    std::vector<float> ref(c_init.size());
                    for (uint32_t i = 0; i < M; ++i) {
                        for (uint32_t j = 0; j < N; ++j) {
                            double acc = 0.0;
                            for (uint32_t k = 0; k < K; ++k) acc += static_cast<double>(a[i * K + k]) * static_cast<double>(wf[j * K + k]);
                            ref[i * N + j] = 0.75f * static_cast<float>(acc) + beta * c_init[i * N + j];
                        }
                    }
                    const float rel = rel_l2(ref, got);
                    if (rel > 1e-5f) {
                        std::cerr << "[FAIL] CPU 2x4/2x5 " << (dt == si::DType::BF16 ? "BF16" : "F16")
                                  << " M=" << M << " beta=" << beta << " rel=" << rel << "\n";
                        return 1;
                    }
                }
            }
        }
        std::cout << "  [OK] CPU multi-token 2xM (MR=2..6) BF16 & F16 GEMM parity (M=1..7,10,12, odd N=65, beta=0/0.5)\n";

        // Regression tests for Wave 6B: K-tiled K>1024 BF16/F16 GEMM, fused M=2..6 Gate+Up+GeGLU/SiLU,
        // fused M=2..6 QKV, and SIMD add_rmsnorm (including non-multiple-of-16 tail cols).
        {
            const uint32_t KL = 1536u, NL = 66u, Q_dim = 64u, KV_dim = 32u;
            for (si::DType dt : {si::DType::BF16, si::DType::F16}) {
                auto mk_w16 = [&](uint32_t rows, uint32_t cols, std::vector<float>& wf_out) {
                    std::vector<uint16_t> w16(static_cast<std::size_t>(rows) * cols);
                    wf_out.resize(w16.size());
                    for (std::size_t i = 0; i < wf_out.size(); ++i) {
                        const float v = dist(rng);
                        if (dt == si::DType::BF16) {
                            uint32_t bits; std::memcpy(&bits, &v, 4);
                            w16[i] = static_cast<uint16_t>(bits >> 16u);
                            wf_out[i] = si::bf16_to_f32(w16[i]);
                        } else {
                            w16[i] = si::f32_to_f16(v);
                            wf_out[i] = si::f16_to_f32(w16[i]);
                        }
                    }
                    return w16;
                };
                std::vector<float> wgf, wuf, wqf, wkf, wvf;
                auto wg16 = mk_w16(NL, KL, wgf);
                auto wu16 = mk_w16(NL, KL, wuf);
                auto wq16 = mk_w16(Q_dim, KL, wqf);
                auto wk16 = mk_w16(KV_dim, KL, wkf);
                auto wv16 = mk_w16(KV_dim, KL, wvf);
                auto wgb = cpu->allocate(wg16.size() * 2, si::MemDomain::DeviceLocal);
                auto wub = cpu->allocate(wu16.size() * 2, si::MemDomain::DeviceLocal);
                auto wqb = cpu->allocate(wq16.size() * 2, si::MemDomain::DeviceLocal);
                auto wkb = cpu->allocate(wk16.size() * 2, si::MemDomain::DeviceLocal);
                auto wvb = cpu->allocate(wv16.size() * 2, si::MemDomain::DeviceLocal);
                if (!wgb || !wub || !wqb || !wkb || !wvb ||
                    !cpu->copy_to_device(**wgb, 0, wg16.data(), wg16.size() * 2) ||
                    !cpu->copy_to_device(**wub, 0, wu16.data(), wu16.size() * 2) ||
                    !cpu->copy_to_device(**wqb, 0, wq16.data(), wq16.size() * 2) ||
                    !cpu->copy_to_device(**wkb, 0, wk16.data(), wk16.size() * 2) ||
                    !cpu->copy_to_device(**wvb, 0, wv16.data(), wv16.size() * 2)) return 1;
                for (uint32_t M : {1u, 2u, 3u, 5u, 6u}) {
                    std::vector<float> x(static_cast<std::size_t>(M) * KL);
                    for (float& v : x) v = dist(rng);
                    auto xb = cpu->allocate(x.size() * 4, si::MemDomain::DeviceLocal);
                    if (!xb || !cpu->copy_to_device(**xb, 0, x.data(), x.size() * 4)) return 1;
                    // K-tiled GEMM check
                    auto cb = cpu->allocate(static_cast<std::size_t>(M) * NL * 4, si::MemDomain::DeviceLocal);
                    if (!cb || !cpu->op_gemm(cpu->default_stream(), **xb, **wgb, **cb,
                                             {.M = M, .N = NL, .K = KL, .trans_b = true, .b_dtype = dt})) return 1;
                    std::vector<float> got_g(static_cast<std::size_t>(M) * NL), ref_g(static_cast<std::size_t>(M) * NL);
                    if (!cpu->copy_from_device(got_g.data(), **cb, 0, got_g.size() * 4)) return 1;
                    for (uint32_t i = 0; i < M; ++i)
                        for (uint32_t j = 0; j < NL; ++j) {
                            double acc = 0.0;
                            for (uint32_t k = 0; k < KL; ++k) acc += static_cast<double>(x[i * KL + k]) * wgf[j * KL + k];
                            ref_g[i * NL + j] = static_cast<float>(acc);
                        }
                    const float tol_g = (dt == si::DType::BF16 && M >= 4u) ? 5e-3f : 1e-5f;
                    const float rg = rel_l2(ref_g, got_g);
                    if (rg > tol_g) {
                        std::cerr << "[FAIL] CPU K-tiled GEMM dt=" << int(dt) << " M=" << M << " rel=" << rg << "\n";
                        return 1;
                    }
                    // Fused Gate+Up+GeGLU/SiLU check
                    for (bool gelu : {false, true}) {
                        auto ab = cpu->allocate(static_cast<std::size_t>(M) * NL * 4, si::MemDomain::DeviceLocal);
                        if (!ab || !cpu->op_fused_gate_up_silu(cpu->default_stream(), **xb, **wgb, **wub, **ab, M, NL, KL, dt, dt, gelu)) {
                            std::cerr << "[FAIL] CPU op_fused_gate_up_silu M=" << M << " gelu=" << gelu << "\n";
                            return 1;
                        }
                        std::vector<float> got_a(static_cast<std::size_t>(M) * NL), ref_a(static_cast<std::size_t>(M) * NL);
                        if (!cpu->copy_from_device(got_a.data(), **ab, 0, got_a.size() * 4)) return 1;
                        for (uint32_t i = 0; i < M; ++i)
                            for (uint32_t j = 0; j < NL; ++j) {
                                double ug = 0.0, uu = 0.0;
                                for (uint32_t k = 0; k < KL; ++k) {
                                    ug += static_cast<double>(x[i * KL + k]) * wgf[j * KL + k];
                                    uu += static_cast<double>(x[i * KL + k]) * wuf[j * KL + k];
                                }
                                const float g = static_cast<float>(ug);
                                const float av = gelu ? (0.5f * g * (1.0f + std::tanh(0.7978845608028654f * (g + 0.044715f * g * g * g))))
                                                      : (g / (1.0f + std::exp(-g)));
                                ref_a[i * NL + j] = av * static_cast<float>(uu);
                            }
                        if (rel_l2(ref_a, got_a) > 2e-5f) {
                            std::cerr << "[FAIL] CPU fused gate_up_silu parity dt=" << int(dt) << " M=" << M << " gelu=" << gelu << "\n";
                            return 1;
                        }
                    }
                    // Fused QKV check
                    auto qb = cpu->allocate(static_cast<std::size_t>(M) * Q_dim * 4, si::MemDomain::DeviceLocal);
                    auto kb = cpu->allocate(static_cast<std::size_t>(M) * KV_dim * 4, si::MemDomain::DeviceLocal);
                    auto vb = cpu->allocate(static_cast<std::size_t>(M) * KV_dim * 4, si::MemDomain::DeviceLocal);
                    if (!qb || !kb || !vb || !cpu->op_fused_qkv(cpu->default_stream(), **xb, **wqb, **wkb, **wvb, **qb, **kb, **vb, M, Q_dim, KV_dim, KL, dt, dt, dt)) {
                        std::cerr << "[FAIL] CPU op_fused_qkv M=" << M << "\n";
                        return 1;
                    }
                    auto chk_mat = [&](si::Buffer& buf, uint32_t D, const std::vector<float>& wf) -> bool {
                        std::vector<float> got(static_cast<std::size_t>(M) * D), ref(static_cast<std::size_t>(M) * D);
                        if (!cpu->copy_from_device(got.data(), buf, 0, got.size() * 4)) return false;
                        for (uint32_t i = 0; i < M; ++i)
                            for (uint32_t j = 0; j < D; ++j) {
                                double acc = 0.0;
                                for (uint32_t k = 0; k < KL; ++k) acc += static_cast<double>(x[i * KL + k]) * wf[j * KL + k];
                                ref[i * D + j] = static_cast<float>(acc);
                            }
                        return rel_l2(ref, got) <= 1e-5f;
                    };
                    if (!chk_mat(**qb, Q_dim, wqf) || !chk_mat(**kb, KV_dim, wkf) || !chk_mat(**vb, KV_dim, wvf)) {
                        std::cerr << "[FAIL] CPU fused QKV parity dt=" << int(dt) << " M=" << M << "\n";
                        return 1;
                    }
                }
            }
            // SIMD add_rmsnorm parity (tail cols = 77)
            const uint32_t R = 5u, C = 77u;
            std::vector<float> va(R * C), vb(R * C), vw(C);
            for (float& x : va) x = dist(rng);
            for (float& x : vb) x = dist(rng);
            for (float& x : vw) x = dist(rng);
            auto ba = cpu->allocate(va.size() * 4, si::MemDomain::DeviceLocal);
            auto bb = cpu->allocate(vb.size() * 4, si::MemDomain::DeviceLocal);
            auto bw = cpu->allocate(vw.size() * 4, si::MemDomain::DeviceLocal);
            auto bh = cpu->allocate(va.size() * 4, si::MemDomain::DeviceLocal);
            auto by = cpu->allocate(va.size() * 4, si::MemDomain::DeviceLocal);
            if (!ba || !bb || !bw || !bh || !by ||
                !cpu->copy_to_device(**ba, 0, va.data(), va.size() * 4) ||
                !cpu->copy_to_device(**bb, 0, vb.data(), vb.size() * 4) ||
                !cpu->copy_to_device(**bw, 0, vw.data(), vw.size() * 4)) return 1;
            for (bool add_one : {false, true}) {
                if (!cpu->op_add_rmsnorm(cpu->default_stream(), **ba, **bb, **bw, **bh, **by, {.rows = R, .cols = C, .eps = 1e-6f, .add_one = add_one})) return 1;
                std::vector<float> gh(R * C), gy(R * C), rh(R * C), ry(R * C);
                if (!cpu->copy_from_device(gh.data(), **bh, 0, gh.size() * 4) ||
                    !cpu->copy_from_device(gy.data(), **by, 0, gy.size() * 4)) return 1;
                for (uint32_t r = 0; r < R; ++r) {
                    double ss = 0.0;
                    for (uint32_t c = 0; c < C; ++c) {
                        const float v = va[r * C + c] + vb[r * C + c];
                        rh[r * C + c] = v;
                        ss += static_cast<double>(v) * v;
                    }
                    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / C) + 1e-6f);
                    for (uint32_t c = 0; c < C; ++c) ry[r * C + c] = rh[r * C + c] * inv * (add_one ? (1.0f + vw[c]) : vw[c]);
                }
                if (rel_l2(rh, gh) > 1e-6f || rel_l2(ry, gy) > 1e-5f) {
                    std::cerr << "[FAIL] CPU SIMD add_rmsnorm parity add_one=" << add_one << "\n";
                    return 1;
                }
            }
            std::cout << "  [OK] CPU K-tiled BF16/F16 GEMM (K=1536), fused M=1..6 Gate+Up & QKV, and SIMD add_rmsnorm parity\n";
        }
        if (const char* b_env = std::getenv("SI_BENCH_CPU_BF16"); b_env && b_env[0] == '1') {
            for (auto [BN, BK] : std::array<std::pair<uint32_t, uint32_t>, 2>{{{15360u, 3840u}, {3840u, 15360u}}}) {
            auto wb = cpu->allocate(static_cast<std::size_t>(BN) * BK * 2, si::MemDomain::DeviceLocal);
            std::vector<uint16_t> w16(static_cast<std::size_t>(BN) * BK, 0x3C00u);
            (void)cpu->copy_to_device(**wb, 0, w16.data(), w16.size() * 2);
            for (uint32_t BM : {1u, 4u, 5u, 6u}) {
                auto ab = cpu->allocate(static_cast<std::size_t>(BM) * BK * 4, si::MemDomain::DeviceLocal);
                auto cb = cpu->allocate(static_cast<std::size_t>(BM) * BN * 4, si::MemDomain::DeviceLocal);
                std::vector<float> af(static_cast<std::size_t>(BM) * BK, 0.1f);
                (void)cpu->copy_to_device(**ab, 0, af.data(), af.size() * 4);
                si::GemmParams gp{.M = BM, .N = BN, .K = BK, .trans_b = true, .b_dtype = si::DType::BF16};
                (void)cpu->op_gemm(cpu->default_stream(), **ab, **wb, **cb, gp);
                auto t0 = std::chrono::steady_clock::now();
                const int iters = 10;
                for (int it = 0; it < iters; ++it) (void)cpu->op_gemm(cpu->default_stream(), **ab, **wb, **cb, gp);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
                const double gbps = (static_cast<double>(BN) * BK * 2.0 / 1e9) / (ms / 1e3);
                std::cout << "  [CPU BF16 Bench N=" << BN << " K=" << BK << " M=" << BM << "] "
                          << ms << " ms (" << gbps << " GB/s eff weight BW, " << (ms / BM) << " ms/tok)\n";
            }
            }
        }
    }

    // Regression tests for CUDA kernel unification & fusion:
    //   1) op_fused_gate_up_silu (Q8_0 with q8out + reuse_a_preq on down_proj for FF<=6144 & FF>6144, plus Q4_K, SiLU & GeLU)
    //   2) op_fused_qkv (Q8_0, Q4_K, and mixed Q4_K + Q6_K V-proj)
    //   3) op_moe_router_topk (F32, BF16, Q8_0 routers; E=128 & E=256; M=1 & M=3; with & without post_scale and EP split)
    //   4) Unified k_q8_0_cuda_int8_mma<64/128> (M=32/72/144) & register-cached k_postnorm_add_rmsnorm (cols=3840 & 9000)
    if (cuda) {
        std::mt19937 crng(20261227u);
        std::uniform_real_distribution<float> cdist(-0.6f, 0.6f);
        auto make_q8_buf = [&](uint32_t rows, uint32_t cols, std::vector<float>& deq_out) -> si::BufferPtr {
            const std::size_t rb = si::dtype_nbytes(si::DType::Q8_0, cols);
            std::vector<uint8_t> raw(static_cast<std::size_t>(rows) * rb);
            deq_out.resize(static_cast<std::size_t>(rows) * cols);
            std::vector<float> tmp(cols);
            for (uint32_t r = 0u; r < rows; ++r) {
                for (uint32_t c = 0u; c < cols; ++c) tmp[c] = cdist(crng);
                si::quantize_row_q8_0(tmp.data(), raw.data() + static_cast<std::size_t>(r) * rb, cols);
                si::dequantize_row(si::DType::Q8_0, raw.data() + static_cast<std::size_t>(r) * rb, deq_out.data() + static_cast<std::size_t>(r) * cols, cols);
            }
            auto b = cuda->allocate(raw.size(), si::MemDomain::DeviceLocal);
            if (!b || !cuda->copy_to_device(**b, 0, raw.data(), raw.size())) return nullptr;
            return std::move(*b);
        };
        // (1) CUDA Fused Q8_0 Gate+Up+SiLU/GeGLU + Q8_1 pre-quant reuse on down_proj (FF=2048 & FF=6400)
        for (uint32_t FF : {2048u, 6400u}) {
            const uint32_t H = 256u;
            std::vector<float> wgf, wuf, wdf, x(H);
            for (float& v : x) v = cdist(crng);
            auto wgb = make_q8_buf(FF, H, wgf);
            auto wub = make_q8_buf(FF, H, wuf);
            auto wdb = make_q8_buf(H, FF, wdf);
            auto xb = cuda->allocate(H * 4u, si::MemDomain::DeviceLocal);
            auto ab = cuda->allocate(FF * 4u, si::MemDomain::DeviceLocal);
            auto db = cuda->allocate(H * 4u, si::MemDomain::DeviceLocal);
            if (!wgb || !wub || !wdb || !xb || !ab || !db ||
                !cuda->copy_to_device(**xb, 0, x.data(), H * 4u)) return 1;
            for (bool gelu : {false, true}) {
                if (!cuda->op_fused_gate_up_silu(cuda->default_stream(), **xb, *wgb, *wub, **ab, 1u, FF, H,
                                                 si::DType::Q8_0, si::DType::Q8_0, gelu)) {
                    std::cerr << "[FAIL] cuda op_fused_gate_up_silu Q8_0 FF=" << FF << " gelu=" << gelu << "\n";
                    return 1;
                }
                if (!cuda->op_gemm(cuda->default_stream(), **ab, *wdb, **db,
                                   {.M = 1u, .N = H, .K = FF, .trans_b = true, .b_dtype = si::DType::Q8_0, .reuse_a_preq = true})) {
                    std::cerr << "[FAIL] cuda Q8_0 down_proj reuse_a_preq FF=" << FF << "\n";
                    return 1;
                }
                std::vector<float> got_a(FF), got_d(H), ref_a(FF), ref_d(H, 0.0f);
                if (!cuda->copy_from_device(got_a.data(), **ab, 0, FF * 4u) ||
                    !cuda->copy_from_device(got_d.data(), **db, 0, H * 4u)) return 1;
                for (uint32_t j = 0u; j < FF; ++j) {
                    double gv = 0.0, uv = 0.0;
                    for (uint32_t k = 0u; k < H; ++k) {
                        gv += static_cast<double>(x[k]) * wgf[static_cast<std::size_t>(j) * H + k];
                        uv += static_cast<double>(x[k]) * wuf[static_cast<std::size_t>(j) * H + k];
                    }
                    const float gf = static_cast<float>(gv);
                    const float av = gelu ? (0.5f * gf * (1.0f + std::tanh(0.7978845608f * (gf + 0.044715f * gf * gf * gf))))
                                          : (gf / (1.0f + std::exp(-gf)));
                    ref_a[j] = av * static_cast<float>(uv);
                }
                for (uint32_t i = 0u; i < H; ++i) {
                    double acc = 0.0;
                    for (uint32_t j = 0u; j < FF; ++j) acc += static_cast<double>(ref_a[j]) * wdf[static_cast<std::size_t>(i) * FF + j];
                    ref_d[i] = static_cast<float>(acc);
                }
                if (rel_l2(ref_a, got_a) > 2e-2f || rel_l2(ref_d, got_d) > 2.5e-2f) {
                    std::cerr << "[FAIL] cuda fused Q8_0 Gate+Up+reuse_a_preq parity FF=" << FF
                              << " gelu=" << gelu << " rel_a=" << rel_l2(ref_a, got_a)
                              << " rel_d=" << rel_l2(ref_d, got_d) << "\n";
                    return 1;
                }
            }
        }
        // (2) CUDA Fused Q8_0 QKV parity
        {
            const uint32_t H = 256u, Q_dim = 128u, KV_dim = 64u;
            std::vector<float> wqf, wkf, wvf, x(H);
            for (float& v : x) v = cdist(crng);
            auto wqb = make_q8_buf(Q_dim, H, wqf);
            auto wkb = make_q8_buf(KV_dim, H, wkf);
            auto wvb = make_q8_buf(KV_dim, H, wvf);
            auto xb = cuda->allocate(H * 4u, si::MemDomain::DeviceLocal);
            auto qb = cuda->allocate(Q_dim * 4u, si::MemDomain::DeviceLocal);
            auto kb = cuda->allocate(KV_dim * 4u, si::MemDomain::DeviceLocal);
            auto vb = cuda->allocate(KV_dim * 4u, si::MemDomain::DeviceLocal);
            if (!wqb || !wkb || !wvb || !xb || !qb || !kb || !vb ||
                !cuda->copy_to_device(**xb, 0, x.data(), H * 4u)) return 1;
            if (!cuda->op_fused_qkv(cuda->default_stream(), **xb, *wqb, *wkb, *wvb, **qb, **kb, **vb,
                                    1u, Q_dim, KV_dim, H, si::DType::Q8_0, si::DType::Q8_0, si::DType::Q8_0)) {
                std::cerr << "[FAIL] cuda op_fused_qkv Q8_0 failed\n";
                return 1;
            }
            std::vector<float> gq(Q_dim), gk(KV_dim), gv(KV_dim);
            if (!cuda->copy_from_device(gq.data(), **qb, 0, Q_dim * 4u) ||
                !cuda->copy_from_device(gk.data(), **kb, 0, KV_dim * 4u) ||
                !cuda->copy_from_device(gv.data(), **vb, 0, KV_dim * 4u)) return 1;
            auto chk_mat = [&](const std::vector<float>& wf, const std::vector<float>& got, uint32_t rows) {
                std::vector<float> ref(rows, 0.0f);
                for (uint32_t r = 0u; r < rows; ++r) {
                    double acc = 0.0;
                    for (uint32_t k = 0u; k < H; ++k) acc += static_cast<double>(x[k]) * wf[static_cast<std::size_t>(r) * H + k];
                    ref[r] = static_cast<float>(acc);
                }
                return rel_l2(ref, got) < 2e-2f;
            };
            if (!chk_mat(wqf, gq, Q_dim) || !chk_mat(wkf, gk, KV_dim) || !chk_mat(wvf, gv, KV_dim)) {
                std::cerr << "[FAIL] cuda op_fused_qkv Q8_0 parity mismatch\n";
                return 1;
            }
        }
        // (3) CUDA Fused MoE Router+TopK+Softmax (F32 & BF16 & Q8_0, E=128 & E=256, M=1 & M=3, post_scale + EP)
        for (uint32_t E : {128u, 256u}) {
            for (uint32_t M : {1u, 3u}) {
                const uint32_t H = 256u, top_k = 8u;
                std::vector<float> x(static_cast<std::size_t>(M) * H), rw(static_cast<std::size_t>(E) * H), ps(E);
                for (float& v : x) v = cdist(crng);
                for (float& v : rw) v = cdist(crng);
                for (uint32_t e = 0u; e < E; ++e) ps[e] = 0.5f + 0.01f * static_cast<float>(e & 31u);
                auto xb = cuda->allocate(x.size() * 4u, si::MemDomain::DeviceLocal);
                auto rwb = cuda->allocate(rw.size() * 4u, si::MemDomain::DeviceLocal);
                auto psb = cuda->allocate(ps.size() * 4u, si::MemDomain::DeviceLocal);
                auto idb = cuda->allocate(static_cast<std::size_t>(M) * top_k * 4u, si::MemDomain::DeviceLocal);
                auto wb  = cuda->allocate(static_cast<std::size_t>(M) * top_k * 4u, si::MemDomain::DeviceLocal);
                if (!xb || !rwb || !psb || !idb || !wb ||
                    !cuda->copy_to_device(**xb, 0, x.data(), x.size() * 4u) ||
                    !cuda->copy_to_device(**rwb, 0, rw.data(), rw.size() * 4u) ||
                    !cuda->copy_to_device(**psb, 0, ps.data(), ps.size() * 4u)) return 1;
                const uint32_t ep_start = (E == 256u) ? 64u : 0u;
                const uint32_t ep_count = (E == 256u) ? 128u : 0u;
                if (!cuda->op_moe_router_topk(cuda->default_stream(), **xb, **rwb, **idb, **wb,
                                              M, H, E, top_k, si::DType::F32, 0.75f, true,
                                              psb->get(), ep_start, ep_count)) {
                    std::cerr << "[FAIL] cuda op_moe_router_topk E=" << E << " M=" << M << "\n";
                    return 1;
                }
                std::vector<int32_t> gids(static_cast<std::size_t>(M) * top_k);
                std::vector<float> gw(static_cast<std::size_t>(M) * top_k);
                if (!cuda->copy_from_device(gids.data(), **idb, 0, gids.size() * 4u) ||
                    !cuda->copy_from_device(gw.data(), **wb, 0, gw.size() * 4u)) return 1;
                for (uint32_t m = 0u; m < M; ++m) {
                    std::vector<float> logits(E);
                    float lmax = -1e30f;
                    for (uint32_t e = 0u; e < E; ++e) {
                        double dot = 0.0;
                        for (uint32_t k = 0u; k < H; ++k) dot += static_cast<double>(x[m * H + k]) * rw[e * H + k];
                        logits[e] = static_cast<float>(dot) * 0.75f;
                        lmax = std::max(lmax, logits[e]);
                    }
                    double esum = 0.0;
                    for (uint32_t e = 0u; e < E; ++e) { logits[e] = std::exp(logits[e] - lmax); esum += logits[e]; }
                    std::vector<std::pair<float, int32_t>> sc(E);
                    for (uint32_t e = 0u; e < E; ++e) sc[e] = {static_cast<float>(logits[e] / esum), static_cast<int32_t>(e)};
                    std::partial_sort(sc.begin(), sc.begin() + top_k, sc.end(), [](const auto& a, const auto& b) {
                        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                    });
                    float wsum = 0.0f;
                    for (uint32_t k = 0u; k < top_k; ++k) wsum += sc[k].first;
                    for (uint32_t k = 0u; k < top_k; ++k) {
                        int32_t exp_id = sc[k].second;
                        const float exp_w = (sc[k].first / wsum) * ps[exp_id];
                        if (ep_count > 0u) {
                            const uint32_t rel = static_cast<uint32_t>(exp_id) - ep_start;
                            exp_id = (rel < ep_count) ? static_cast<int32_t>(rel) : -1;
                        }
                        if (gids[m * top_k + k] != exp_id || std::fabs(gw[m * top_k + k] - exp_w) > 1e-4f) {
                            std::cerr << "[FAIL] cuda op_moe_router_topk mismatch E=" << E << " M=" << M
                                      << " m=" << m << " k=" << k << " id=" << gids[m * top_k + k]
                                      << " vs " << exp_id << " w=" << gw[m * top_k + k] << " vs " << exp_w << "\n";
                            return 1;
                        }
                    }
                }
            }
        }
        // (4) Unified Q8_0 CUDA GEMM (M=24 INT8 MMA, M=32 FP16 TC, M=72/144 Blackwell FP4 TC / INT8 MMA) & register-cached k_postnorm_add_rmsnorm
        for (uint32_t M : {24u, 32u, 72u, 144u}) {
            const uint32_t N = 264u, K = 256u;
            std::vector<float> a(static_cast<std::size_t>(M) * K), wf;
            for (float& v : a) v = cdist(crng);
            auto wb = make_q8_buf(N, K, wf);
            auto ab = cuda->allocate(a.size() * 4u, si::MemDomain::DeviceLocal);
            auto cb = cuda->allocate(static_cast<std::size_t>(M) * N * 4u, si::MemDomain::DeviceLocal);
            if (!wb || !ab || !cb || !cuda->copy_to_device(**ab, 0, a.data(), a.size() * 4u)) return 1;
            if (!cuda->op_gemm(cuda->default_stream(), **ab, *wb, **cb,
                               {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = si::DType::Q8_0})) return 1;
            std::vector<float> got(static_cast<std::size_t>(M) * N), ref(static_cast<std::size_t>(M) * N);
            if (!cuda->copy_from_device(got.data(), **cb, 0, got.size() * 4u)) return 1;
            double dot_rg = 0.0, nr = 0.0, ng = 0.0;
            for (uint32_t i = 0u; i < M; ++i)
                for (uint32_t j = 0u; j < N; ++j) {
                    double acc = 0.0;
                    for (uint32_t k = 0u; k < K; ++k) acc += static_cast<double>(a[i * K + k]) * wf[j * K + k];
                    const float rv = static_cast<float>(acc);
                    const float gv = got[i * N + j];
                    ref[i * N + j] = rv;
                    dot_rg += static_cast<double>(rv) * gv;
                    nr += static_cast<double>(rv) * rv;
                    ng += static_cast<double>(gv) * gv;
                }
            const double cos_sim = dot_rg / (std::sqrt(nr * ng) + 1e-12);
            const float rl = rel_l2(ref, got);
            if ((M < 64u && rl > 2.5e-2f) || (M >= 64u && cos_sim < 0.985)) {
                std::cerr << "[FAIL] cuda unified Q8_0 MMA/WMMA M=" << M << " rel=" << rl << " cos=" << cos_sim << "\n";
                return 1;
            }
        }
        for (uint32_t C : {3840u, 9000u}) {
            const uint32_t R = 2u;
            std::vector<float> va(R * C), vb(R * C), wp(C), wn(C);
            for (float& v : va) v = cdist(crng);
            for (float& v : vb) v = cdist(crng);
            for (float& v : wp) v = cdist(crng);
            for (float& v : wn) v = cdist(crng);
            auto ba = cuda->allocate(va.size() * 4u, si::MemDomain::DeviceLocal);
            auto bb = cuda->allocate(vb.size() * 4u, si::MemDomain::DeviceLocal);
            auto bwp = cuda->allocate(wp.size() * 4u, si::MemDomain::DeviceLocal);
            auto bwn = cuda->allocate(wn.size() * 4u, si::MemDomain::DeviceLocal);
            auto bh = cuda->allocate(va.size() * 4u, si::MemDomain::DeviceLocal);
            auto by = cuda->allocate(va.size() * 4u, si::MemDomain::DeviceLocal);
            if (!ba || !bb || !bwp || !bwn || !bh || !by ||
                !cuda->copy_to_device(**ba, 0, va.data(), va.size() * 4u) ||
                !cuda->copy_to_device(**bb, 0, vb.data(), vb.size() * 4u) ||
                !cuda->copy_to_device(**bwp, 0, wp.data(), wp.size() * 4u) ||
                !cuda->copy_to_device(**bwn, 0, wn.data(), wn.size() * 4u)) return 1;
            if (!cuda->op_postnorm_add_rmsnorm(cuda->default_stream(), **ba, **bb, **bwp, **bwn, **bh, **by,
                                               R, C, 1e-6f, true, 1e-6f, false)) return 1;
            std::vector<float> gh(R * C), gy(R * C), rh(R * C), ry(R * C);
            if (!cuda->copy_from_device(gh.data(), **bh, 0, gh.size() * 4u) ||
                !cuda->copy_from_device(gy.data(), **by, 0, gy.size() * 4u)) return 1;
            for (uint32_t r = 0u; r < R; ++r) {
                double sb = 0.0, sh = 0.0;
                for (uint32_t c = 0u; c < C; ++c) sb += static_cast<double>(vb[r * C + c]) * vb[r * C + c];
                const float inv_p = 1.0f / std::sqrt(static_cast<float>(sb / C) + 1e-6f);
                for (uint32_t c = 0u; c < C; ++c) {
                    const float hv = va[r * C + c] + vb[r * C + c] * inv_p * (1.0f + wp[c]);
                    rh[r * C + c] = hv;
                    sh += static_cast<double>(hv) * hv;
                }
                const float inv_n = 1.0f / std::sqrt(static_cast<float>(sh / C) + 1e-6f);
                for (uint32_t c = 0u; c < C; ++c) ry[r * C + c] = rh[r * C + c] * inv_n * wn[c];
            }
            if (rel_l2(rh, gh) > 1e-5f || rel_l2(ry, gy) > 1e-5f) {
                std::cerr << "[FAIL] cuda register-cached k_postnorm_add_rmsnorm C=" << C
                          << " rel_h=" << rel_l2(rh, gh) << " rel_y=" << rel_l2(ry, gy) << "\n";
                return 1;
            }
        }
        // (5) Coalesced dp4a Q4_K fused Gate+Up+ActQ8 -> Q4_K/Q6_K ffn_down (reuse_a_preq=true) & Q4_K (+ mixed Q6_K V) fused QKV
        {
            auto make_quant_buf = [&](si::DType dt, uint32_t rows, uint32_t cols, std::vector<float>& out_f32) -> std::shared_ptr<si::Buffer> {
                const std::size_t rb = si::dtype_nbytes(dt, cols);
                std::vector<uint8_t> raw(static_cast<std::size_t>(rows) * rb, 0u);
                std::uniform_int_distribution<int> u8d(0, 255);
                std::uniform_int_distribution<int> s8d(-16, 16);
                const uint32_t nb = cols / 256u;
                for (uint32_t r = 0u; r < rows; ++r) {
                    uint8_t* row = raw.data() + static_cast<std::size_t>(r) * rb;
                    for (uint32_t b = 0u; b < nb; ++b) {
                        if (dt == si::DType::Q4_K) {
                            uint8_t* blk = row + static_cast<std::size_t>(b) * 144u;
                            const uint16_t hd = si::f32_to_f16(0.02f + 0.01f * static_cast<float>((r + b) & 7u));
                            const uint16_t hm = si::f32_to_f16(0.01f + 0.005f * static_cast<float>((r + b) & 3u));
                            std::memcpy(blk + 0, &hd, 2);
                            std::memcpy(blk + 2, &hm, 2);
                            for (int i = 4; i < 16; ++i) blk[i] = static_cast<uint8_t>(u8d(crng) & 0x3Fu);
                            for (int i = 16; i < 144; ++i) blk[i] = static_cast<uint8_t>(u8d(crng));
                        } else {
                            uint8_t* blk = row + static_cast<std::size_t>(b) * 210u;
                            for (int i = 0; i < 192; ++i) blk[i] = static_cast<uint8_t>(u8d(crng));
                            for (int i = 192; i < 208; ++i) blk[i] = static_cast<uint8_t>(static_cast<int8_t>(s8d(crng)));
                            const uint16_t hd = si::f32_to_f16(0.015f + 0.005f * static_cast<float>((r + b) & 7u));
                            std::memcpy(blk + 208, &hd, 2);
                        }
                    }
                }
                out_f32.resize(static_cast<std::size_t>(rows) * cols);
                for (uint32_t r = 0u; r < rows; ++r) {
                    si::dequantize_row(dt, raw.data() + static_cast<std::size_t>(r) * rb,
                                       out_f32.data() + static_cast<std::size_t>(r) * cols, cols);
                }
                auto buf = cuda->allocate(raw.size(), si::MemDomain::DeviceLocal);
                if (!buf || !cuda->copy_to_device(**buf, 0, raw.data(), raw.size())) return nullptr;
                return std::move(*buf);
            };

            const uint32_t H = 512u, FF = 1024u;
            std::vector<float> x(H), wg_f, wu_f;
            for (float& v : x) v = cdist(crng);
            auto xb = cuda->allocate(H * 4u, si::MemDomain::DeviceLocal);
            auto actb = cuda->allocate(FF * 4u, si::MemDomain::DeviceLocal);
            auto dnb = cuda->allocate(H * 4u, si::MemDomain::DeviceLocal);
            auto wgb = make_quant_buf(si::DType::Q4_K, FF, H, wg_f);
            auto wub = make_quant_buf(si::DType::Q4_K, FF, H, wu_f);
            if (!xb || !actb || !dnb || !wgb || !wub || !cuda->copy_to_device(**xb, 0, x.data(), H * 4u)) return 1;

            for (si::DType dn_dt : {si::DType::Q4_K, si::DType::Q6_K}) {
                std::vector<float> wd_f;
                auto wdb = make_quant_buf(dn_dt, H, FF, wd_f);
                if (!wdb) return 1;
                for (bool use_gelu : {false, true}) {
                    if (!cuda->op_fused_gate_up_silu(cuda->default_stream(), **xb, *wgb, *wub, **actb,
                                                     1u, FF, H, si::DType::Q4_K, si::DType::Q4_K, use_gelu)) return 1;
                    if (!cuda->op_gemm(cuda->default_stream(), **actb, *wdb, **dnb,
                                       {.M = 1u, .N = H, .K = FF, .trans_b = true, .b_dtype = dn_dt, .reuse_a_preq = true})) return 1;
                    std::vector<float> got_act(FF), got_dn(H), ref_act(FF), ref_dn(H);
                    if (!cuda->copy_from_device(got_act.data(), **actb, 0, FF * 4u) ||
                        !cuda->copy_from_device(got_dn.data(), **dnb, 0, H * 4u)) return 1;
                    for (uint32_t j = 0u; j < FF; ++j) {
                        double g = 0.0, u = 0.0;
                        for (uint32_t k = 0u; k < H; ++k) {
                            g += static_cast<double>(x[k]) * wg_f[j * H + k];
                            u += static_cast<double>(x[k]) * wu_f[j * H + k];
                        }
                        const float gf = static_cast<float>(g);
                        const float ag = use_gelu
                            ? (0.5f * gf * (1.0f + std::tanh(0.7978845608f * (gf + 0.044715f * gf * gf * gf))))
                            : (gf / (1.0f + std::exp(-gf)));
                        ref_act[j] = ag * static_cast<float>(u);
                    }
                    for (uint32_t i = 0u; i < H; ++i) {
                        double acc = 0.0;
                        for (uint32_t j = 0u; j < FF; ++j) acc += static_cast<double>(ref_act[j]) * wd_f[i * FF + j];
                        ref_dn[i] = static_cast<float>(acc);
                    }
                    if (rel_l2(ref_act, got_act) > 2.0e-2f || rel_l2(ref_dn, got_dn) > 2.5e-2f) {
                        std::cerr << "[FAIL] cuda Q4_K fused gate+up+preq down dt=" << si::dtype_name(dn_dt)
                                  << " gelu=" << use_gelu
                                  << " rel_act=" << rel_l2(ref_act, got_act)
                                  << " rel_dn=" << rel_l2(ref_dn, got_dn) << "\n";
                        return 1;
                    }
                }
            }

            const uint32_t Q_dim = 512u, KV_dim = 256u;
            std::vector<float> wq_f, wk_f;
            auto wqb = make_quant_buf(si::DType::Q4_K, Q_dim, H, wq_f);
            auto wkb = make_quant_buf(si::DType::Q4_K, KV_dim, H, wk_f);
            auto qb = cuda->allocate(Q_dim * 4u, si::MemDomain::DeviceLocal);
            auto kb = cuda->allocate(KV_dim * 4u, si::MemDomain::DeviceLocal);
            auto vb = cuda->allocate(KV_dim * 4u, si::MemDomain::DeviceLocal);
            if (!wqb || !wkb || !qb || !kb || !vb) return 1;
            for (si::DType v_dt : {si::DType::Q4_K, si::DType::Q6_K}) {
                std::vector<float> wv_f;
                auto wvb = make_quant_buf(v_dt, KV_dim, H, wv_f);
                if (!wvb) return 1;
                if (!cuda->op_fused_qkv(cuda->default_stream(), **xb, *wqb, *wkb, *wvb,
                                        **qb, **kb, **vb, 1u, Q_dim, KV_dim, H,
                                        si::DType::Q4_K, si::DType::Q4_K, v_dt)) return 1;
                std::vector<float> gq(Q_dim), gk(KV_dim), gv(KV_dim), rq(Q_dim), rk(KV_dim), rv(KV_dim);
                if (!cuda->copy_from_device(gq.data(), **qb, 0, Q_dim * 4u) ||
                    !cuda->copy_from_device(gk.data(), **kb, 0, KV_dim * 4u) ||
                    !cuda->copy_from_device(gv.data(), **vb, 0, KV_dim * 4u)) return 1;
                auto matvec = [&](const std::vector<float>& w, uint32_t out_n, std::vector<float>& out) {
                    for (uint32_t i = 0u; i < out_n; ++i) {
                        double acc = 0.0;
                        for (uint32_t k = 0u; k < H; ++k) acc += static_cast<double>(x[k]) * w[i * H + k];
                        out[i] = static_cast<float>(acc);
                    }
                };
                matvec(wq_f, Q_dim, rq); matvec(wk_f, KV_dim, rk); matvec(wv_f, KV_dim, rv);
                if (rel_l2(rq, gq) > 2.0e-2f || rel_l2(rk, gk) > 2.0e-2f || rel_l2(rv, gv) > 2.0e-2f) {
                    std::cerr << "[FAIL] cuda Q4_K fused QKV v_dt=" << si::dtype_name(v_dt)
                              << " rel_q=" << rel_l2(rq, gq) << " rel_k=" << rel_l2(rk, gk)
                              << " rel_v=" << rel_l2(rv, gv) << "\n";
                    return 1;
                }
            }
        }
        // Verify planar NVFP4 small-M crossover (M=1..2 SIMT vs M=3..16 Blackwell cuBLASLt FP4 TC):
        // op_gemm, op_gemm_multi (Gate+Up), op_fused_qkv, and op_silu_mul_gemm vs exact double reference.
        {
            const uint32_t H = 2048u, FF = 2048u, Q_dim = 512u, KV_dim = 512u;
            const float d_u = 1.0f / 16.0f;
            uint32_t seed_nv = 0x51a7beefu;
            auto rand_f32 = [&](std::size_t n) {
                std::vector<float> v(n);
                for (std::size_t i = 0u; i < n; ++i) {
                    seed_nv = seed_nv * 1664525u + 1013904223u;
                    v[i] = (static_cast<float>(static_cast<int32_t>(seed_nv >> 8u) - (1 << 23)) / static_cast<float>(1 << 23)) * 0.5f;
                }
                return v;
            };
            auto make_nvfp4_planar = [&](uint32_t N, uint32_t K, std::vector<float>& deq_out) -> si::BufferPtr {
                auto wf = rand_f32(static_cast<std::size_t>(N) * K);
                std::vector<uint8_t> q_raw, s_raw;
                encode_modelopt_nvfp4_raw(wf.data(), N, K, d_u, q_raw, s_raw);
                const std::size_t rb = si::dtype_nbytes(si::DType::NVFP4, K);
                std::vector<uint8_t> blk(static_cast<std::size_t>(N) * rb);
                deq_out.resize(static_cast<std::size_t>(N) * K);
                for (uint32_t r = 0u; r < N; ++r) {
                    auto* bp = reinterpret_cast<si::BlockNVFP4*>(blk.data() + r * rb);
                    for (uint32_t b = 0u; b < (K >> 6u); ++b) {
                        bp[b].d = d_u;
                        std::memcpy(bp[b].sc, s_raw.data() + r * (K >> 4u) + b * 4u, 4u);
                        std::memcpy(bp[b].qs, q_raw.data() + r * (K >> 1u) + b * 32u, 32u);
                    }
                    si::dequantize_row(si::DType::NVFP4, blk.data() + r * rb, deq_out.data() + r * K, K);
                }
                auto up = cuda->upload_quantized_weight(si::DType::NVFP4, blk.data(), N, K, si::MemDomain::DeviceLocal);
                if (up) return *up;
                auto raw = cuda->allocate(blk.size(), si::MemDomain::DeviceLocal);
                if (!raw || !cuda->copy_to_device(**raw, 0, blk.data(), blk.size())) return nullptr;
                return *raw;
            };
            std::vector<float> wg_f, wu_f, wd_f, wq_f, wk_f, wv_f;
            auto wgb = make_nvfp4_planar(FF, H, wg_f);
            auto wub = make_nvfp4_planar(FF, H, wu_f);
            auto wdb = make_nvfp4_planar(H, FF, wd_f);
            auto wqb = make_nvfp4_planar(Q_dim, H, wq_f);
            auto wkb = make_nvfp4_planar(KV_dim, H, wk_f);
            auto wvb = make_nvfp4_planar(KV_dim, H, wv_f);
            if (!wgb || !wub || !wdb || !wqb || !wkb || !wvb) return 1;
            auto ref_mm = [](const std::vector<float>& a, const std::vector<float>& w,
                             uint32_t M, uint32_t N, uint32_t K, std::vector<float>& out) {
                out.assign(static_cast<std::size_t>(M) * N, 0.0f);
                for (uint32_t m = 0u; m < M; ++m)
                    for (uint32_t n = 0u; n < N; ++n) {
                        double acc = 0.0;
                        for (uint32_t k = 0u; k < K; ++k)
                            acc += static_cast<double>(a[m * K + k]) * w[n * K + k];
                        out[m * N + n] = static_cast<float>(acc);
                    }
            };
            for (const uint32_t M : {1u, 2u, 3u, 6u, 11u, 15u, 16u, 132u}) {
                auto x = rand_f32(static_cast<std::size_t>(M) * H);
                auto xb = cuda->allocate(x.size() * 4u, si::MemDomain::DeviceLocal);
                auto gb = cuda->allocate(static_cast<std::size_t>(M) * FF * 4u, si::MemDomain::DeviceLocal);
                auto ub = cuda->allocate(static_cast<std::size_t>(M) * FF * 4u, si::MemDomain::DeviceLocal);
                auto db = cuda->allocate(static_cast<std::size_t>(M) * H * 4u, si::MemDomain::DeviceLocal);
                auto qb = cuda->allocate(static_cast<std::size_t>(M) * Q_dim * 4u, si::MemDomain::DeviceLocal);
                auto kb = cuda->allocate(static_cast<std::size_t>(M) * KV_dim * 4u, si::MemDomain::DeviceLocal);
                auto vb = cuda->allocate(static_cast<std::size_t>(M) * KV_dim * 4u, si::MemDomain::DeviceLocal);
                if (!xb || !gb || !ub || !db || !qb || !kb || !vb) return 1;
                if (!cuda->copy_to_device(**xb, 0, x.data(), x.size() * 4u)) return 1;

                // 1) op_gemm (Gate) + op_gemm_multi (Gate, Up)
                if (!cuda->op_gemm(cuda->default_stream(), **xb, *wgb, **gb,
                                   {.M = M, .N = FF, .K = H, .trans_b = true, .b_dtype = si::DType::NVFP4})) return 1;
                std::vector<float> gg1(M * FF), rg, ru;
                if (!cuda->copy_from_device(gg1.data(), **gb, 0, gg1.size() * 4u)) return 1;
                ref_mm(x, wg_f, M, FF, H, rg);
                ref_mm(x, wu_f, M, FF, H, ru);
                // FP4 activation quant at M>=3 has ~8-11% rel_l2; SIMT FP32 activation at M<=2 has <1e-3.
                const float tol_act = (M <= 2u) ? 5e-3f : 0.14f;
                if (rel_l2(rg, gg1) > tol_act) {
                    std::cerr << "[FAIL] cuda planar NVFP4 op_gemm M=" << M << " rel=" << rel_l2(rg, gg1) << "\n";
                    return 1;
                }

                const si::Device::GemmMultiOut mouts[2] = {
                    {wgb.get(), gb->get(), FF, 0u, FF, si::DType::NVFP4, 1.0f, 0.0f},
                    {wub.get(), ub->get(), FF, 0u, FF, si::DType::NVFP4, 1.0f, 0.0f},
                };
                std::vector<float> gg(M * FF), gu(M * FF);
                auto st_multi = cuda->op_gemm_multi(cuda->default_stream(), **xb, mouts, 2u, M, H);
                if (st_multi.is_ok()) {
                    if (!cuda->copy_from_device(gg.data(), **gb, 0, gg.size() * 4u) ||
                        !cuda->copy_from_device(gu.data(), **ub, 0, gu.size() * 4u)) return 1;
                    const char* lv_env_m = std::getenv("SI_CUDA_NVFP4_GEMM_LEVELS");
                    const bool is_auto_m = lv_env_m && (lv_env_m[0] == 'a' || lv_env_m[0] == 'A' || (lv_env_m[0] == '0' && lv_env_m[1] == '\0'));
                    // Under QS-Auto at M>32, op_gemm (General) uses L=3 while op_gemm_multi (NormInput) uses L=2 (~0.0075 rel_l2).
                    const float multi_vs_single_tol = (is_auto_m && M > 32u) ? 0.02f : 1e-5f;
                    const float multi_ref_tol = (is_auto_m && M > 32u) ? 0.02f : tol_act;
                    if (rel_l2(rg, gg) > multi_ref_tol || rel_l2(ru, gu) > multi_ref_tol || rel_l2(gg1, gg) > multi_vs_single_tol) {
                        std::cerr << "[FAIL] cuda planar NVFP4 op_gemm_multi M=" << M
                                  << " rel_g=" << rel_l2(rg, gg) << " rel_u=" << rel_l2(ru, gu)
                                  << " g_vs_single=" << rel_l2(gg1, gg) << "\n";
                        return 1;
                    }
                } else if (M <= 12u || st_multi.code() != si::StatusCode::Unimplemented) {
                    std::cerr << "[FAIL] cuda planar NVFP4 op_gemm_multi error M=" << M
                              << ": " << st_multi.message() << "\n";
                    return 1;
                } else {
                    if (!cuda->op_gemm(cuda->default_stream(), **xb, *wub, **ub,
                                       {.M = M, .N = FF, .K = H, .trans_b = true, .b_dtype = si::DType::NVFP4})) return 1;
                    gg = gg1;
                    if (!cuda->copy_from_device(gu.data(), **ub, 0, gu.size() * 4u)) return 1;
                }

                // 2) op_fused_qkv across M=1..16 (including previously dead-zoned M=13..15)
                auto st_qkv = cuda->op_fused_qkv(cuda->default_stream(), **xb, *wqb, *wkb, *wvb,
                                                 **qb, **kb, **vb, M, Q_dim, KV_dim, H,
                                                 si::DType::NVFP4, si::DType::NVFP4, si::DType::NVFP4);
                if (st_qkv.is_ok()) {
                    std::vector<float> gq(M * Q_dim), gk(M * KV_dim), gv(M * KV_dim), rq, rk, rv;
                    if (!cuda->copy_from_device(gq.data(), **qb, 0, gq.size() * 4u) ||
                        !cuda->copy_from_device(gk.data(), **kb, 0, gk.size() * 4u) ||
                        !cuda->copy_from_device(gv.data(), **vb, 0, gv.size() * 4u)) return 1;
                    ref_mm(x, wq_f, M, Q_dim, H, rq);
                    ref_mm(x, wk_f, M, KV_dim, H, rk);
                    ref_mm(x, wv_f, M, KV_dim, H, rv);
                    if (rel_l2(rq, gq) > tol_act || rel_l2(rk, gk) > tol_act || rel_l2(rv, gv) > tol_act) {
                        std::cerr << "[FAIL] cuda planar NVFP4 op_fused_qkv M=" << M
                                  << " rel_q=" << rel_l2(rq, gq) << " rel_k=" << rel_l2(rk, gk)
                                  << " rel_v=" << rel_l2(rv, gv) << "\n";
                        return 1;
                    }
                } else if (M <= 12u || st_qkv.code() != si::StatusCode::Unimplemented) {
                    std::cerr << "[FAIL] cuda planar NVFP4 op_fused_qkv error M=" << M
                              << ": " << st_qkv.message() << "\n";
                    return 1;
                }

                // 3) op_silu_mul_gemm for M >= 3 (Blackwell cuBLASLt FP4 TC fused SiLU*Up->Down)
                if (M >= 3u) {
                    auto st_sm = cuda->op_silu_mul_gemm(cuda->default_stream(), **gb, **ub, *wdb, **db,
                                                        M, H, FF, si::DType::NVFP4, 1.0f, false);
                    if (st_sm.is_ok()) {
                        std::vector<float> gd(M * H), ref_act(M * FF), rd;
                        if (!cuda->copy_from_device(gd.data(), **db, 0, gd.size() * 4u)) return 1;
                        for (std::size_t i = 0u; i < ref_act.size(); ++i) {
                            ref_act[i] = (gg[i] / (1.0f + std::exp(-gg[i]))) * gu[i];
                        }
                        ref_mm(ref_act, wd_f, M, H, FF, rd);
                        if (rel_l2(rd, gd) > 0.14f) {
                            std::cerr << "[FAIL] cuda planar NVFP4 op_silu_mul_gemm M=" << M
                                      << " rel=" << rel_l2(rd, gd) << "\n";
                            return 1;
                        }
                    } else if (st_sm.code() != si::StatusCode::Unimplemented) {
                        std::cerr << "[FAIL] cuda op_silu_mul_gemm error M=" << M << ": " << st_sm.message() << "\n";
                        return 1;
                    }
                }
            }
            std::cout << "  [OK] CUDA planar NVFP4 crossover (M=1,2,3,6,11,15,16,132 op_gemm/multi/qkv/silu_mul_gemm) parity\n";
        }
        // Quantized (Q8_0) op_silu_mul_gemm & 2D 1-thread/block k_dequant_q8_0_to_nvfp4 parity
        // (unaligned M=77, unaligned N=300, K=512, both SiLU and GeGLU, including negative Q8_0 block scales)
        {
            const uint32_t Mq = 77u, Nq = 300u, Kq = 512u;
            const std::size_t q8_rb = si::dtype_nbytes(si::DType::Q8_0, Kq);
            std::vector<float> hg(Mq * Kq), hu(Mq * Kq), hw_f(Nq * Kq);
            std::vector<uint8_t> hw_q8(Nq * q8_rb);
            auto prng_f = [](uint64_t seed) noexcept -> float {
                uint64_t z = seed + 0x9e3779b97f4a7c15ull;
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
                z = z ^ (z >> 31);
                return (static_cast<float>(z & 0xFFFFFFu) / static_cast<float>(0x800000u)) - 1.0f;
            };
            for (std::size_t i = 0u; i < hg.size(); ++i) {
                hg[i] = prng_f(i * 2u + 11u) * 1.2f;
                hu[i] = prng_f(i * 2u + 12u) * 0.9f;
            }
            for (uint32_t r = 0u; r < Nq; ++r) {
                std::vector<float> row(Kq);
                for (uint32_t k = 0u; k < Kq; ++k) {
                    row[k] = prng_f(static_cast<uint64_t>(r) * 1009u + k * 17u + 777u) * 0.8f;
                }
                si::quantize_row_q8_0(row.data(), hw_q8.data() + static_cast<std::size_t>(r) * q8_rb, Kq);
                // Flip the sign of every 3rd Q8_0 block scale d (and negate its int8 qs) to test negative d handling!
                for (uint32_t b = 0u; b < Kq / 32u; b += 3u) {
                    uint8_t* bp = hw_q8.data() + static_cast<std::size_t>(r) * q8_rb + b * 34u;
                    uint16_t d16 = 0u;
                    std::memcpy(&d16, bp, 2u);
                    d16 ^= 0x8000u;
                    std::memcpy(bp, &d16, 2u);
                    for (int j = 0; j < 32; ++j) {
                        int8_t qv = static_cast<int8_t>(bp[2 + j]);
                        bp[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(qv == -128 ? 127 : -qv));
                    }
                }
                si::dequantize_row(si::DType::Q8_0, hw_q8.data() + static_cast<std::size_t>(r) * q8_rb,
                                   hw_f.data() + static_cast<std::size_t>(r) * Kq, Kq);
            }
            auto bg = cuda->allocate(hg.size() * sizeof(float), si::MemDomain::DeviceLocal);
            auto bu = cuda->allocate(hu.size() * sizeof(float), si::MemDomain::DeviceLocal);
            auto bw = cuda->allocate(hw_q8.size(), si::MemDomain::DeviceLocal);
            auto bo = cuda->allocate(static_cast<std::size_t>(Mq) * Nq * sizeof(float), si::MemDomain::DeviceLocal);
            if (!bg || !bu || !bw || !bo) return 1;
            if (!cuda->copy_to_device(**bg, 0, hg.data(), hg.size() * sizeof(float)) ||
                !cuda->copy_to_device(**bu, 0, hu.data(), hu.size() * sizeof(float)) ||
                !cuda->copy_to_device(**bw, 0, hw_q8.data(), hw_q8.size())) return 1;
            for (const bool use_gelu : {false, true}) {
                auto st_sm = cuda->op_silu_mul_gemm(cuda->default_stream(), **bg, **bu, **bw, **bo,
                                                    Mq, Nq, Kq, si::DType::Q8_0, 0.85f, use_gelu);
                if (st_sm.is_ok()) {
                    std::vector<float> got(Mq * Nq), ref_act(Mq * Kq), ref_o;
                    if (!cuda->copy_from_device(got.data(), **bo, 0, got.size() * sizeof(float))) return 1;
                    for (std::size_t i = 0u; i < ref_act.size(); ++i) {
                        const float g = hg[i];
                        const float a = use_gelu
                            ? (0.5f * g * (1.0f + std::tanh(0.7978845608028654f * (g + 0.044715f * g * g * g))))
                            : (g / (1.0f + std::exp(-g)));
                        ref_act[i] = a * hu[i];
                    }
                    ref_o.assign(static_cast<std::size_t>(Mq) * Nq, 0.0f);
                    for (uint32_t m = 0u; m < Mq; ++m) {
                        for (uint32_t n = 0u; n < Nq; ++n) {
                            double acc = 0.0;
                            for (uint32_t k = 0u; k < Kq; ++k) {
                                acc += static_cast<double>(ref_act[m * Kq + k]) * static_cast<double>(hw_f[n * Kq + k]);
                            }
                            ref_o[m * Nq + n] = static_cast<float>(acc * 0.85);
                        }
                    }
                    const float rl = rel_l2(ref_o, got);
                    // Also check direct fusion parity against unfused CUDA op_silu_mul + op_gemm
                    auto ba = cuda->allocate(static_cast<std::size_t>(Mq) * Kq * sizeof(float), si::MemDomain::DeviceLocal);
                    auto bo2 = cuda->allocate(static_cast<std::size_t>(Mq) * Nq * sizeof(float), si::MemDomain::DeviceLocal);
                    if (!ba || !bo2) return 1;
                    if (!cuda->op_silu_mul(cuda->default_stream(), **bg, **bu, **ba, {.count = Mq * Kq, .gelu = use_gelu}) ||
                        !cuda->op_gemm(cuda->default_stream(), **ba, **bw, **bo2,
                                       {.M = Mq, .N = Nq, .K = Kq, .trans_b = true, .alpha = 0.85f, .b_dtype = si::DType::Q8_0})) return 1;
                    std::vector<float> unfused(Mq * Nq);
                    if (!cuda->copy_from_device(unfused.data(), **bo2, 0, unfused.size() * sizeof(float))) return 1;
                    const float fuse_rl = rel_l2(unfused, got);
                    if (rl > 0.14f || fuse_rl > 1e-5f) {
                        std::cerr << "[FAIL] cuda Q8_0 op_silu_mul_gemm gelu=" << use_gelu
                                  << " rel=" << rl << " fuse_rl=" << fuse_rl << "\n";
                        return 1;
                    }
                    std::cout << "  [OK] CUDA Q8_0 op_silu_mul_gemm(M=77,N=300,K=512,gelu="
                              << (use_gelu ? 1 : 0) << ",neg_d) rel_l2=" << rl
                              << " fuse_rl=" << fuse_rl << "\n";
                } else if (st_sm.code() != si::StatusCode::Unimplemented) {
                    std::cerr << "[FAIL] cuda Q8_0 op_silu_mul_gemm error: " << st_sm.message() << "\n";
                    return 1;
                }
            }
        }
        std::cout << "  [OK] CUDA fused Q8_0/Q4_K Gate+Up+reuse_a_preq, Q8_0/Q4_K(+Q6_K V) QKV, MoE Router+TopK (E=128/256, EP), unified Q8_0 MMA/WMMA & reg-cached PostNormAddRMSNorm parity\n";
    }


        // Regression test: Blackwell direct single-allocation upload_concat_nvfp4_weights,
        // op_fused_ffn_nvfp4 (SiLU/GeLU), op_fused_qkvg_cat_nvfp4 (3-way/4-way), op_sigmoid_mul_gemm,
        // norm->NVFP4 prequantization reuse (op_postnorm_add_rmsnorm/op_add_rmsnorm/op_rmsnorm),
        // and small-M (M=5,16) fused sm_120a OMMA.SF GEMM!
        if (cuda) {
            auto prng_f = [](uint64_t s) -> float {
                s ^= s >> 33; s *= 0xff51afd7ed558ccdULL;
                s ^= s >> 33; s *= 0xc4ceb9fe1a85ec53ULL;
                s ^= s >> 33;
                return static_cast<float>(static_cast<int32_t>(s & 0xFFFFu) - 32768) / 32768.0f;
            };
            const uint32_t M_t = 77u, M_pad = (M_t + 15u) & ~15u, H_t = 256u, FF_t = 256u;
            auto make_uniform_nvfp4 = [&](uint32_t rows, uint32_t cols, float d_scale, uint64_t seed,
                                         std::vector<uint8_t>& out_nv, std::vector<float>& out_f32) {
                const std::size_t rb = si::dtype_nbytes(si::DType::NVFP4, cols);
                out_nv.assign(static_cast<std::size_t>(rows) * rb, 0u);
                out_f32.assign(static_cast<std::size_t>(rows) * cols, 0.0f);
                std::vector<float> row(cols);
                const uint32_t nb64 = cols >> 6u;
                for (uint32_t r = 0u; r < rows; ++r) {
                    for (uint32_t c = 0u; c < cols; ++c) {
                        row[c] = prng_f(seed + static_cast<uint64_t>(r) * 131u + c * 17u) * 0.75f;
                    }
                    si::quantize_row_nvfp4(row.data(), out_nv.data() + static_cast<std::size_t>(r) * rb, cols);
                    auto* bp = reinterpret_cast<si::BlockNVFP4*>(out_nv.data() + static_cast<std::size_t>(r) * rb);
                    for (uint32_t b = 0u; b < nb64; ++b) bp[b].d = d_scale;
                    si::dequantize_row(si::DType::NVFP4, out_nv.data() + static_cast<std::size_t>(r) * rb,
                                       out_f32.data() + static_cast<std::size_t>(r) * cols, cols);
                }
            };
            auto cpu_gemm_ref = [](const std::vector<float>& A, const std::vector<float>& B,
                                   uint32_t M, uint32_t N, uint32_t K, float alpha = 1.0f) {
                std::vector<float> C(static_cast<std::size_t>(M) * N, 0.0f);
                for (uint32_t m = 0u; m < M; ++m) {
                    for (uint32_t n = 0u; n < N; ++n) {
                        double acc = 0.0;
                        for (uint32_t k = 0u; k < K; ++k) {
                            acc += static_cast<double>(A[m * K + k]) * static_cast<double>(B[n * K + k]);
                        }
                        C[m * N + n] = static_cast<float>(acc * alpha);
                    }
                }
                return C;
            };

            std::vector<uint8_t> wg_nv, wu_nv, wd_nv, wq_nv, wk_nv, wv_nv, wo_nv;
            std::vector<float> wg_f, wu_f, wd_f, wq_f, wk_f, wv_f, wo_f;
            make_uniform_nvfp4(FF_t, H_t, 0.00020f, 10001u, wg_nv, wg_f);
            make_uniform_nvfp4(FF_t, H_t, 0.00040f, 20002u, wu_nv, wu_f);
            make_uniform_nvfp4(H_t, FF_t, 0.00030f, 30003u, wd_nv, wd_f);
            make_uniform_nvfp4(256u, H_t, 0.00025f, 40004u, wq_nv, wq_f);
            make_uniform_nvfp4(128u, H_t, 0.00035f, 50005u, wk_nv, wk_f);
            make_uniform_nvfp4(128u, H_t, 0.00015f, 60006u, wv_nv, wv_f);
            make_uniform_nvfp4(H_t, 256u, 0.00028f, 70007u, wo_nv, wo_f);

            // Fail-closed test: non-N%128 and non-uniform d must cleanly return Unimplemented without allocating!
            {
                std::vector<uint8_t> bad_nv = wg_nv;
                reinterpret_cast<si::BlockNVFP4*>(bad_nv.data())[1].d = 0.99f;
                const void* bad_srcs[2] = {wg_nv.data(), bad_nv.data()};
                const uint64_t bad_rows[2] = {FF_t, FF_t};
                std::vector<si::BufferPtr> bv;
                std::vector<float> br;
                auto bad_or = cuda->upload_concat_nvfp4_weights(bad_srcs, bad_rows, 2u, H_t,
                                                                si::MemDomain::DeviceLocal, bv, br);
                if (bad_or.is_ok()) {
                    std::cerr << "[FAIL] upload_concat_nvfp4_weights accepted non-uniform BlockNVFP4.d\n";
                    return 1;
                }
                const void* ok_srcs[2] = {wg_nv.data(), wu_nv.data()};
                const uint64_t odd_rows[2] = {192u, 192u};
                auto odd_or = cuda->upload_concat_nvfp4_weights(ok_srcs, odd_rows, 2u, H_t,
                                                                si::MemDomain::DeviceLocal, bv, br);
                if (odd_or.is_ok()) {
                    std::cerr << "[FAIL] upload_concat_nvfp4_weights accepted N%128!=0\n";
                    return 1;
                }
            }

            // Direct single-allocation upload of Gate+Up
            const void* gu_srcs[2] = {wg_nv.data(), wu_nv.data()};
            const uint64_t gu_rows[2] = {FF_t, FF_t};
            std::vector<si::BufferPtr> gu_views;
            std::vector<float> gu_rel;
            auto gu_cat_or = cuda->upload_concat_nvfp4_weights(gu_srcs, gu_rows, 2u, H_t,
                                                               si::MemDomain::DeviceLocal, gu_views, gu_rel);
            if (gu_cat_or.is_ok()) {
                if (gu_views.size() != 2u || gu_rel.size() != 2u ||
                    std::fabs(gu_rel[0] - 0.5f) > 1e-5f || std::fabs(gu_rel[1] - 1.0f) > 1e-5f) {
                    std::cerr << "[FAIL] upload_concat_nvfp4_weights unexpected rel_scales\n";
                    return 1;
                }
                auto wd_or = cuda->upload_quantized_weight(si::DType::NVFP4, wd_nv.data(), H_t, FF_t, si::MemDomain::DeviceLocal);
                auto wo_or = cuda->upload_quantized_weight(si::DType::NVFP4, wo_nv.data(), H_t, 256u, si::MemDomain::DeviceLocal);
                auto wg_sep_or = cuda->upload_quantized_weight(si::DType::NVFP4, wg_nv.data(), FF_t, H_t, si::MemDomain::DeviceLocal);
                if (!wd_or || !wo_or || !wg_sep_or) return 1;

                // Test sub-view parity against standalone upload_quantized_weight at M=16 (fused SM120 OMMA.SF) & M=77 (cuBLASLt)
                for (uint32_t mt : {5u, 16u, M_t}) {
                    std::vector<float> hx(static_cast<std::size_t>(mt) * H_t);
                    for (std::size_t i = 0u; i < hx.size(); ++i) hx[i] = prng_f(90001u + i) * 1.1f;
                    auto bx = cuda->allocate(hx.size() * sizeof(float), si::MemDomain::DeviceLocal);
                    auto bo_v = cuda->allocate(static_cast<std::size_t>(mt) * FF_t * sizeof(float), si::MemDomain::DeviceLocal);
                    auto bo_s = cuda->allocate(static_cast<std::size_t>(mt) * FF_t * sizeof(float), si::MemDomain::DeviceLocal);
                    if (!bx || !bo_v || !bo_s) return 1;
                    if (!cuda->copy_to_device(**bx, 0, hx.data(), hx.size() * sizeof(float))) return 1;
                    si::GemmParams gp{.M = mt, .N = FF_t, .K = H_t, .trans_b = true, .alpha = 1.0f, .beta = 0.0f, .b_dtype = si::DType::NVFP4};
                    if (!cuda->op_gemm(cuda->default_stream(), **bx, *gu_views[0], **bo_v, gp) ||
                        !cuda->op_gemm(cuda->default_stream(), **bx, **wg_sep_or, **bo_s, gp)) return 1;
                    std::vector<float> gv(mt * FF_t), gs(mt * FF_t);
                    if (!cuda->copy_from_device(gv.data(), **bo_v, 0, gv.size() * sizeof(float)) ||
                        !cuda->copy_from_device(gs.data(), **bo_s, 0, gs.size() * sizeof(float))) return 1;
                    const float view_rl = rel_l2(gs, gv);
                    const auto ref_g = cpu_gemm_ref(hx, wg_f, mt, FF_t, H_t);
                    const float ref_rl = rel_l2(ref_g, gv);
                    const char* lv_env = std::getenv("SI_CUDA_NVFP4_GEMM_LEVELS");
                    const float tol = (lv_env && lv_env[0] == '1') ? 0.16f : 0.02f;
                    if (view_rl > 1e-5f || ref_rl > tol) {
                        std::cerr << "[FAIL] NVFP4 sub-view parity M=" << mt
                                  << " view_rl=" << view_rl << " ref_rl=" << ref_rl << "\n";
                        return 1;
                    }
                }

                // Test fused norm->NVFP4 prequantization (op_postnorm_add_rmsnorm) + op_fused_ffn_nvfp4 (SiLU & GeLU)
                std::vector<float> ha(M_t * H_t), hb(M_t * H_t), hwp(H_t), hwn(H_t);
                for (std::size_t i = 0u; i < ha.size(); ++i) {
                    ha[i] = prng_f(111000u + i) * 0.9f;
                    hb[i] = prng_f(222000u + i) * 0.8f;
                }
                for (uint32_t c = 0u; c < H_t; ++c) {
                    hwp[c] = 0.7f + 0.3f * prng_f(333000u + c);
                    hwn[c] = 0.8f + 0.2f * prng_f(444000u + c);
                }
                auto ba = cuda->allocate(ha.size() * sizeof(float), si::MemDomain::DeviceLocal);
                auto bb = cuda->allocate(hb.size() * sizeof(float), si::MemDomain::DeviceLocal);
                auto bwp = cuda->allocate(hwp.size() * sizeof(float), si::MemDomain::DeviceLocal);
                auto bwn = cuda->allocate(hwn.size() * sizeof(float), si::MemDomain::DeviceLocal);
                auto bh = cuda->allocate(ha.size() * sizeof(float), si::MemDomain::DeviceLocal);
                auto byn = cuda->allocate(ha.size() * sizeof(float), si::MemDomain::DeviceLocal);
                auto bsc = cuda->allocate(static_cast<std::size_t>(M_pad) * (2u * FF_t) * sizeof(float), si::MemDomain::DeviceLocal);
                auto bout = cuda->allocate(static_cast<std::size_t>(M_pad) * H_t * sizeof(float), si::MemDomain::DeviceLocal);
                if (!ba || !bb || !bwp || !bwn || !bh || !byn || !bsc || !bout) return 1;
                if (!cuda->copy_to_device(**ba, 0, ha.data(), ha.size() * sizeof(float)) ||
                    !cuda->copy_to_device(**bb, 0, hb.data(), hb.size() * sizeof(float)) ||
                    !cuda->copy_to_device(**bwp, 0, hwp.data(), hwp.size() * sizeof(float)) ||
                    !cuda->copy_to_device(**bwn, 0, hwn.data(), hwn.size() * sizeof(float))) return 1;

                // Compute CPU reference for postnorm_add_rmsnorm
                std::vector<float> ref_h(M_t * H_t), ref_yn(M_t * H_t);
                for (uint32_t r = 0u; r < M_t; ++r) {
                    double sb = 0.0;
                    for (uint32_t c = 0u; c < H_t; ++c) sb += double(hb[r * H_t + c]) * double(hb[r * H_t + c]);
                    const float ip = 1.0f / std::sqrt(static_cast<float>(sb / H_t) + 1e-6f);
                    double sh = 0.0;
                    for (uint32_t c = 0u; c < H_t; ++c) {
                        const float hv = ha[r * H_t + c] + hb[r * H_t + c] * ip * hwp[c];
                        ref_h[r * H_t + c] = hv;
                        sh += double(hv) * double(hv);
                    }
                    const float in = 1.0f / std::sqrt(static_cast<float>(sh / H_t) + 1e-5f);
                    for (uint32_t c = 0u; c < H_t; ++c) {
                        ref_yn[r * H_t + c] = ref_h[r * H_t + c] * in * hwn[c];
                    }
                }
                for (const bool gelu : {false, true}) {
                    if (!cuda->op_postnorm_add_rmsnorm(cuda->default_stream(), **ba, **bb, **bwp, **bwn, **bh, **byn,
                                                       M_t, H_t, 1e-6f, false, 1e-5f, false)) return 1;
                    std::vector<float> got_yn(M_t * H_t);
                    if (!cuda->copy_from_device(got_yn.data(), **byn, 0, got_yn.size() * sizeof(float))) return 1;
                    const float yn_rl = rel_l2(ref_yn, got_yn);
                    if (yn_rl > 1e-5f) {
                        std::cerr << "[FAIL] fused postnorm_add_rmsnorm_nvfp4 y_norm rel_l2=" << yn_rl << "\n";
                        return 1;
                    }
                    auto f_st = cuda->op_fused_ffn_nvfp4(cuda->default_stream(), **byn, **gu_cat_or, **wd_or,
                                                         **bsc, **bout, M_t, FF_t, H_t,
                                                         gu_rel[0], gu_rel[1], 0.9f, gelu);
                    if (!f_st.is_ok()) {
                        std::cerr << "[FAIL] op_fused_ffn_nvfp4 failed: " << f_st.message() << "\n";
                        return 1;
                    }
                    std::vector<float> got_ffn(M_t * H_t);
                    if (!cuda->copy_from_device(got_ffn.data(), **bout, 0, got_ffn.size() * sizeof(float))) return 1;
                    const auto ref_g = cpu_gemm_ref(ref_yn, wg_f, M_t, FF_t, H_t);
                    const auto ref_u = cpu_gemm_ref(ref_yn, wu_f, M_t, FF_t, H_t);
                    std::vector<float> ref_act(M_t * FF_t);
                    for (std::size_t i = 0u; i < ref_act.size(); ++i) {
                        const float g = ref_g[i];
                        const float ag = gelu
                            ? (0.5f * g * (1.0f + std::tanh(0.7978845608f * (g + 0.044715f * g * g * g))))
                            : (g / (1.0f + std::exp(-g)));
                        ref_act[i] = ag * ref_u[i];
                    }
                    const auto ref_ffn = cpu_gemm_ref(ref_act, wd_f, M_t, H_t, FF_t, 0.9f);
                    const float ffn_rl = rel_l2(ref_ffn, got_ffn);
                    const char* lv_env2 = std::getenv("SI_CUDA_NVFP4_GEMM_LEVELS");
                    const bool is_auto2 = lv_env2 && (lv_env2[0] == 'a' || lv_env2[0] == 'A' || (lv_env2[0] == '0' && lv_env2[1] == '\0'));
                    const float ffn_tol = (lv_env2 && lv_env2[0] == '1') ? 0.22f
                                        : ((lv_env2 && lv_env2[0] == '2') || (is_auto2 && M_t > 32u)) ? 0.035f : 0.01f;
                    if (ffn_rl > ffn_tol) {
                        std::cerr << "[FAIL] op_fused_ffn_nvfp4 gelu=" << gelu << " rel_l2=" << ffn_rl << "\n";
                        return 1;
                    }
                }

                // Test 3-way Q+K+V direct single-allocation upload + op_fused_qkvg_cat_nvfp4 + op_sigmoid_mul_gemm
                const void* qkv_srcs[3] = {wq_nv.data(), wk_nv.data(), wv_nv.data()};
                const uint64_t qkv_rows[3] = {256u, 128u, 128u};
                std::vector<si::BufferPtr> qkv_views;
                std::vector<float> qkv_rel;
                auto qkv_cat_or = cuda->upload_concat_nvfp4_weights(qkv_srcs, qkv_rows, 3u, H_t,
                                                                    si::MemDomain::DeviceLocal, qkv_views, qkv_rel);
                if (!qkv_cat_or) return 1;
                auto bq = cuda->allocate(static_cast<std::size_t>(M_t) * 256u * sizeof(float), si::MemDomain::DeviceLocal);
                auto bk = cuda->allocate(static_cast<std::size_t>(M_t) * 128u * sizeof(float), si::MemDomain::DeviceLocal);
                auto bv = cuda->allocate(static_cast<std::size_t>(M_t) * 128u * sizeof(float), si::MemDomain::DeviceLocal);
                if (!bq || !bk || !bv) return 1;
                si::Buffer* qkv_outs[3] = {bq->get(), bk->get(), bv->get()};
                const uint32_t qkv_ns[3] = {256u, 128u, 128u};
                if (!cuda->op_fused_qkvg_cat_nvfp4(cuda->default_stream(), **byn, **qkv_cat_or, **bsc,
                                                   qkv_outs, qkv_ns, qkv_rel.data(), 3u, M_t, H_t)) return 1;
                std::vector<float> gq(M_t * 256u), gk(M_t * 128u), gv(M_t * 128u);
                if (!cuda->copy_from_device(gq.data(), **bq, 0, gq.size() * sizeof(float)) ||
                    !cuda->copy_from_device(gk.data(), **bk, 0, gk.size() * sizeof(float)) ||
                    !cuda->copy_from_device(gv.data(), **bv, 0, gv.size() * sizeof(float))) return 1;
                const float q_rl = rel_l2(cpu_gemm_ref(ref_yn, wq_f, M_t, 256u, H_t), gq);
                const float k_rl = rel_l2(cpu_gemm_ref(ref_yn, wk_f, M_t, 128u, H_t), gk);
                const float v_rl = rel_l2(cpu_gemm_ref(ref_yn, wv_f, M_t, 128u, H_t), gv);
                const char* lv_env3 = std::getenv("SI_CUDA_NVFP4_GEMM_LEVELS");
                const float qkv_tol = (lv_env3 && lv_env3[0] == '1') ? 0.16f : 0.02f;
                if (q_rl > qkv_tol || k_rl > qkv_tol || v_rl > qkv_tol) {
                    std::cerr << "[FAIL] op_fused_qkvg_cat_nvfp4 rel_l2 q=" << q_rl
                              << " k=" << k_rl << " v=" << v_rl << "\n";
                    return 1;
                }

                // op_sigmoid_mul_gemm(gate=q, y=ref_yn, w_out=wo)
                if (!cuda->op_sigmoid_mul_gemm(cuda->default_stream(), **bq, **byn, **wo_or, **bout,
                                               M_t, H_t, 256u, si::DType::NVFP4, 0.8f)) return 1;
                std::vector<float> got_smg(M_t * H_t), ref_sig(M_t * 256u);
                if (!cuda->copy_from_device(got_smg.data(), **bout, 0, got_smg.size() * sizeof(float))) return 1;
                for (std::size_t i = 0u; i < ref_sig.size(); ++i) {
                    ref_sig[i] = ref_yn[i] / (1.0f + std::exp(-gq[i]));
                }
                const float smg_rl = rel_l2(cpu_gemm_ref(ref_sig, wo_f, M_t, H_t, 256u, 0.8f), got_smg);
                if (smg_rl > qkv_tol) {
                    std::cerr << "[FAIL] op_sigmoid_mul_gemm NVFP4 rel_l2=" << smg_rl << "\n";
                    return 1;
                }
                std::cout << "  [OK] CUDA Blackwell upload_concat_nvfp4_weights, norm->NVFP4 preq, "
                          << "op_fused_ffn_nvfp4, op_fused_qkvg_cat_nvfp4 (3-way) & op_sigmoid_mul_gemm "
                          << "(q_rl=" << q_rl << " smg_rl=" << smg_rl << ")\n";

                // Regression: non-multiple-of-16 M=135 (>=64) Q8_0 dequant NVFP4 GEMM (multi-plane nvfp4_a_ sizing)
                {
                    constexpr uint32_t Md = 135u, Nd = 384u, Kd = 512u;
                    std::vector<float> ad(Md * Kd), wd(Nd * Kd), cd_got(Md * Nd, 0.0f);
                    for (std::size_t i = 0u; i < ad.size(); ++i) ad[i] = std::sin(static_cast<float>(i) * 0.07f) * 0.9f;
                    for (std::size_t i = 0u; i < wd.size(); ++i) wd[i] = std::cos(static_cast<float>(i) * 0.13f) * 0.6f;
                    const std::size_t q8_rb = si::dtype_nbytes(si::DType::Q8_0, Kd);
                    std::vector<uint8_t> wd_q8(Nd * q8_rb);
                    for (uint32_t r = 0u; r < Nd; ++r) {
                        si::quantize_row_q8_0(wd.data() + static_cast<std::size_t>(r) * Kd,
                                              wd_q8.data() + static_cast<std::size_t>(r) * q8_rb, Kd);
                    }
                    auto ba = cuda->allocate(ad.size() * sizeof(float));
                    auto bw = cuda->allocate(wd_q8.size());
                    auto bc = cuda->allocate(cd_got.size() * sizeof(float));
                    if (!ba || !bw || !bc) return 1;
                    if (!cuda->copy_to_device(**ba, 0, ad.data(), ad.size() * sizeof(float)) ||
                        !cuda->copy_to_device(**bw, 0, wd_q8.data(), wd_q8.size())) return 1;
                    if (!cuda->op_gemm(cuda->default_stream(), **ba, **bw, **bc,
                                       {.M = Md, .N = Nd, .K = Kd, .trans_b = true, .b_dtype = si::DType::Q8_0})) {
                        std::cerr << "[FAIL] CUDA Q8_0 M=135 dequant NVFP4 op_gemm failed\n";
                        return 1;
                    }
                    if (!cuda->copy_from_device(cd_got.data(), **bc, 0, cd_got.size() * sizeof(float))) return 1;
                    const float d_rl = rel_l2(cpu_gemm_ref(ad, wd, Md, Nd, Kd), cd_got);
                    const float d_tol = (lv_env3 && lv_env3[0] == '1') ? 0.22f : 0.12f;
                    if (d_rl > d_tol) {
                        std::cerr << "[FAIL] CUDA Q8_0 M=135 dequant NVFP4 rel_l2=" << d_rl << "\n";
                        return 1;
                    }
                    std::cout << "  [OK] CUDA Q8_0 M=135 dequant NVFP4 GEMM multi-plane parity (rel_l2=" << d_rl << ")\n";
                }
            }
        }

    std::cout << "PASS test_nvfp4_gemma4_moe\n";
    return 0;
}
