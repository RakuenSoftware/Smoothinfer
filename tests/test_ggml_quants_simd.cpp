#include "smoothinfer/ggml_decode.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "cpu/cpu_kernels.h"
#include "hal/registry.h"
#include "smoothinfer/hal.h"
#include "smoothinfer/quant.h"
#include "smoothinfer/tensor.h"

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fail;
    }
}

void write_u16_le(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>(v >> 8);
}

// Fill deterministic valid packed blocks for any of the 19 GGML quant formats
// (ensuring every embedded FP16 scale/min is finite and non-zero).
std::vector<uint8_t> make_valid_ggml_matrix(si::DType dt, uint32_t rows, uint32_t cols) {
    const std::size_t blk_el = si::dtype_block_elements(dt);
    const std::size_t blk_bytes = si::dtype_block_bytes(dt);
    const std::size_t nb_row = cols / blk_el;
    std::vector<uint8_t> buf(static_cast<std::size_t>(rows) * nb_row * blk_bytes);

    uint32_t rng = 0x12345678u + static_cast<uint32_t>(dt) * 997u;
    auto next_byte = [&]() -> uint8_t {
        rng = rng * 1664525u + 1013904223u;
        return static_cast<uint8_t>(rng >> 24);
    };

    const uint16_t h_scale = si::f32_to_f16(0.025f);
    const uint16_t h_min   = si::f32_to_f16(0.015f);

    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t b = 0; b < nb_row; ++b) {
            uint8_t* blk = buf.data() + (r * nb_row + b) * blk_bytes;
            for (std::size_t i = 0; i < blk_bytes; ++i) blk[i] = next_byte();

            switch (dt) {
                case si::DType::Q4_0:
                case si::DType::Q5_0:
                case si::DType::Q8_0:
                case si::DType::IQ4_NL:
                case si::DType::IQ4_XS:
                case si::DType::IQ2_XXS:
                case si::DType::IQ2_XS:
                case si::DType::IQ2_S:
                case si::DType::IQ3_XXS:
                case si::DType::IQ3_S:
                case si::DType::IQ1_S:
                    write_u16_le(blk + 0, h_scale);
                    break;
                case si::DType::Q4_1:
                case si::DType::Q5_1:
                case si::DType::Q4_K:
                case si::DType::Q5_K:
                    write_u16_le(blk + 0, h_scale);
                    write_u16_le(blk + 2, h_min);
                    break;
                case si::DType::Q2_K:
                    write_u16_le(blk + 80, h_scale);
                    write_u16_le(blk + 82, h_min);
                    break;
                case si::DType::Q3_K:
                    write_u16_le(blk + 108, h_scale);
                    break;
                case si::DType::Q6_K:
                    write_u16_le(blk + 208, h_scale);
                    break;
                case si::DType::IQ1_M:
                    // IQ1_M packs 16-bit FP16 scale d across the top 4 bits of scales[1,3,5,7].
                    // 0x2666 (~0.025): nibble3=0x2, nibble2=0x6, nibble1=0x6, nibble0=0x6.
                    blk[48 + 1] = static_cast<uint8_t>((blk[48 + 1] & 0x0Fu) | 0x60u);
                    blk[48 + 3] = static_cast<uint8_t>((blk[48 + 3] & 0x0Fu) | 0x60u);
                    blk[48 + 5] = static_cast<uint8_t>((blk[48 + 5] & 0x0Fu) | 0x60u);
                    blk[48 + 7] = static_cast<uint8_t>((blk[48 + 7] & 0x0Fu) | 0x20u);
                    break;
                default:
                    break;
            }
        }
    }
    return buf;
}

float ref_dot_f32(const float* a, const float* b, uint32_t k) {
    double acc = 0.0;
    for (uint32_t i = 0; i < k; ++i) {
        acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return static_cast<float>(acc);
}

} // namespace

int main() {
    constexpr uint32_t K = 512;
    constexpr uint32_t N = 64;
    constexpr uint32_t M_prefill = 16;

    std::vector<float> act(static_cast<std::size_t>(M_prefill) * K);
    for (std::size_t i = 0; i < act.size(); ++i) {
        act[i] = std::sin(static_cast<float>(i) * 0.073f) * 0.75f;
    }

    // 1. Verify ALL 19 GGML quantization formats: dequantize_row vs vec_dot_quant_f32!
    const si::DType kAll19[] = {
        si::DType::Q4_0, si::DType::Q4_1, si::DType::Q5_0, si::DType::Q5_1,
        si::DType::Q8_0, si::DType::IQ4_NL, si::DType::Q2_K, si::DType::Q3_K,
        si::DType::Q4_K, si::DType::Q5_K, si::DType::Q6_K, si::DType::IQ4_XS,
        si::DType::IQ2_XXS, si::DType::IQ2_XS, si::DType::IQ2_S,
        si::DType::IQ3_XXS, si::DType::IQ3_S, si::DType::IQ1_S, si::DType::IQ1_M,
    };

    for (si::DType dt : kAll19) {
        auto weights = make_valid_ggml_matrix(dt, 4, K);
        const std::size_t row_bytes = si::dtype_nbytes(dt, K);
        std::vector<float> deq(K);
        float max_diff = 0.0f;
        for (uint32_t r = 0; r < 4; ++r) {
            const bool ok = si::dequantize_row(dt, weights.data() + r * row_bytes, deq.data(), K);
            check(ok, "dequantize_row returned true");
            for (float v : deq) check(std::isfinite(v), "dequantized value is finite");
            const float ref = ref_dot_f32(act.data(), deq.data(), K);
            const float got = si::vec_dot_quant_f32(dt, act.data(), weights.data() + r * row_bytes, K);
            check(std::isfinite(got), "vec_dot_quant_f32 is finite");
            max_diff = std::max(max_diff, std::fabs(ref - got));
        }
        std::printf("  [CPU 19-GGML] %-8s max_diff=%.6f\n", si::dtype_name(dt), max_diff);
        check(max_diff < 1e-3f, "dequantize vs vec_dot_quant_f32 parity");
    }

    // 2. Verify AVX-512_VNNI Q8_1 dot product accuracy (when supported by host CPU).
    const auto cpu_feat = si::cpu::detect_cpu_features();
    if (cpu_feat.has_avx512_vnni) {
        std::vector<si::BlockQ8_1> act_q8(K / 32);
        si::quantize_row_q8_1(act.data(), act_q8.data(), K);
        const si::DType kVnni[] = { si::DType::Q8_0, si::DType::Q4_0, si::DType::Q4_K, si::DType::Q6_K };
        for (si::DType dt : kVnni) {
            auto weights = make_valid_ggml_matrix(dt, 4, K);
            const std::size_t row_bytes = si::dtype_nbytes(dt, K);
            float max_rel = 0.0f;
            for (uint32_t r = 0; r < 4; ++r) {
                const float ref = si::vec_dot_quant_f32(dt, act.data(), weights.data() + r * row_bytes, K);
                float got = 0.0f;
                check(si::vec_dot_q8_1_quant_vnni(dt, act_q8.data(), weights.data() + r * row_bytes, K, got),
                      "vec_dot_q8_1_quant_vnni succeeded");
                const float denom = std::max(1.0f, std::fabs(ref));
                max_rel = std::max(max_rel, std::fabs(ref - got) / denom);
            }
            std::printf("  [AVX512-VNNI] %-8s max_rel_err=%.6f\n", si::dtype_name(dt), max_rel);
            check(max_rel < 0.02f, "AVX-512 VNNI Q8_1 dot accuracy within 2%");
        }
    }

    // 3. Verify CPU HAL (AVX-512_BF16 prefill + AVX-512_VNNI decode) and Vulkan HAL parity
    //    for all 12 Vulkan-native GGML formats (GEMM decode M=1, GEMM prefill M=6, Embedding).
    si::DeviceRegistry reg;
    check(reg.discover().is_ok(), "DeviceRegistry::discover");
    si::Device* cpu = reg.find_device("cpu:0");
    si::Device* vk = reg.find_device("vulkan:0");
    si::Device* cuda = reg.find_device("cuda:0");
    si::Device* hip = reg.find_device("hip:0");
    si::Device* xpu = reg.find_device("xpu:1") ? reg.find_device("xpu:1") : reg.find_device("xpu:0");
    check(cpu != nullptr, "cpu:0 present");

    const si::DType kAllGpuTested[] = {
        si::DType::Q4_0, si::DType::Q4_1, si::DType::Q5_0, si::DType::Q5_1,
        si::DType::Q8_0, si::DType::IQ4_NL, si::DType::Q2_K, si::DType::Q3_K,
        si::DType::Q4_K, si::DType::Q5_K, si::DType::Q6_K, si::DType::IQ4_XS,
        si::DType::IQ2_XXS, si::DType::IQ2_XS, si::DType::IQ2_S,
        si::DType::IQ3_XXS, si::DType::IQ3_S, si::DType::IQ1_S, si::DType::IQ1_M,
    };

    for (si::DType dt : kAllGpuTested) {
        const bool vk_supports = (dt != si::DType::IQ2_XXS && dt != si::DType::IQ2_XS &&
                                  dt != si::DType::IQ2_S && dt != si::DType::IQ3_XXS &&
                                  dt != si::DType::IQ3_S && dt != si::DType::IQ1_S &&
                                  dt != si::DType::IQ1_M);
        auto w_bytes = make_valid_ggml_matrix(dt, N, K);
        const std::size_t row_bytes = si::dtype_nbytes(dt, K);

        // Compute exact F64 reference C[M_prefill, N] and row norms for scale-invariant error checks.
        std::vector<float> w_f32(static_cast<std::size_t>(N) * K);
        std::vector<float> w_norm(N, 0.0f);
        for (uint32_t j = 0; j < N; ++j) {
            si::dequantize_row(dt, w_bytes.data() + j * row_bytes, w_f32.data() + j * K, K);
            double ns = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                const double v = w_f32[j * K + k];
                ns += v * v;
            }
            w_norm[j] = static_cast<float>(std::sqrt(ns));
        }
        std::vector<float> a_norm(M_prefill, 0.0f);
        for (uint32_t m = 0; m < M_prefill; ++m) {
            double ns = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                const double v = act[m * K + k];
                ns += v * v;
            }
            a_norm[m] = static_cast<float>(std::sqrt(ns));
        }
        std::vector<float> ref_c(static_cast<std::size_t>(M_prefill) * N);
        for (uint32_t m = 0; m < M_prefill; ++m) {
            for (uint32_t j = 0; j < N; ++j) {
                ref_c[m * N + j] = ref_dot_f32(act.data() + m * K, w_f32.data() + j * K, K);
            }
        }

        auto test_device = [&](si::Device* dev, const char* label, float tol_prefill, float tol_decode) {
            auto a_buf = dev->allocate(act.size() * sizeof(float));
            auto b_buf = dev->allocate(w_bytes.size());
            auto c_buf = dev->allocate(ref_c.size() * sizeof(float));
            check(a_buf && b_buf && c_buf, "allocate test buffers");
            check(static_cast<bool>(dev->copy_to_device(**a_buf, 0, act.data(), act.size() * sizeof(float))), "upload A");
            check(static_cast<bool>(dev->copy_to_device(**b_buf, 0, w_bytes.data(), w_bytes.size())), "upload B");

            // Prefill (M=16 -> exercises AVX-512_BF16 on CPU & 4-row tiled Wave32 on Vulkan)
            si::GemmParams gp{};
            gp.M = M_prefill; gp.N = N; gp.K = K;
            gp.trans_b = true; gp.b_dtype = dt;
            check(static_cast<bool>(dev->op_gemm(dev->default_stream(), **a_buf, **b_buf, **c_buf, gp)), "op_gemm prefill");
            check(static_cast<bool>(dev->synchronize()), "sync prefill");
            std::vector<float> out(ref_c.size());
            check(static_cast<bool>(dev->copy_from_device(out.data(), **c_buf, 0, out.size() * sizeof(float))), "download C prefill");
            float max_rel_pre = 0.0f;
            for (uint32_t m = 0; m < M_prefill; ++m) {
                for (uint32_t j = 0; j < N; ++j) {
                    const float denom = std::max(1e-3f, a_norm[m] * w_norm[j]);
                    max_rel_pre = std::max(max_rel_pre, std::fabs(ref_c[m * N + j] - out[m * N + j]) / denom);
                }
            }

            // Decode (M=1 -> exercises AVX-512_VNNI on CPU & Wave32 fast path on Vulkan)
            gp.M = 1;
            check(static_cast<bool>(dev->op_gemm(dev->default_stream(), **a_buf, **b_buf, **c_buf, gp)), "op_gemm decode");
            check(static_cast<bool>(dev->synchronize()), "sync decode");
            std::vector<float> out1(N);
            check(static_cast<bool>(dev->copy_from_device(out1.data(), **c_buf, 0, N * sizeof(float))), "download C decode");
            float max_rel_dec = 0.0f;
            for (uint32_t j = 0; j < N; ++j) {
                const float denom = std::max(1e-3f, a_norm[0] * w_norm[j]);
                max_rel_dec = std::max(max_rel_dec, std::fabs(ref_c[j] - out1[j]) / denom);
            }

            // Embedding lookup (tokens = 3)
            const int32_t ids[3] = {0, 17, static_cast<int32_t>(N - 1)};
            auto id_buf = dev->allocate(sizeof(ids));
            auto emb_buf = dev->allocate(3 * K * sizeof(float));
            check(id_buf && emb_buf, "allocate emb buffers");
            check(static_cast<bool>(dev->copy_to_device(**id_buf, 0, ids, sizeof(ids))), "upload ids");
            si::EmbeddingParams ep{};
            ep.tokens = 3; ep.hidden_dim = K; ep.vocab_size = N; ep.weight_dtype = dt; ep.scale = 1.5f;
            check(static_cast<bool>(dev->op_embedding(dev->default_stream(), **b_buf, **id_buf, **emb_buf, ep)), "op_embedding");
            check(static_cast<bool>(dev->synchronize()), "sync emb");
            std::vector<float> emb_out(3 * K);
            check(static_cast<bool>(dev->copy_from_device(emb_out.data(), **emb_buf, 0, emb_out.size() * sizeof(float))), "download emb");
            float max_emb_diff = 0.0f;
            for (int t = 0; t < 3; ++t) {
                for (uint32_t d = 0; d < K; ++d) {
                    const float ref_v = w_f32[static_cast<std::size_t>(ids[t]) * K + d] * 1.5f;
                    max_emb_diff = std::max(max_emb_diff, std::fabs(ref_v - emb_out[t * K + d]));
                }
            }

            std::printf("  [%-6s] %-8s prefill_rel=%.5f decode_rel=%.5f emb_diff=%.6f\n",
                        label, si::dtype_name(dt), max_rel_pre, max_rel_dec, max_emb_diff);
            check(max_rel_pre < tol_prefill, "prefill parity");
            check(max_rel_dec < tol_decode, "decode parity");
            check(max_emb_diff < 1e-4f, "embedding parity");
        };

        test_device(cpu, "cpu:0", 5e-3f, 5e-3f);
        if (vk && vk_supports) {
            test_device(vk, "vk:0", 1e-4f, 1e-4f);
        }
        if (cuda) {
            test_device(cuda, "cuda:0", 5e-3f, 5e-3f);
        }
        if (hip) {
            test_device(hip, "hip:0", 5e-3f, 5e-3f);
        }
        if (xpu) {
            test_device(xpu, xpu->info().id.c_str(), 1e-4f, 1e-4f);
        }
    }


    // 4. Verify large-batch double-buffered WMMA prefill (M=20 > 16, boundary N=132, K=512).
    if (vk) {
        const uint32_t Ml = 20, Nl = 132, Kl = 512;
        std::vector<float> act_l(static_cast<std::size_t>(Ml) * Kl);
        for (std::size_t i = 0; i < act_l.size(); ++i) {
            act_l[i] = std::sin(static_cast<float>(i) * 0.013f) * 0.6f;
        }
        std::vector<float> a_norm_l(Ml, 0.0f);
        for (uint32_t m = 0; m < Ml; ++m) {
            double ns = 0.0;
            for (uint32_t k = 0; k < Kl; ++k) ns += static_cast<double>(act_l[m * Kl + k]) * act_l[m * Kl + k];
            a_norm_l[m] = static_cast<float>(std::sqrt(ns));
        }
        auto a_buf = vk->allocate(act_l.size() * sizeof(float));
        auto c_buf = vk->allocate(static_cast<std::size_t>(Ml) * Nl * sizeof(float));
        check(a_buf && c_buf, "allocate WMMA M=20 buffers");
        check(static_cast<bool>(vk->copy_to_device(**a_buf, 0, act_l.data(), act_l.size() * sizeof(float))), "upload A M=20");

        const si::DType kWmmaLarge[] = { si::DType::Q8_0, si::DType::Q4_K, si::DType::Q6_K, si::DType::Q4_0, si::DType::Q5_K };
        for (si::DType dt : kWmmaLarge) {
            auto w_bytes = make_valid_ggml_matrix(dt, Nl, Kl);
            const std::size_t rb = si::dtype_nbytes(dt, Kl);
            std::vector<float> w_f32(static_cast<std::size_t>(Nl) * Kl);
            std::vector<float> w_norm(Nl, 0.0f);
            for (uint32_t j = 0; j < Nl; ++j) {
                si::dequantize_row(dt, w_bytes.data() + j * rb, w_f32.data() + j * Kl, Kl);
                double ns = 0.0;
                for (uint32_t k = 0; k < Kl; ++k) ns += static_cast<double>(w_f32[j * Kl + k]) * w_f32[j * Kl + k];
                w_norm[j] = static_cast<float>(std::sqrt(ns));
            }
            auto b_buf = vk->allocate(w_bytes.size());
            check(static_cast<bool>(b_buf), "allocate B M=20");
            check(static_cast<bool>(vk->copy_to_device(**b_buf, 0, w_bytes.data(), w_bytes.size())), "upload B M=20");

            si::GemmParams gp{};
            gp.M = Ml; gp.N = Nl; gp.K = Kl; gp.trans_b = true; gp.b_dtype = dt;
            check(static_cast<bool>(vk->op_gemm(vk->default_stream(), **a_buf, **b_buf, **c_buf, gp)), "vk WMMA M=20");
            check(static_cast<bool>(vk->synchronize()), "vk sync M=20");
            std::vector<float> out(static_cast<std::size_t>(Ml) * Nl);
            check(static_cast<bool>(vk->copy_from_device(out.data(), **c_buf, 0, out.size() * sizeof(float))), "download C M=20");
            float max_rel = 0.0f;
            for (uint32_t m = 0; m < Ml; ++m) {
                for (uint32_t j = 0; j < Nl; ++j) {
                    const float ref = ref_dot_f32(act_l.data() + m * Kl, w_f32.data() + j * Kl, Kl);
                    const float denom = std::max(1e-3f, a_norm_l[m] * w_norm[j]);
                    max_rel = std::max(max_rel, std::fabs(ref - out[m * Nl + j]) / denom);
                }
            }
            std::printf("  [vk:0 M=20] %-8s prefill_rel=%.5f\n", si::dtype_name(dt), max_rel);
            check(max_rel < 5e-4f, "WMMA M=20 double-buffered parity");
        }
    }


    // 5. Verify M=5 coalesced multi-row Wave32 GEMV (Q8_0, Q4_K, Q6_K) & fused QKV decode (M=1).
    if (vk) {
        const uint32_t Mm = 5, Nm = 64, Km = 512;
        std::vector<float> act_m(static_cast<std::size_t>(Mm) * Km);
        for (std::size_t i = 0; i < act_m.size(); ++i) act_m[i] = std::sin(static_cast<float>(i) * 0.019f) * 0.6f;
        std::vector<float> a_norm_m(Mm, 0.0f);
        for (uint32_t m = 0; m < Mm; ++m) {
            double ns = 0.0;
            for (uint32_t k = 0; k < Km; ++k) ns += static_cast<double>(act_m[m * Km + k]) * act_m[m * Km + k];
            a_norm_m[m] = static_cast<float>(std::sqrt(ns));
        }
        auto a_buf = vk->allocate(act_m.size() * sizeof(float));
        auto c_buf = vk->allocate(static_cast<std::size_t>(Mm) * Nm * sizeof(float));
        check(a_buf && c_buf, "allocate M=5 mrow buffers");
        check(static_cast<bool>(vk->copy_to_device(**a_buf, 0, act_m.data(), act_m.size() * sizeof(float))), "upload A M=5");

        const si::DType kMrow[] = { si::DType::Q8_0, si::DType::Q4_K, si::DType::Q6_K };
        for (si::DType dt : kMrow) {
            auto w_bytes = make_valid_ggml_matrix(dt, Nm, Km);
            const std::size_t rb = si::dtype_nbytes(dt, Km);
            std::vector<float> w_f32(static_cast<std::size_t>(Nm) * Km);
            std::vector<float> w_norm(Nm, 0.0f);
            for (uint32_t j = 0; j < Nm; ++j) {
                si::dequantize_row(dt, w_bytes.data() + j * rb, w_f32.data() + j * Km, Km);
                double ns = 0.0;
                for (uint32_t k = 0; k < Km; ++k) ns += static_cast<double>(w_f32[j * Km + k]) * w_f32[j * Km + k];
                w_norm[j] = static_cast<float>(std::sqrt(ns));
            }
            auto b_buf = vk->allocate(w_bytes.size());
            check(static_cast<bool>(b_buf), "allocate B M=5");
            check(static_cast<bool>(vk->copy_to_device(**b_buf, 0, w_bytes.data(), w_bytes.size())), "upload B M=5");

            si::GemmParams gp{};
            gp.M = Mm; gp.N = Nm; gp.K = Km; gp.trans_b = true; gp.b_dtype = dt;
            check(static_cast<bool>(vk->op_gemm(vk->default_stream(), **a_buf, **b_buf, **c_buf, gp)), "vk M=5 mrow");
            check(static_cast<bool>(vk->synchronize()), "vk sync M=5");
            std::vector<float> out(static_cast<std::size_t>(Mm) * Nm);
            check(static_cast<bool>(vk->copy_from_device(out.data(), **c_buf, 0, out.size() * sizeof(float))), "download C M=5");
            float max_rel = 0.0f;
            for (uint32_t m = 0; m < Mm; ++m) {
                for (uint32_t j = 0; j < Nm; ++j) {
                    const float ref = ref_dot_f32(act_m.data() + m * Km, w_f32.data() + j * Km, Km);
                    const float denom = std::max(1e-3f, a_norm_m[m] * w_norm[j]);
                    max_rel = std::max(max_rel, std::fabs(ref - out[m * Nm + j]) / denom);
                }
            }
            std::printf("  [vk:0 M=5 ] %-8s mrow_rel=%.5f\n", si::dtype_name(dt), max_rel);
            check(max_rel < 5e-4f, "Wave32 M=5 multi-row parity");
        }

        // Verify fused QKV decode (Q8_0 uniform, Q4_K uniform, and Q4_K+Q4_K+Q6_K mixed!)
        struct QkvCase { const char* name; si::DType qdt, kdt, vdt; };
        const QkvCase kQkvCases[] = {
            {"q8_0", si::DType::Q8_0, si::DType::Q8_0, si::DType::Q8_0},
            {"q4_k", si::DType::Q4_K, si::DType::Q4_K, si::DType::Q4_K},
            {"q4k+q6k", si::DType::Q4_K, si::DType::Q4_K, si::DType::Q6_K},
        };
        const uint32_t Qd = 64, KVd = 32;
        auto q_out = vk->allocate(Qd * sizeof(float));
        auto k_out = vk->allocate(KVd * sizeof(float));
        auto v_out = vk->allocate(KVd * sizeof(float));
        check(q_out && k_out && v_out, "allocate fused QKV outputs");
        for (const auto& tc : kQkvCases) {
            auto wq_b = make_valid_ggml_matrix(tc.qdt, Qd, Km);
            auto wk_b = make_valid_ggml_matrix(tc.kdt, KVd, Km);
            auto wv_b = make_valid_ggml_matrix(tc.vdt, KVd, Km);
            auto wq_dev = vk->allocate(wq_b.size());
            auto wk_dev = vk->allocate(wk_b.size());
            auto wv_dev = vk->allocate(wv_b.size());
            check(wq_dev && wk_dev && wv_dev, "allocate fused QKV weights");
            check(static_cast<bool>(vk->copy_to_device(**wq_dev, 0, wq_b.data(), wq_b.size())), "up wq");
            check(static_cast<bool>(vk->copy_to_device(**wk_dev, 0, wk_b.data(), wk_b.size())), "up wk");
            check(static_cast<bool>(vk->copy_to_device(**wv_dev, 0, wv_b.data(), wv_b.size())), "up wv");
            check(static_cast<bool>(vk->op_fused_qkv(vk->default_stream(), **a_buf, **wq_dev, **wk_dev, **wv_dev,
                                                     **q_out, **k_out, **v_out, 1u, Qd, KVd, Km,
                                                     tc.qdt, tc.kdt, tc.vdt)), "vk op_fused_qkv");
            check(static_cast<bool>(vk->synchronize()), "vk sync fused_qkv");
            std::vector<float> qh(Qd), kh(KVd), vh(KVd);
            check(static_cast<bool>(vk->copy_from_device(qh.data(), **q_out, 0, Qd * sizeof(float))), "dl q");
            check(static_cast<bool>(vk->copy_from_device(kh.data(), **k_out, 0, KVd * sizeof(float))), "dl k");
            check(static_cast<bool>(vk->copy_from_device(vh.data(), **v_out, 0, KVd * sizeof(float))), "dl v");
            auto check_mat = [&](si::DType dt, const std::vector<uint8_t>& wb, const std::vector<float>& got, uint32_t rows) {
                const std::size_t rb = si::dtype_nbytes(dt, Km);
                std::vector<float> wf(Km);
                float max_rel = 0.0f;
                for (uint32_t j = 0; j < rows; ++j) {
                    si::dequantize_row(dt, wb.data() + j * rb, wf.data(), Km);
                    double ns = 0.0;
                    for (uint32_t k = 0; k < Km; ++k) ns += static_cast<double>(wf[k]) * wf[k];
                    const float ref = ref_dot_f32(act_m.data(), wf.data(), Km);
                    const float denom = std::max(1e-3f, a_norm_m[0] * static_cast<float>(std::sqrt(ns)));
                    max_rel = std::max(max_rel, std::fabs(ref - got[j]) / denom);
                }
                return max_rel;
            };
            const float rq = check_mat(tc.qdt, wq_b, qh, Qd);
            const float rk = check_mat(tc.kdt, wk_b, kh, KVd);
            const float rv = check_mat(tc.vdt, wv_b, vh, KVd);
            std::printf("  [vk:0 QKV ] %-8s q_rel=%.5f k_rel=%.5f v_rel=%.5f\n", tc.name, rq, rk, rv);
            check(rq < 1e-4f && rk < 1e-4f && rv < 1e-4f, "fused QKV parity");
        }
    }

    // Regression test: verify register-constant IQ4_NL LUT matches canonical table for all 16 indices.
    {
        static constexpr int8_t kRefIq4Nl[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
        };
        for (uint32_t i = 0; i < 16u; ++i) {
            const int8_t got = static_cast<int8_t>(rad_ggml_iq4nl_lut_u8(i));
            check(got == kRefIq4Nl[i], "rad_ggml_iq4nl_lut_u8 exact match");
        }
    }

    // Optional ROCm HIP (hip:0) Q4_K 2-row decode GEMV (N>=1024) & RDNA3 WMMA prefill (M=72) parity vs exact F32
    {
        si::DeviceRegistry reg;
        if (reg.discover().is_ok()) {
            if (si::Device* hip = reg.find_device("hip:0"); hip != nullptr) {
                const uint32_t K = 512;
                const std::size_t rb = si::dtype_nbytes(si::DType::Q4_K, K);
                for (auto [M, N] : std::vector<std::pair<uint32_t, uint32_t>>{{1u, 1088u}, {72u, 192u}}) {
                    std::vector<float> ha(static_cast<std::size_t>(M) * K);
                    for (std::size_t i = 0; i < ha.size(); ++i)
                        ha[i] = static_cast<float>(static_cast<int>((i * 17 + 3) % 21) - 10) * 0.04f;
                    std::vector<uint8_t> hb(static_cast<std::size_t>(N) * rb);
                    for (uint32_t r = 0; r < N; ++r) {
                        for (uint32_t blk = 0; blk < K / 256u; ++blk) {
                            uint8_t* pb = hb.data() + static_cast<std::size_t>(r) * rb + blk * 144u;
                            pb[0] = 0x00; pb[1] = 0x30; // d = 0.125
                            pb[2] = 0x00; pb[3] = 0x2C; // dmin = 0.0625
                            for (uint32_t s_i = 0; s_i < 12u; ++s_i) pb[4 + s_i] = static_cast<uint8_t>((r + blk + s_i * 5) & 0x3Fu);
                            for (uint32_t q_i = 0; q_i < 128u; ++q_i) pb[16 + q_i] = static_cast<uint8_t>((r * 3 + q_i * 7) & 0xFFu);
                        }
                    }
                    std::vector<float> b_f32(static_cast<std::size_t>(N) * K);
                    for (uint32_t r = 0; r < N; ++r) {
                        si::dequantize_row(si::DType::Q4_K, hb.data() + static_cast<std::size_t>(r) * rb,
                                           b_f32.data() + static_cast<std::size_t>(r) * K, K);
                    }
                    std::vector<float> ref(static_cast<std::size_t>(M) * N, 0.0f);
                    for (uint32_t m = 0; m < M; ++m) {
                        for (uint32_t n = 0; n < N; ++n) {
                            double acc = 0.0;
                            for (uint32_t k = 0; k < K; ++k) {
                                acc += static_cast<double>(ha[static_cast<std::size_t>(m) * K + k]) *
                                       static_cast<double>(b_f32[static_cast<std::size_t>(n) * K + k]);
                            }
                            ref[static_cast<std::size_t>(m) * N + n] = static_cast<float>(acc);
                        }
                    }

                    auto da_h = *hip->allocate(ha.size() * sizeof(float));
                    auto db_h = *hip->allocate(hb.size());
                    auto dc_h = *hip->allocate(static_cast<std::size_t>(M) * N * sizeof(float));
                    check(hip->copy_to_device(*da_h, 0, ha.data(), ha.size() * sizeof(float)).is_ok(), "hip q4k a");
                    check(hip->copy_to_device(*db_h, 0, hb.data(), hb.size()).is_ok(), "hip q4k b");
                    check(hip->op_gemm(hip->default_stream(), *da_h, *db_h, *dc_h,
                                       {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = si::DType::Q4_K}).is_ok(), "hip q4k gemm");
                    check(hip->synchronize().is_ok(), "hip q4k sync");

                    std::vector<float> got(static_cast<std::size_t>(M) * N);
                    check(hip->copy_from_device(got.data(), *dc_h, 0, got.size() * sizeof(float)).is_ok(), "hip q4k d2h");
                    float max_diff = 0.0f, max_ref = 1e-6f;
                    for (std::size_t i = 0; i < got.size(); ++i) {
                        max_diff = std::max(max_diff, std::fabs(got[i] - ref[i]));
                        max_ref = std::max(max_ref, std::fabs(ref[i]));
                    }
                    const float rel = max_diff / max_ref;
                    std::printf("  [hip:0 Q4K] %ux%ux%u exact_f32_rel=%.6f (max_diff=%.6f)\n", M, N, K, rel, max_diff);
                    check(rel < 0.005f, "hip:0 Q4_K parity vs exact F32");
                }

                // hip:0 double-buffered RDNA3 WMMA (Q8_0 & Q6_K) parity vs exact F32
                for (si::DType dt : {si::DType::Q8_0, si::DType::Q6_K}) {
                    const uint32_t M = 68, N = 192;
                    const std::size_t rb_dt = si::dtype_nbytes(dt, K);
                    std::vector<float> ha(static_cast<std::size_t>(M) * K);
                    for (std::size_t i = 0; i < ha.size(); ++i)
                        ha[i] = static_cast<float>(static_cast<int>((i * 13 + 7) % 19) - 9) * 0.03f;
                    std::vector<uint8_t> hb(static_cast<std::size_t>(N) * rb_dt);
                    for (uint32_t r = 0; r < N; ++r) {
                        if (dt == si::DType::Q8_0) {
                            for (uint32_t blk = 0; blk < K / 32u; ++blk) {
                                uint8_t* pb = hb.data() + static_cast<std::size_t>(r) * rb_dt + blk * 34u;
                                pb[0] = 0x00; pb[1] = 0x30; // 0.125
                                for (uint32_t j = 0; j < 32u; ++j)
                                    pb[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(((r * 5 + blk * 11 + j * 3) % 23) - 11));
                            }
                        } else {
                            for (uint32_t blk = 0; blk < K / 256u; ++blk) {
                                uint8_t* pb = hb.data() + static_cast<std::size_t>(r) * rb_dt + blk * 210u;
                                for (uint32_t j = 0; j < 128u; ++j) pb[j] = static_cast<uint8_t>((r * 3 + j * 7 + blk) & 0xFFu);
                                for (uint32_t j = 0; j < 64u; ++j)  pb[128 + j] = static_cast<uint8_t>((r * 5 + j * 11 + blk) & 0xFFu);
                                for (uint32_t j = 0; j < 16u; ++j)  pb[192 + j] = static_cast<uint8_t>(static_cast<int8_t>(((r + j * 3 + blk) % 15) - 7));
                                pb[208] = 0x00; pb[209] = 0x2C; // 0.0625
                            }
                        }
                    }
                    std::vector<float> b_f32(static_cast<std::size_t>(N) * K);
                    for (uint32_t r = 0; r < N; ++r)
                        si::dequantize_row(dt, hb.data() + static_cast<std::size_t>(r) * rb_dt, b_f32.data() + static_cast<std::size_t>(r) * K, K);
                    std::vector<float> ref(static_cast<std::size_t>(M) * N, 0.0f);
                    for (uint32_t m = 0; m < M; ++m)
                        for (uint32_t n = 0; n < N; ++n) {
                            double acc = 0.0;
                            for (uint32_t k = 0; k < K; ++k)
                                acc += static_cast<double>(ha[static_cast<std::size_t>(m) * K + k]) * b_f32[static_cast<std::size_t>(n) * K + k];
                            ref[static_cast<std::size_t>(m) * N + n] = static_cast<float>(acc);
                        }
                    auto da_h = *hip->allocate(ha.size() * sizeof(float));
                    auto db_h = *hip->allocate(hb.size());
                    auto dc_h = *hip->allocate(ref.size() * sizeof(float));
                    check(hip->copy_to_device(*da_h, 0, ha.data(), ha.size() * sizeof(float)).is_ok(), "hip wmma a");
                    check(hip->copy_to_device(*db_h, 0, hb.data(), hb.size()).is_ok(), "hip wmma b");
                    check(hip->op_gemm(hip->default_stream(), *da_h, *db_h, *dc_h,
                                       {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = dt}).is_ok(), "hip wmma gemm");
                    check(hip->synchronize().is_ok(), "hip wmma sync");
                    std::vector<float> got(ref.size());
                    check(hip->copy_from_device(got.data(), *dc_h, 0, got.size() * sizeof(float)).is_ok(), "hip wmma d2h");
                    float max_diff = 0.0f, max_ref = 1e-6f;
                    for (std::size_t i = 0; i < got.size(); ++i) {
                        max_diff = std::max(max_diff, std::fabs(got[i] - ref[i]));
                        max_ref = std::max(max_ref, std::fabs(ref[i]));
                    }
                    const float rel = max_diff / max_ref;
                    std::printf("  [hip:0 %-4s] %ux%ux%u exact_f32_rel=%.6f\n", si::dtype_name(dt), M, N, K, rel);
                    check(rel < 0.005f, "hip:0 Q8_0/Q6_K WMMA parity vs exact F32");
                }

                // hip:0 op_add_rmsnorm parity vs exact F32
                {
                    const uint32_t R = 4, C = 512;
                    std::vector<float> ha(R * C), hb(R * C), hw(C);
                    for (uint32_t i = 0; i < R * C; ++i) {
                        ha[i] = static_cast<float>(static_cast<int>((i * 11 + 3) % 17) - 8) * 0.05f;
                        hb[i] = static_cast<float>(static_cast<int>((i * 7 + 5) % 13) - 6) * 0.04f;
                    }
                    for (uint32_t c = 0; c < C; ++c) hw[c] = 0.5f + 0.01f * static_cast<float>(c % 29u);
                    auto da = *hip->allocate(ha.size() * sizeof(float));
                    auto db = *hip->allocate(hb.size() * sizeof(float));
                    auto dw = *hip->allocate(hw.size() * sizeof(float));
                    auto dh = *hip->allocate(ha.size() * sizeof(float));
                    auto dy = *hip->allocate(ha.size() * sizeof(float));
                    check(hip->copy_to_device(*da, 0, ha.data(), ha.size() * sizeof(float)).is_ok(), "add_rms a");
                    check(hip->copy_to_device(*db, 0, hb.data(), hb.size() * sizeof(float)).is_ok(), "add_rms b");
                    check(hip->copy_to_device(*dw, 0, hw.data(), hw.size() * sizeof(float)).is_ok(), "add_rms w");
                    check(hip->op_add_rmsnorm(hip->default_stream(), *da, *db, *dw, *dh, *dy,
                                              {.rows = R, .cols = C, .eps = 1e-6f, .add_one = false}).is_ok(), "hip op_add_rmsnorm");
                    check(hip->synchronize().is_ok(), "add_rms sync");
                    std::vector<float> gh(R * C), gy(R * C);
                    check(hip->copy_from_device(gh.data(), *dh, 0, gh.size() * sizeof(float)).is_ok(), "add_rms dh");
                    check(hip->copy_from_device(gy.data(), *dy, 0, gy.size() * sizeof(float)).is_ok(), "add_rms dy");
                    float md_h = 0.0f, md_y = 0.0f;
                    for (uint32_t r = 0; r < R; ++r) {
                        double ss = 0.0;
                        for (uint32_t c = 0; c < C; ++c) {
                            const float h = ha[r * C + c] + hb[r * C + c];
                            md_h = std::max(md_h, std::fabs(gh[r * C + c] - h));
                            ss += static_cast<double>(h) * h;
                        }
                        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / C) + 1e-6f);
                        for (uint32_t c = 0; c < C; ++c) {
                            const float ref_y = (ha[r * C + c] + hb[r * C + c]) * inv * hw[c];
                            md_y = std::max(md_y, std::fabs(gy[r * C + c] - ref_y));
                        }
                    }
                    std::printf("  [hip:0 ARMS] max_h_diff=%.6f max_y_diff=%.6f\n", md_h, md_y);
                    check(md_h < 1e-5f && md_y < 1e-4f, "hip:0 op_add_rmsnorm parity");
                }

                // hip:0 op_fused_gate_up_silu (Q4_K & Q8_0) + op_fused_qkv (Q4_K+Q6_K & Q8_0) parity
                {
                    const uint32_t H = 512, FF = 128, Qd = 128, KVd = 64;
                    std::vector<float> hx(H);
                    for (uint32_t i = 0; i < H; ++i) hx[i] = static_cast<float>(static_cast<int>((i * 19 + 1) % 23) - 11) * 0.03f;
                    auto dx = *hip->allocate(hx.size() * sizeof(float));
                    check(hip->copy_to_device(*dx, 0, hx.data(), hx.size() * sizeof(float)).is_ok(), "hip fused x");

                    auto make_q = [&](si::DType dt, uint32_t rows, uint32_t seed) {
                        const std::size_t rbytes = si::dtype_nbytes(dt, H);
                        std::vector<uint8_t> buf(static_cast<std::size_t>(rows) * rbytes);
                        for (uint32_t r = 0; r < rows; ++r) {
                            if (dt == si::DType::Q4_K) {
                                for (uint32_t blk = 0; blk < H / 256u; ++blk) {
                                    uint8_t* pb = buf.data() + static_cast<std::size_t>(r) * rbytes + blk * 144u;
                                    pb[0] = 0x00; pb[1] = 0x30; pb[2] = 0x00; pb[3] = 0x2C;
                                    for (uint32_t i = 0; i < 12u; ++i) pb[4 + i] = static_cast<uint8_t>((r + blk + seed + i * 3) & 0x3Fu);
                                    for (uint32_t i = 0; i < 128u; ++i) pb[16 + i] = static_cast<uint8_t>((r * 5 + i * 7 + seed) & 0xFFu);
                                }
                            } else if (dt == si::DType::Q8_0) {
                                for (uint32_t blk = 0; blk < H / 32u; ++blk) {
                                    uint8_t* pb = buf.data() + static_cast<std::size_t>(r) * rbytes + blk * 34u;
                                    pb[0] = 0x00; pb[1] = 0x30;
                                    for (uint32_t i = 0; i < 32u; ++i)
                                        pb[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(((r * 3 + blk * 7 + i * 5 + seed) % 21) - 10));
                                }
                            } else {
                                for (uint32_t blk = 0; blk < H / 256u; ++blk) {
                                    uint8_t* pb = buf.data() + static_cast<std::size_t>(r) * rbytes + blk * 210u;
                                    for (uint32_t i = 0; i < 128u; ++i) pb[i] = static_cast<uint8_t>((r * 3 + i * 5 + seed) & 0xFFu);
                                    for (uint32_t i = 0; i < 64u; ++i)  pb[128 + i] = static_cast<uint8_t>((r * 7 + i * 3 + seed) & 0xFFu);
                                    for (uint32_t i = 0; i < 16u; ++i)  pb[192 + i] = static_cast<uint8_t>(static_cast<int8_t>(((r + i * 3 + seed) % 13) - 6));
                                    pb[208] = 0x00; pb[209] = 0x2C;
                                }
                            }
                        }
                        return buf;
                    };
                    auto dot_rows = [&](si::DType dt, const std::vector<uint8_t>& w, uint32_t rows) {
                        const std::size_t rbytes = si::dtype_nbytes(dt, H);
                        std::vector<float> out(rows), wf(H);
                        for (uint32_t r = 0; r < rows; ++r) {
                            si::dequantize_row(dt, w.data() + static_cast<std::size_t>(r) * rbytes, wf.data(), H);
                            double acc = 0.0;
                            for (uint32_t k = 0; k < H; ++k) acc += static_cast<double>(hx[k]) * wf[k];
                            out[r] = static_cast<float>(acc);
                        }
                        return out;
                    };

                    for (si::DType dt : {si::DType::Q4_K, si::DType::Q8_0}) {
                        auto wg = make_q(dt, FF, 11u), wu = make_q(dt, FF, 29u);
                        auto dwg = *hip->allocate(wg.size()), dwu = *hip->allocate(wu.size());
                        auto dact = *hip->allocate(FF * sizeof(float));
                        auto dref_g = *hip->allocate(FF * sizeof(float)), dref_u = *hip->allocate(FF * sizeof(float));
                        check(hip->copy_to_device(*dwg, 0, wg.data(), wg.size()).is_ok(), "hip fgu wg");
                        check(hip->copy_to_device(*dwu, 0, wu.data(), wu.size()).is_ok(), "hip fgu wu");
                        check(hip->op_fused_gate_up_silu(hip->default_stream(), *dx, *dwg, *dwu, *dact, 1u, FF, H, dt, dt, false).is_ok(), "hip fgu");
                        // Unfused reference on hip:0 (matches Q8_1 activation quant exactly for Q8_0!)
                        check(hip->op_gemm(hip->default_stream(), *dx, *dwg, *dref_g, {.M = 1u, .N = FF, .K = H, .trans_b = true, .b_dtype = dt}).is_ok(), "hip fgu ref g");
                        check(hip->op_gemm(hip->default_stream(), *dx, *dwu, *dref_u, {.M = 1u, .N = FF, .K = H, .trans_b = true, .b_dtype = dt}).is_ok(), "hip fgu ref u");
                        check(hip->synchronize().is_ok(), "hip fgu sync");
                        std::vector<float> got(FF), ug(FF), uu(FF);
                        check(hip->copy_from_device(got.data(), *dact, 0, FF * sizeof(float)).is_ok(), "hip fgu d2h");
                        check(hip->copy_from_device(ug.data(), *dref_g, 0, FF * sizeof(float)).is_ok(), "hip fgu rg");
                        check(hip->copy_from_device(uu.data(), *dref_u, 0, FF * sizeof(float)).is_ok(), "hip fgu ru");
                        float md_unfused = 0.0f, mr = 1e-6f;
                        for (uint32_t i = 0; i < FF; ++i) {
                            const float ref_v = (ug[i] / (1.0f + std::exp(-ug[i]))) * uu[i];
                            md_unfused = std::max(md_unfused, std::fabs(got[i] - ref_v));
                            mr = std::max(mr, std::fabs(ref_v));
                        }
                        // Also check Q4_K against exact F32 (direct float4 kernel has zero activation quant noise)
                        float rel_f32 = 0.0f;
                        if (dt == si::DType::Q4_K) {
                            auto rg = dot_rows(dt, wg, FF), ru = dot_rows(dt, wu, FF);
                            float md = 0.0f;
                            for (uint32_t i = 0; i < FF; ++i) {
                                const float ref_v = (rg[i] / (1.0f + std::exp(-rg[i]))) * ru[i];
                                md = std::max(md, std::fabs(got[i] - ref_v));
                            }
                            rel_f32 = md / mr;
                        }
                        std::printf("  [hip:0 FGU ] %-4s vs_unfused_rel=%.6f vs_f32_rel=%.6f\n", si::dtype_name(dt), md_unfused / mr, rel_f32);
                        check((md_unfused / mr) < 1e-4f && rel_f32 < 1e-4f, "hip:0 op_fused_gate_up_silu parity");
                    }

                    struct QkvCase { si::DType qdt, kdt, vdt; const char* tag; };
                    for (QkvCase tc : std::vector<QkvCase>{
                             {si::DType::Q4_K, si::DType::Q4_K, si::DType::Q6_K, "Q4K+Q6K"},
                             {si::DType::Q8_0, si::DType::Q8_0, si::DType::Q8_0, "Q8_0"}}) {
                        auto wq = make_q(tc.qdt, Qd, 3u), wk = make_q(tc.kdt, KVd, 17u), wv = make_q(tc.vdt, KVd, 41u);
                        auto dwq = *hip->allocate(wq.size()), dwk = *hip->allocate(wk.size()), dwv = *hip->allocate(wv.size());
                        auto dq = *hip->allocate(Qd * sizeof(float)), dk = *hip->allocate(KVd * sizeof(float)), dv = *hip->allocate(KVd * sizeof(float));
                        auto drq = *hip->allocate(Qd * sizeof(float)), drk = *hip->allocate(KVd * sizeof(float)), drv = *hip->allocate(KVd * sizeof(float));
                        check(hip->copy_to_device(*dwq, 0, wq.data(), wq.size()).is_ok(), "hip qkv wq");
                        check(hip->copy_to_device(*dwk, 0, wk.data(), wk.size()).is_ok(), "hip qkv wk");
                        check(hip->copy_to_device(*dwv, 0, wv.data(), wv.size()).is_ok(), "hip qkv wv");
                        check(hip->op_fused_qkv(hip->default_stream(), *dx, *dwq, *dwk, *dwv, *dq, *dk, *dv,
                                                1u, Qd, KVd, H, tc.qdt, tc.kdt, tc.vdt).is_ok(), "hip fqkv");
                        check(hip->op_gemm(hip->default_stream(), *dx, *dwq, *drq, {.M = 1u, .N = Qd, .K = H, .trans_b = true, .b_dtype = tc.qdt}).is_ok(), "hip qkv rq");
                        check(hip->op_gemm(hip->default_stream(), *dx, *dwk, *drk, {.M = 1u, .N = KVd, .K = H, .trans_b = true, .b_dtype = tc.kdt}).is_ok(), "hip qkv rk");
                        check(hip->op_gemm(hip->default_stream(), *dx, *dwv, *drv, {.M = 1u, .N = KVd, .K = H, .trans_b = true, .b_dtype = tc.vdt}).is_ok(), "hip qkv rv");
                        check(hip->synchronize().is_ok(), "hip fqkv sync");
                        std::vector<float> gq(Qd), gk(KVd), gv(KVd), rq_v(Qd), rk_v(KVd), rv_v(KVd);
                        check(hip->copy_from_device(gq.data(), *dq, 0, gq.size() * sizeof(float)).is_ok(), "hip qkv dq");
                        check(hip->copy_from_device(gk.data(), *dk, 0, gk.size() * sizeof(float)).is_ok(), "hip qkv dk");
                        check(hip->copy_from_device(gv.data(), *dv, 0, gv.size() * sizeof(float)).is_ok(), "hip qkv dv");
                        check(hip->copy_from_device(rq_v.data(), *drq, 0, rq_v.size() * sizeof(float)).is_ok(), "hip qkv drq");
                        check(hip->copy_from_device(rk_v.data(), *drk, 0, rk_v.size() * sizeof(float)).is_ok(), "hip qkv drk");
                        check(hip->copy_from_device(rv_v.data(), *drv, 0, rv_v.size() * sizeof(float)).is_ok(), "hip qkv drv");
                        auto rel_err = [&](const std::vector<float>& g, const std::vector<float>& r) {
                            float md = 0.0f, mr = 1e-6f;
                            for (std::size_t i = 0; i < g.size(); ++i) {
                                md = std::max(md, std::fabs(g[i] - r[i]));
                                mr = std::max(mr, std::fabs(r[i]));
                            }
                            return md / mr;
                        };
                        const float rq = rel_err(gq, tc.qdt == si::DType::Q4_K ? dot_rows(tc.qdt, wq, Qd) : rq_v);
                        const float rk = rel_err(gk, tc.kdt == si::DType::Q4_K ? dot_rows(tc.kdt, wk, KVd) : rk_v);
                        const float rv = rel_err(gv, tc.vdt == si::DType::Q6_K ? dot_rows(tc.vdt, wv, KVd) : rv_v);
                        std::printf("  [hip:0 QKV ] %-7s q=%.6f k=%.6f v=%.6f\n", tc.tag, rq, rk, rv);
                        check(rq < 1e-4f && rk < 1e-4f && rv < 1e-4f, "hip:0 op_fused_qkv parity");
                    }
                }

                // hip:0 op_attention parity (k_attention_splitk_gqa decode + k_attention_prefill_wmma prefill vs cpu:0)
                if (si::Device* cpu = reg.find_device("cpu:0"); cpu != nullptr) {
                    const uint32_t NH = 16, NKV = 4, HD = 128;
                    for (auto [sq, skv, pos] : std::vector<std::tuple<uint32_t, uint32_t, uint32_t>>{
                             {1u, 72u, 71u}, {64u, 64u, 0u}}) {
                        std::vector<float> qh(static_cast<std::size_t>(sq) * NH * HD);
                        std::vector<float> kh(static_cast<std::size_t>(skv) * NKV * HD);
                        std::vector<float> vh(static_cast<std::size_t>(skv) * NKV * HD);
                        for (std::size_t i = 0; i < qh.size(); ++i) qh[i] = static_cast<float>(static_cast<int>((i * 13 + 3) % 19) - 9) * 0.04f;
                        for (std::size_t i = 0; i < kh.size(); ++i) kh[i] = static_cast<float>(static_cast<int>((i * 17 + 7) % 21) - 10) * 0.03f;
                        for (std::size_t i = 0; i < vh.size(); ++i) vh[i] = static_cast<float>(static_cast<int>((i * 23 + 5) % 17) - 8) * 0.03f;

                        auto cq = *cpu->allocate(qh.size() * sizeof(float)), ck = *cpu->allocate(kh.size() * sizeof(float)),
                             cv = *cpu->allocate(vh.size() * sizeof(float)), co = *cpu->allocate(qh.size() * sizeof(float));
                        check(cpu->copy_to_device(*cq, 0, qh.data(), qh.size() * sizeof(float)).is_ok(), "attn cq");
                        check(cpu->copy_to_device(*ck, 0, kh.data(), kh.size() * sizeof(float)).is_ok(), "attn ck");
                        check(cpu->copy_to_device(*cv, 0, vh.data(), vh.size() * sizeof(float)).is_ok(), "attn cv");
                        const si::AttentionParams ap{.seq_q = sq, .seq_kv = skv, .n_heads = NH, .n_kv_heads = NKV,
                                                     .head_dim = HD, .pos_offset = pos, .causal = true, .kv_dtype = si::KVDType::F32};
                        check(cpu->op_attention(cpu->default_stream(), *cq, *ck, *cv, *co, ap).is_ok(), "attn cpu");
                        std::vector<float> ref(qh.size());
                        check(cpu->copy_from_device(ref.data(), *co, 0, ref.size() * sizeof(float)).is_ok(), "attn cpu out");

                        auto hq = *hip->allocate(qh.size() * sizeof(float)), hk = *hip->allocate(kh.size() * sizeof(float)),
                             hv = *hip->allocate(vh.size() * sizeof(float)), ho = *hip->allocate(qh.size() * sizeof(float));
                        check(hip->copy_to_device(*hq, 0, qh.data(), qh.size() * sizeof(float)).is_ok(), "attn hq");
                        check(hip->copy_to_device(*hk, 0, kh.data(), kh.size() * sizeof(float)).is_ok(), "attn hk");
                        check(hip->copy_to_device(*hv, 0, vh.data(), vh.size() * sizeof(float)).is_ok(), "attn hv");
                        check(hip->op_attention(hip->default_stream(), *hq, *hk, *hv, *ho, ap).is_ok(), "attn hip");
                        check(hip->synchronize().is_ok(), "attn hip sync");
                        std::vector<float> got(qh.size());
                        check(hip->copy_from_device(got.data(), *ho, 0, got.size() * sizeof(float)).is_ok(), "attn hip out");
                        float md = 0.0f;
                        for (std::size_t i = 0; i < got.size(); ++i) md = std::max(md, std::fabs(got[i] - ref[i]));
                        std::printf("  [hip:0 ATTN] sq=%u skv=%u max_diff=%.6f\n", sq, skv, md);
                        check(md < 0.005f, "hip:0 op_attention parity vs cpu:0");
                    }
                }

                // hip:0 ldc rejection for unsupported F32 dtype (never silently ignore ldc!)
                {
                    auto da = *hip->allocate(32u * 64u * sizeof(float));
                    auto db = *hip->allocate(64u * 64u * sizeof(float));
                    auto dc = *hip->allocate(32u * 128u * sizeof(float));
                    auto st = hip->op_gemm(hip->default_stream(), *da, *db, *dc,
                                           {.M = 32u, .N = 64u, .K = 64u, .trans_b = true, .b_dtype = si::DType::F32, .ldc = 128u});
                    check(!st.is_ok(), "hip:0 op_gemm rejects unsupported F32 ldc");
                }
            }
        }
    }

    if (g_fail == 0) {
        std::printf("[PASS] test_ggml_quants_simd (19 GGUF formats + AVX-512 VNNI/BF16 + Vulkan)\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_ggml_quants_simd had %d failures\n", g_fail);
    return 1;
}
