#include <random>
#include "smoothinfer/ggml_decode.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "cpu/cpu_kernels.h"
#include "hal/registry.h"
#include "runtime/kv_quant.h"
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

    // 2b. Verify x86 Q8_1 SIMD 1-row & 4-row (x4) parity across Q5_K, IQ3_XXS, IQ4_XS (AVX-512 VNNI / AVX-VNNI / AVX2).
    if (cpu_feat.has_avx512_vnni || cpu_feat.simd == si::cpu::SimdLevel::Avx2Fma || cpu_feat.simd == si::cpu::SimdLevel::Avx512F) {
        std::vector<si::BlockQ8_1> act_q8(K / 32);
        si::quantize_row_q8_1(act.data(), act_q8.data(), K);
        for (si::DType dt : {si::DType::Q5_K, si::DType::IQ2_XXS, si::DType::IQ2_XS, si::DType::IQ2_S, si::DType::IQ3_XXS, si::DType::IQ4_XS}) {
            auto weights = make_valid_ggml_matrix(dt, 4, K);
            const std::size_t row_bytes = si::dtype_nbytes(dt, K);
            float ref4[4] = {}, got1[4] = {}, got4[4] = {};
            for (uint32_t r = 0; r < 4; ++r) {
                ref4[r] = si::vec_dot_quant_f32(dt, act.data(), weights.data() + r * row_bytes, K);
                check(si::vec_dot_q8_1_quant_simd(dt, act_q8.data(), weights.data() + r * row_bytes, K, got1[r]),
                      "vec_dot_q8_1_quant_simd succeeded");
            }
            check(si::vec_dot_q8_1_quant_x4_simd(dt, act_q8.data(),
                  weights.data() + 0 * row_bytes, weights.data() + 1 * row_bytes,
                  weights.data() + 2 * row_bytes, weights.data() + 3 * row_bytes, K, got4),
                  "vec_dot_q8_1_quant_x4_simd succeeded");
            float a_norm = 0.0f;
            for (float v : act) a_norm += v * v;
            a_norm = std::sqrt(a_norm);
            std::vector<float> deq_row(K);
            float max_rel = 0.0f, max_x4_rel = 0.0f;
            for (uint32_t r = 0; r < 4; ++r) {
                si::dequantize_row(dt, weights.data() + r * row_bytes, deq_row.data(), K);
                float w_norm = 0.0f;
                for (float v : deq_row) w_norm += v * v;
                const float norm_scale = std::max(1e-3f, a_norm * std::sqrt(w_norm));
                max_rel = std::max(max_rel, std::fabs(ref4[r] - got1[r]) / norm_scale);
                max_x4_rel = std::max(max_x4_rel, std::fabs(got1[r] - got4[r]) / std::max(1.0f, std::fabs(got1[r])));
            }
            std::printf("  [CPU Q8_1 x4] %-8s norm_rel=%.5f x4_vs_1_rel=%.2e\n", si::dtype_name(dt), max_rel, max_x4_rel);
            check(max_rel < 2e-3f, "CPU Q8_1 SIMD dot accuracy within 0.2% of ||a||*||w||");
            check(max_x4_rel < 1e-5f, "CPU Q8_1 x4 matches 1-row within 1e-5 rel");
        }
    }

    // 2c. Verify x86 Q8_1 4x4 multi-token parity across Q4_K, Q5_K, Q6_K for every m_cnt = 1..4,
    //     plus F32 x4 parity for NVFP4 & NVFP4_SPLIT (LUT scale path).
    if (cpu_feat.has_avx512_vnni || cpu_feat.simd == si::cpu::SimdLevel::Avx2Fma || cpu_feat.simd == si::cpu::SimdLevel::Avx512F) {
        std::vector<float> act4(4u * K);
        std::vector<si::BlockQ8_1> act4_q8(4u * (K / 32u));
        for (uint32_t m = 0; m < 4u; ++m) {
            for (uint32_t i = 0; i < K; ++i) {
                act4[m * K + i] = std::sin(static_cast<float>(i * (m + 1u) + 7u * m) * 0.031f) * 1.1f;
            }
            si::quantize_row_q8_1(act4.data() + m * K, act4_q8.data() + m * (K / 32u), K);
        }
        const si::BlockQ8_1* a_rows[4] = {
            act4_q8.data(), act4_q8.data() + (K / 32u),
            act4_q8.data() + 2u * (K / 32u), act4_q8.data() + 3u * (K / 32u),
        };
        for (si::DType dt : {si::DType::Q4_K, si::DType::Q5_K, si::DType::Q6_K}) {
            auto weights = make_valid_ggml_matrix(dt, 4, K);
            const std::size_t row_bytes = si::dtype_nbytes(dt, K);
            float ref[4][4] = {};
            for (uint32_t m = 0; m < 4u; ++m) {
                for (uint32_t r = 0; r < 4u; ++r) {
                    check(si::vec_dot_q8_1_quant_simd(dt, a_rows[m], weights.data() + r * row_bytes, K, ref[m][r]),
                          "vec_dot_q8_1_quant_simd 4x4 ref");
                }
            }
            float max_rel = 0.0f;
            for (uint32_t m_cnt = 1u; m_cnt <= 4u; ++m_cnt) {
                float got[4][4] = {};
                check(si::vec_dot_q8_1_quant_4x4_simd(dt, a_rows, m_cnt,
                      weights.data() + 0 * row_bytes, weights.data() + 1 * row_bytes,
                      weights.data() + 2 * row_bytes, weights.data() + 3 * row_bytes, K, got),
                      "vec_dot_q8_1_quant_4x4_simd succeeded");
                for (uint32_t m = 0; m < m_cnt; ++m) {
                    for (uint32_t r = 0; r < 4u; ++r) {
                        max_rel = std::max(max_rel, std::fabs(ref[m][r] - got[m][r]) / std::max(1.0f, std::fabs(ref[m][r])));
                    }
                }
            }
            std::printf("  [CPU Q8_1 4x4] %-8s m=1..4 max_rel=%.2e\n", si::dtype_name(dt), max_rel);
            check(max_rel < 1e-5f, "CPU Q8_1 4x4 matches 1-row across m=1..4 within 1e-5 rel");
        }
        // Verify IQ3_XXS and IQ4_XS mx4 multi-token parity across m_cnt = {1, 2, 3, 4, 5, 8, 12, 16}
        // (covers MC=2,3,4 register-scalarized specializations + MC=0 dynamic path + kIq3Sign8Lut sign decoding).
        {
            constexpr uint32_t kMaxM = 16u;
            std::vector<float> act16(kMaxM * K);
            std::vector<si::BlockQ8_1> act16_q8(kMaxM * (K / 32u));
            const si::BlockQ8_1* a_rows16[kMaxM];
            for (uint32_t m = 0u; m < kMaxM; ++m) {
                for (uint32_t i = 0u; i < K; ++i) {
                    act16[m * K + i] = std::sin(static_cast<float>(i * (m + 1u) + 11u * m) * 0.029f) * 1.15f;
                }
                si::quantize_row_q8_1(act16.data() + m * K, act16_q8.data() + m * (K / 32u), K);
                a_rows16[m] = act16_q8.data() + m * (K / 32u);
            }
            for (si::DType dt : {si::DType::IQ2_XXS, si::DType::IQ2_XS, si::DType::IQ2_S, si::DType::IQ3_XXS, si::DType::IQ4_XS}) {
                auto weights = make_valid_ggml_matrix(dt, 4, K);
                const std::size_t row_bytes = si::dtype_nbytes(dt, K);
                float ref[kMaxM][4] = {};
                for (uint32_t m = 0u; m < kMaxM; ++m) {
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        check(si::vec_dot_q8_1_quant_simd(dt, a_rows16[m], weights.data() + r * row_bytes, K, ref[m][r]),
                              "vec_dot_q8_1_quant_simd mx4 ref");
                    }
                }
                float max_rel = 0.0f;
                for (uint32_t m_cnt : {1u, 2u, 3u, 4u, 5u, 8u, 12u, 16u}) {
                    float got[kMaxM][4] = {};
                    check(si::vec_dot_q8_1_quant_mx4_simd(dt, a_rows16, m_cnt,
                          weights.data() + 0 * row_bytes, weights.data() + 1 * row_bytes,
                          weights.data() + 2 * row_bytes, weights.data() + 3 * row_bytes, K, got),
                          "vec_dot_q8_1_quant_mx4_simd succeeded");
                    for (uint32_t m = 0u; m < m_cnt; ++m) {
                        for (uint32_t r = 0u; r < 4u; ++r) {
                            max_rel = std::max(max_rel, std::fabs(ref[m][r] - got[m][r]) / std::max(1.0f, std::fabs(ref[m][r])));
                        }
                    }
                }
                std::printf("  [CPU Q8_1 mx4] %-8s m=1..16 max_rel=%.2e\n", si::dtype_name(dt), max_rel);
                check(max_rel < 1e-5f, "CPU Q8_1 mx4 matches 1-row across m=1..16 within 1e-5 rel");
            }
        }
        for (si::DType dt : {si::DType::NVFP4, si::DType::NVFP4_SPLIT}) {
            const std::size_t row_bytes = si::dtype_nbytes(dt, K);
            std::vector<uint8_t> weights(4u * row_bytes);
            for (std::size_t i = 0; i < weights.size(); ++i) weights[i] = static_cast<uint8_t>((i * 37u + 13u) & 0x7Fu);
            if (dt == si::DType::NVFP4) {
                for (uint32_t r = 0; r < 4u; ++r) {
                    auto* blks = reinterpret_cast<si::BlockNVFP4*>(weights.data() + r * row_bytes);
                    for (uint32_t b = 0; b < K / 64u; ++b) {
                        blks[b].d = 0.25f * static_cast<float>(1u + ((r + b) & 3u));
                        for (int sb = 0; sb < 4; ++sb) blks[b].sc[sb] = static_cast<uint8_t>(0x30u + ((r * 7u + b * 3u + sb) & 0x1Fu));
                    }
                }
            } else {
                const uint32_t half_k = K >> 1;
                for (uint32_t r = 0; r < 4u; ++r) {
                    uint8_t* sc = weights.data() + r * row_bytes + half_k;
                    for (uint32_t b = 0; b < K / 16u; ++b) sc[b] = static_cast<uint8_t>(0x30u + ((r * 5u + b) & 0x1Fu));
                }
            }
            float got4[4] = {};
            check(si::vec_dot_quant_f32_x4(dt, act.data(),
                  weights.data() + 0 * row_bytes, weights.data() + 1 * row_bytes,
                  weights.data() + 2 * row_bytes, weights.data() + 3 * row_bytes, K, got4),
                  "vec_dot_quant_f32_x4 NVFP4 succeeded");
            float max_rel = 0.0f;
            for (uint32_t r = 0; r < 4u; ++r) {
                const float ref1 = si::vec_dot_quant_f32(dt, act.data(), weights.data() + r * row_bytes, K);
                max_rel = std::max(max_rel, std::fabs(ref1 - got4[r]) / std::max(1.0f, std::fabs(ref1)));
            }
            std::printf("  [CPU F32 x4]  %-11s max_rel=%.2e\n", si::dtype_name(dt), max_rel);
            check(max_rel < 1e-5f, "CPU F32 x4 NVFP4/NVFP4_SPLIT matches 1-row within 1e-5 rel");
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
        const bool vk_supports = true;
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
            // FP16 mrow / WMMA / DP4A Q8_1 paths have ~2.5e-4..6e-4 Q8_1 rounding (5x tighter than CPU/CUDA 5e-3); F32 paths stay at 1e-4.
            const float vk_pre_tol = (dt == si::DType::Q8_0 || dt == si::DType::Q4_K || dt == si::DType::Q5_K || dt == si::DType::Q6_K) ? 1e-3f : 1e-4f;
            const float vk_dec_tol = (dt == si::DType::Q8_0 || dt == si::DType::Q4_K || dt == si::DType::Q5_K || dt == si::DType::Q6_K) ? 1e-3f : 1e-4f;
            test_device(vk, "vk:0", vk_pre_tol, vk_dec_tol);
        }
        if (cuda) {
            test_device(cuda, "cuda:0", 5e-3f, 5e-3f);
        }
        if (hip) {
            test_device(hip, "hip:0", 5e-3f, 5e-3f);
        }
        if (xpu) {
            // Q8_1 DP4A path on XPU matches CPU/CUDA/HIP Q8_1 (~3e-4..6e-4 rel; 5e-3 tol).
            test_device(xpu, xpu->info().id.c_str(), 5e-3f, 5e-3f);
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

        const si::DType kMrow[] = { si::DType::Q8_0, si::DType::Q4_K, si::DType::Q5_K, si::DType::Q6_K };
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
            const float qkv_tol = (tc.qdt == si::DType::Q4_K || tc.qdt == si::DType::Q8_0) ? 1e-3f : 1e-4f;
            check(rq < qkv_tol && rk < qkv_tol && rv < qkv_tol, "fused QKV parity");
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
                        check((md_unfused / mr) < 1e-4f && rel_f32 < 2.0e-2f, "hip:0 op_fused_gate_up_silu parity");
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
                        const float rq_u = rel_err(gq, rq_v), rk_u = rel_err(gk, rk_v), rv_u = rel_err(gv, rv_v);
                        const float rq_f = tc.qdt == si::DType::Q4_K ? rel_err(gq, dot_rows(tc.qdt, wq, Qd)) : 0.0f;
                        const float rk_f = tc.kdt == si::DType::Q4_K ? rel_err(gk, dot_rows(tc.kdt, wk, KVd)) : 0.0f;
                        const float rv_f = tc.vdt == si::DType::Q6_K ? rel_err(gv, dot_rows(tc.vdt, wv, KVd)) : 0.0f;
                        std::printf("  [hip:0 QKV ] %-7s vs_unfused=(%.6f,%.6f,%.6f) vs_f32=(%.6f,%.6f,%.6f)\n", tc.tag, rq_u, rk_u, rv_u, rq_f, rk_f, rv_f);
                        check(rq_u < 1e-4f && rk_u < 1e-4f && rv_u < 1e-4f &&
                              rq_f < 2.0e-2f && rk_f < 2.0e-2f && rv_f < 2.0e-2f, "hip:0 op_fused_qkv parity");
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

            // Native DType::NVFP4 (BlockNVFP4) + KVDType::NVFP4 WMMA/SplitK end-to-end parity across cpu:0, vulkan:0, hip:0!
            {
                const uint32_t K = 512;
                const std::size_t rb = si::dtype_nbytes(si::DType::NVFP4, K);
                check(rb == (K / 64u) * 40u, "NVFP4 row bytes = (K/64)*40");

                // 1. quantize_row_nvfp4 + dequantize_row + pack_modelopt_nvfp4 bit-exact check (incl. tiny scale2 = 3.5e-5!)
                {
                    std::vector<float> src(K), dec(K);
                    for (uint32_t i = 0; i < K; ++i)
                        src[i] = std::sin(static_cast<float>(i) * 0.17f) * 1.5f;
                    std::vector<uint8_t> packed(rb);
                    si::quantize_row_nvfp4(src.data(), packed.data(), K);
                    check(si::dequantize_row(si::DType::NVFP4, packed.data(), dec.data(), K), "dequantize NVFP4");
                    float sq_err = 0.0f, sq_ref = 0.0f;
                    for (uint32_t i = 0; i < K; ++i) {
                        const float d = dec[i] - src[i];
                        sq_err += d * d;
                        sq_ref += src[i] * src[i];
                    }
                    const float rmse = std::sqrt(sq_err / std::max(sq_ref, 1e-6f));
                    check(rmse < 0.12f, "quantize_row_nvfp4 round-trip RMSE");

                    // pack_modelopt_nvfp4 with sub-FP16 scale2 (3.5e-5f) must preserve exact FP32 scale!
                    const uint32_t N_mo = 4;
                    const float scale2 = 3.5e-5f;
                    std::vector<uint8_t> mo_q(N_mo * (K / 2u)), mo_s(N_mo * (K / 16u));
                    for (std::size_t i = 0; i < mo_q.size(); ++i) mo_q[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFFu);
                    for (std::size_t i = 0; i < mo_s.size(); ++i) mo_s[i] = static_cast<uint8_t>(0x38u + (i % 16u)); // positive E4M3
                    std::vector<uint8_t> mo_blk(N_mo * rb);
                    si::pack_modelopt_nvfp4(mo_q.data(), mo_s.data(), scale2, mo_blk.data(), N_mo, K);
                    static constexpr float kE2M1[16] = {0.f,0.5f,1.f,1.5f,2.f,3.f,4.f,6.f,-0.f,-0.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f};
                    float max_mo_diff = 0.0f;
                    for (uint32_t r = 0; r < N_mo; ++r) {
                        std::vector<float> dr(K);
                        si::dequantize_row(si::DType::NVFP4, mo_blk.data() + r * rb, dr.data(), K);
                        for (uint32_t c = 0; c < K; ++c) {
                            const uint8_t byte_q = mo_q[r * (K / 2u) + (c >> 1u)];
                            const uint8_t nib = (c & 1u) ? (byte_q >> 4u) : (byte_q & 0x0Fu);
                            const float sc = si::fp8_e4m3_to_f32(mo_s[r * (K / 16u) + (c >> 4u)] & 0x7Fu);
                            const float exp_v = kE2M1[nib] * sc * scale2;
                            max_mo_diff = std::max(max_mo_diff, std::fabs(dr[c] - exp_v));
                        }
                    }
                    check(max_mo_diff < 1e-8f, "pack_modelopt_nvfp4 bit-exact dequant");
                }

                // 2. GEMM (M=1 decode, M=8 wmma_m16/multi, M=72 wmma 64x128, M=72 ldc=256), Fused GU/QKV, Embedding on vulkan:0 & hip:0!
                auto make_nvfp4_mat = [&](uint32_t rows, uint32_t seed) {
                    std::vector<uint8_t> b(static_cast<std::size_t>(rows) * rb);
                    std::vector<float> tmp(K);
                    for (uint32_t r = 0; r < rows; ++r) {
                        for (uint32_t c = 0; c < K; ++c)
                            tmp[c] = static_cast<float>(static_cast<int>(((r * 13 + c * 7 + seed * 19) % 29) - 14)) * 0.05f;
                        si::quantize_row_nvfp4(tmp.data(), b.data() + static_cast<std::size_t>(r) * rb, K);
                    }
                    return b;
                };

                for (const char* dev_id : {"vulkan:0", "hip:0"}) {
                    si::Device* dev = reg.find_device(dev_id);
                    if (!dev) continue;
                    check((dev->info().supported_quants & si::QuantBit::NVFP4) != 0, "device advertises QuantBit::NVFP4");

                    for (auto [M, N, ldc] : std::vector<std::tuple<uint32_t, uint32_t, uint32_t>>{
                             {1u, 256u, 0u}, {8u, 192u, 0u}, {72u, 192u, 0u}, {72u, 128u, 256u}}) {
                        std::vector<float> ha(static_cast<std::size_t>(M) * K);
                        for (std::size_t i = 0; i < ha.size(); ++i)
                            ha[i] = static_cast<float>(static_cast<int>((i * 17 + 3) % 21) - 10) * 0.04f;
                        auto hb = make_nvfp4_mat(N, 5u);

                        std::vector<float> ref(static_cast<std::size_t>(M) * N);
                        for (uint32_t m = 0; m < M; ++m)
                            for (uint32_t n = 0; n < N; ++n)
                                ref[static_cast<std::size_t>(m) * N + n] =
                                    si::vec_dot_quant_f32(si::DType::NVFP4, ha.data() + static_cast<std::size_t>(m) * K,
                                                          hb.data() + static_cast<std::size_t>(n) * rb, K);

                        const uint32_t stride_c = (ldc > 0u) ? ldc : N;
                        auto da = *dev->allocate(ha.size() * sizeof(float));
                        auto db = *dev->allocate(hb.size());
                        auto dc = *dev->allocate(static_cast<std::size_t>(M) * stride_c * sizeof(float));
                        check(dev->copy_to_device(*da, 0, ha.data(), ha.size() * sizeof(float)).is_ok(), "nvfp4 a");
                        check(dev->copy_to_device(*db, 0, hb.data(), hb.size()).is_ok(), "nvfp4 b");
                        check(dev->op_gemm(dev->default_stream(), *da, *db, *dc,
                                           {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = si::DType::NVFP4, .ldc = ldc}).is_ok(), "nvfp4 gemm");
                        check(dev->synchronize().is_ok(), "nvfp4 sync");
                        std::vector<float> got(static_cast<std::size_t>(M) * stride_c);
                        check(dev->copy_from_device(got.data(), *dc, 0, got.size() * sizeof(float)).is_ok(), "nvfp4 d2h");
                        float md = 0.0f, mr = 1e-6f;
                        for (uint32_t m = 0; m < M; ++m) {
                            for (uint32_t n = 0; n < N; ++n) {
                                const float r = ref[static_cast<std::size_t>(m) * N + n];
                                const float g = got[static_cast<std::size_t>(m) * stride_c + n];
                                md = std::max(md, std::fabs(g - r));
                                mr = std::max(mr, std::fabs(r));
                            }
                        }
                        const float rel = md / mr;
                        std::printf("  [%-8s NVFP4] %ux%ux%u ldc=%u rel=%.6f\n", dev_id, M, N, K, ldc, rel);
                        check(rel < 0.005f, "NVFP4 GEMM parity vs exact CPU");
                    }

                    // Fused Gate+Up+SiLU & Fused QKV & Embedding with DType::NVFP4
                    {
                        const uint32_t FF = 128, Qd = 128, KVd = 64;
                        std::vector<float> hx(K);
                        for (uint32_t i = 0; i < K; ++i) hx[i] = static_cast<float>(static_cast<int>((i * 19 + 1) % 23) - 11) * 0.04f;
                        auto wg = make_nvfp4_mat(FF, 11u), wu = make_nvfp4_mat(FF, 23u);
                        auto wq = make_nvfp4_mat(Qd, 31u), wk = make_nvfp4_mat(KVd, 43u), wv = make_nvfp4_mat(KVd, 59u);
                        auto dx = *dev->allocate(K * sizeof(float));
                        auto dwg = *dev->allocate(wg.size()), dwu = *dev->allocate(wu.size()), dact = *dev->allocate(FF * sizeof(float));
                        auto dwq = *dev->allocate(wq.size()), dwk = *dev->allocate(wk.size()), dwv = *dev->allocate(wv.size());
                        auto dq = *dev->allocate(Qd * sizeof(float)), dk = *dev->allocate(KVd * sizeof(float)), dv = *dev->allocate(KVd * sizeof(float));
                        check(dev->copy_to_device(*dx, 0, hx.data(), K * sizeof(float)).is_ok(), "nvfp4 fx");
                        check(dev->copy_to_device(*dwg, 0, wg.data(), wg.size()).is_ok(), "nvfp4 wg");
                        check(dev->copy_to_device(*dwu, 0, wu.data(), wu.size()).is_ok(), "nvfp4 wu");
                        check(dev->copy_to_device(*dwq, 0, wq.data(), wq.size()).is_ok(), "nvfp4 wq");
                        check(dev->copy_to_device(*dwk, 0, wk.data(), wk.size()).is_ok(), "nvfp4 wk");
                        check(dev->copy_to_device(*dwv, 0, wv.data(), wv.size()).is_ok(), "nvfp4 wv");

                        check(dev->op_fused_gate_up_silu(dev->default_stream(), *dx, *dwg, *dwu, *dact, 1u, FF, K,
                                                         si::DType::NVFP4, si::DType::NVFP4, false).is_ok(), "nvfp4 fgu");
                        check(dev->op_fused_qkv(dev->default_stream(), *dx, *dwq, *dwk, *dwv, *dq, *dk, *dv,
                                                1u, Qd, KVd, K, si::DType::NVFP4, si::DType::NVFP4, si::DType::NVFP4).is_ok(), "nvfp4 fqkv");
                        // Embedding lookup
                        std::vector<int32_t> tids = {0, 3, 17};
                        auto dids = *dev->allocate(tids.size() * sizeof(int32_t));
                        auto demb = *dev->allocate(tids.size() * K * sizeof(float));
                        check(dev->copy_to_device(*dids, 0, tids.data(), tids.size() * sizeof(int32_t)).is_ok(), "nvfp4 ids");
                        check(dev->op_embedding(dev->default_stream(), *dwg, *dids, *demb,
                                                {.tokens = 3u, .hidden_dim = K, .vocab_size = FF, .weight_dtype = si::DType::NVFP4}).is_ok(), "nvfp4 emb");
                        check(dev->synchronize().is_ok(), "nvfp4 fused sync");

                        std::vector<float> gact(FF), gq(Qd), gk(KVd), gv(KVd), gemb(3u * K);
                        check(dev->copy_from_device(gact.data(), *dact, 0, gact.size() * sizeof(float)).is_ok(), "nvfp4 act");
                        check(dev->copy_from_device(gq.data(), *dq, 0, gq.size() * sizeof(float)).is_ok(), "nvfp4 q");
                        check(dev->copy_from_device(gk.data(), *dk, 0, gk.size() * sizeof(float)).is_ok(), "nvfp4 k");
                        check(dev->copy_from_device(gv.data(), *dv, 0, gv.size() * sizeof(float)).is_ok(), "nvfp4 v");
                        check(dev->copy_from_device(gemb.data(), *demb, 0, gemb.size() * sizeof(float)).is_ok(), "nvfp4 emb out");

                        float md_fgu = 0.0f, mr_fgu = 1e-6f;
                        for (uint32_t i = 0; i < FF; ++i) {
                            const float rg = si::vec_dot_quant_f32(si::DType::NVFP4, hx.data(), wg.data() + i * rb, K);
                            const float ru = si::vec_dot_quant_f32(si::DType::NVFP4, hx.data(), wu.data() + i * rb, K);
                            const float rv = (rg / (1.0f + std::exp(-rg))) * ru;
                            md_fgu = std::max(md_fgu, std::fabs(gact[i] - rv));
                            mr_fgu = std::max(mr_fgu, std::fabs(rv));
                        }
                        auto chk_vec = [&](const std::vector<float>& g, const std::vector<uint8_t>& w, uint32_t rows) {
                            float md = 0.0f, mr = 1e-6f;
                            for (uint32_t i = 0; i < rows; ++i) {
                                const float r = si::vec_dot_quant_f32(si::DType::NVFP4, hx.data(), w.data() + i * rb, K);
                                md = std::max(md, std::fabs(g[i] - r));
                                mr = std::max(mr, std::fabs(r));
                            }
                            return md / mr;
                        };
                        const float rq = chk_vec(gq, wq, Qd), rk = chk_vec(gk, wk, KVd), rv = chk_vec(gv, wv, KVd);
                        float md_emb = 0.0f;
                        for (uint32_t t = 0; t < 3u; ++t) {
                            std::vector<float> er(K);
                            si::dequantize_row(si::DType::NVFP4, wg.data() + static_cast<std::size_t>(tids[t]) * rb, er.data(), K);
                            for (uint32_t c = 0; c < K; ++c) md_emb = std::max(md_emb, std::fabs(gemb[t * K + c] - er[c]));
                        }
                        std::printf("  [%-8s NVFP4-FUSED] fgu=%.6f qkv=(%.6f,%.6f,%.6f) emb=%.6f\n",
                                    dev_id, md_fgu / mr_fgu, rq, rk, rv, md_emb);
                        check((md_fgu / mr_fgu) < 1e-4f && rq < 1e-4f && rk < 1e-4f && rv < 1e-4f && md_emb < 1e-5f,
                              "NVFP4 fused ops + embedding parity");
                    }

                    // KVDType::NVFP4 WMMA prefill (sq=64, skv=64, HD=128) & Split-K GQA decode (sq=1, skv=128, HD=128)
                    if (si::Device* cpu = reg.find_device("cpu:0"); cpu != nullptr) {
                        const uint32_t NH = 16, NKV = 4, HD = 128;
                        const std::size_t kv_stride = si::kv_head_stride_bytes(si::KVDType::NVFP4, HD);
                        for (auto [sq, skv, pos] : std::vector<std::tuple<uint32_t, uint32_t, uint32_t>>{
                                 {1u, 128u, 127u}, {64u, 64u, 0u}}) {
                            std::vector<float> qh(static_cast<std::size_t>(sq) * NH * HD);
                            std::vector<float> kh(static_cast<std::size_t>(skv) * NKV * HD);
                            std::vector<float> vh(static_cast<std::size_t>(skv) * NKV * HD);
                            for (std::size_t i = 0; i < qh.size(); ++i) qh[i] = static_cast<float>(static_cast<int>((i * 11 + 3) % 19) - 9) * 0.04f;
                            for (std::size_t i = 0; i < kh.size(); ++i) kh[i] = static_cast<float>(static_cast<int>((i * 17 + 5) % 21) - 10) * 0.03f;
                            for (std::size_t i = 0; i < vh.size(); ++i) vh[i] = static_cast<float>(static_cast<int>((i * 23 + 7) % 17) - 8) * 0.03f;

                            // Encode NVFP4 KV on GPU via op_kv_store and compare GPU op_attention vs CPU op_attention on the same KV bytes!
                            auto dk_src = *dev->allocate(kh.size() * sizeof(float)), dv_src = *dev->allocate(vh.size() * sizeof(float));
                            auto dk_kv = *dev->allocate(static_cast<std::size_t>(skv) * NKV * kv_stride);
                            auto dv_kv = *dev->allocate(static_cast<std::size_t>(skv) * NKV * kv_stride);
                            auto dq_b  = *dev->allocate(qh.size() * sizeof(float));
                            auto do_b  = *dev->allocate(qh.size() * sizeof(float));
                            check(dev->copy_to_device(*dk_src, 0, kh.data(), kh.size() * sizeof(float)).is_ok(), "nvkv ks");
                            check(dev->copy_to_device(*dv_src, 0, vh.data(), vh.size() * sizeof(float)).is_ok(), "nvkv vs");
                            check(dev->copy_to_device(*dq_b, 0, qh.data(), qh.size() * sizeof(float)).is_ok(), "nvkv q");
                            check(dev->op_kv_store(dev->default_stream(), *dk_src, *dv_src, *dk_kv, *dv_kv,
                                                   {.seq_q = skv, .n_kv_heads = NKV, .head_dim = HD, .dst_pos_offset = 0u,
                                                    .kv_dtype = si::KVDType::NVFP4}).is_ok(), "nvkv store");
                            const si::AttentionParams ap{.seq_q = sq, .seq_kv = skv, .n_heads = NH, .n_kv_heads = NKV,
                                                         .head_dim = HD, .pos_offset = pos, .causal = true, .kv_dtype = si::KVDType::NVFP4};
                            check(dev->op_attention(dev->default_stream(), *dq_b, *dk_kv, *dv_kv, *do_b, ap).is_ok(), "nvkv attn");
                            check(dev->synchronize().is_ok(), "nvkv sync");

                            std::vector<uint8_t> ke(dk_kv->size_bytes()), ve(dv_kv->size_bytes());
                            std::vector<float> got(qh.size()), ref(qh.size());
                            check(dev->copy_from_device(ke.data(), *dk_kv, 0, ke.size()).is_ok(), "nvkv d2h k");
                            check(dev->copy_from_device(ve.data(), *dv_kv, 0, ve.size()).is_ok(), "nvkv d2h v");
                            check(dev->copy_from_device(got.data(), *do_b, 0, got.size() * sizeof(float)).is_ok(), "nvkv d2h o");

                            auto cq = *cpu->allocate(qh.size() * sizeof(float)), ck = *cpu->allocate(ke.size()),
                                 cv = *cpu->allocate(ve.size()), co = *cpu->allocate(qh.size() * sizeof(float));
                            check(cpu->copy_to_device(*cq, 0, qh.data(), qh.size() * sizeof(float)).is_ok(), "nvkv cq");
                            check(cpu->copy_to_device(*ck, 0, ke.data(), ke.size()).is_ok(), "nvkv ck");
                            check(cpu->copy_to_device(*cv, 0, ve.data(), ve.size()).is_ok(), "nvkv cv");
                            check(cpu->op_attention(cpu->default_stream(), *cq, *ck, *cv, *co, ap).is_ok(), "nvkv cpu attn");
                            check(cpu->copy_from_device(ref.data(), *co, 0, ref.size() * sizeof(float)).is_ok(), "nvkv cpu out");

                            float md = 0.0f;
                            for (std::size_t i = 0; i < got.size(); ++i) md = std::max(md, std::fabs(got[i] - ref[i]));
                            std::printf("  [%-8s NVFP4-KV] sq=%u skv=%u max_diff=%.6f\n", dev_id, sq, skv, md);
                            check(md < 0.005f, "KVDType::NVFP4 WMMA/SplitK attention parity vs cpu:0");
                        }
                    }
                }
            }
        }
    }

    // Regression tests for Wave-2 GPU kernels on vulkan:0 & hip:0:
    //  1) Large-activation (|x| ~ 800) M=6 mrow parity (Q8_0, Q6_K, Q4_K, NVFP4) — guards against FP16 overflow NaN!
    //  2) Fused op_qk_norm_rope_kv_store parity vs unfused op_qk_norm_rope + op_kv_store (F32/F16/I8/NVFP4).
    //  3) HIP op_silu_mul -> op_gemm auto-reused A16 cache parity + write invalidation.
    {
        si::DeviceRegistry reg;
        check(reg.discover().is_ok(), "wave2 discover");
        for (const char* dev_id : {"vulkan:0", "hip:0"}) {
            si::Device* dev = reg.find_device(dev_id);
            if (!dev) continue;

            // (1) High-magnitude M=6 mrow parity (Qwen3 FFN activations reach ~800..1500!)
            for (si::DType dt : {si::DType::Q8_0, si::DType::Q6_K, si::DType::Q4_K, si::DType::NVFP4}) {
                const uint32_t M = 6u, N = 64u, K = 512u;
                const std::size_t rb = si::dtype_nbytes(dt, K);
                std::vector<float> hx(static_cast<std::size_t>(M) * K);
                for (std::size_t i = 0; i < hx.size(); ++i) {
                    const float base = static_cast<float>(static_cast<int>((i * 29 + 7) % 31) - 15) * 45.0f;
                    hx[i] = (i % 7 == 0) ? (base * 1.4f) : base;  // |x| up to ~945
                }
                std::vector<uint8_t> wb;
                if (dt == si::DType::NVFP4) {
                    wb.resize(static_cast<std::size_t>(N) * rb);
                    for (uint32_t r = 0; r < N; ++r) {
                        std::vector<float> rw(K);
                        for (uint32_t c = 0; c < K; ++c) {
                            rw[c] = static_cast<float>(static_cast<int>((r * 37 + c * 13 + 5) % 23) - 11) * 0.008f;
                        }
                        si::quantize_row_nvfp4(rw.data(), wb.data() + static_cast<std::size_t>(r) * rb, K);
                    }
                } else {
                    wb = make_valid_ggml_matrix(dt, N, K);
                }
                auto da = *dev->allocate(hx.size() * sizeof(float));
                auto db = *dev->allocate(wb.size());
                auto dc = *dev->allocate(static_cast<std::size_t>(M) * N * sizeof(float));
                check(dev->copy_to_device(*da, 0, hx.data(), hx.size() * sizeof(float)).is_ok(), "mrow hi-x h2d a");
                check(dev->copy_to_device(*db, 0, wb.data(), wb.size()).is_ok(), "mrow hi-x h2d b");
                check(dev->op_gemm(dev->default_stream(), *da, *db, *dc,
                                   {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = dt}).is_ok(), "mrow hi-x gemm");
                check(dev->synchronize().is_ok(), "mrow hi-x sync");
                std::vector<float> got(static_cast<std::size_t>(M) * N);
                check(dev->copy_from_device(got.data(), *dc, 0, got.size() * sizeof(float)).is_ok(), "mrow hi-x d2h");
                float md = 0.0f, mr = 1e-6f;
                bool any_nonfinite = false;
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t n = 0; n < N; ++n) {
                        const float g = got[static_cast<std::size_t>(m) * N + n];
                        if (!std::isfinite(g)) any_nonfinite = true;
                        const float r = si::vec_dot_quant_f32(dt, hx.data() + static_cast<std::size_t>(m) * K,
                                                              wb.data() + static_cast<std::size_t>(n) * rb, K);
                        md = std::max(md, std::fabs(g - r));
                        mr = std::max(mr, std::fabs(r));
                    }
                }
                const float rel = md / mr;
                std::printf("  [%-8s M6-HIX %-5s] rel=%.6f finite=%d\n", dev_id, si::dtype_name(dt), rel, any_nonfinite ? 0 : 1);
                check(!any_nonfinite && rel < 0.005f, "M=6 high-activation mrow parity (no FP16 NaN overflow)");
            }

            // (2) Fused op_qk_norm_rope_kv_store parity vs unfused op_qk_norm_rope + op_kv_store
            for (si::KVDType kv_dt : {si::KVDType::F32, si::KVDType::F16, si::KVDType::I8, si::KVDType::NVFP4}) {
                for (uint32_t rope_dim : {128u, 64u}) {
                    const uint32_t T = 5u, NH = 8u, NKV = 2u, HD = 128u, POS = 17u;
                    const std::size_t kv_stride = si::kv_head_stride_bytes(kv_dt, HD);
                    const std::size_t kv_total = static_cast<std::size_t>(POS + T) * NKV * kv_stride;
                    std::vector<float> q0(static_cast<std::size_t>(T) * NH * HD);
                    std::vector<float> k0(static_cast<std::size_t>(T) * NKV * HD);
                    std::vector<float> v0(static_cast<std::size_t>(T) * NKV * HD);
                    std::vector<float> qw(HD), kw(HD);
                    for (std::size_t i = 0; i < q0.size(); ++i) q0[i] = static_cast<float>(static_cast<int>((i * 17 + 3) % 29) - 14) * 0.13f;
                    for (std::size_t i = 0; i < k0.size(); ++i) k0[i] = static_cast<float>(static_cast<int>((i * 19 + 5) % 27) - 13) * 0.11f;
                    for (std::size_t i = 0; i < v0.size(); ++i) v0[i] = static_cast<float>(static_cast<int>((i * 23 + 7) % 25) - 12) * 0.09f;
                    for (uint32_t d = 0; d < HD; ++d) {
                        qw[d] = 0.8f + 0.004f * static_cast<float>(d % 37);
                        kw[d] = 0.7f + 0.005f * static_cast<float>((d + 11) % 31);
                    }
                    auto dq_ref = *dev->allocate(q0.size() * sizeof(float));
                    auto dk_ref = *dev->allocate(k0.size() * sizeof(float));
                    auto dq_fus = *dev->allocate(q0.size() * sizeof(float));
                    auto dk_src = *dev->allocate(k0.size() * sizeof(float));
                    auto dv_src = *dev->allocate(v0.size() * sizeof(float));
                    auto dqw    = *dev->allocate(qw.size() * sizeof(float));
                    auto dkw    = *dev->allocate(kw.size() * sizeof(float));
                    auto dk_kv_ref = *dev->allocate(kv_total), dv_kv_ref = *dev->allocate(kv_total);
                    auto dk_kv_fus = *dev->allocate(kv_total), dv_kv_fus = *dev->allocate(kv_total);
                    check(dev->copy_to_device(*dq_ref, 0, q0.data(), q0.size() * sizeof(float)).is_ok(), "qkkv qref");
                    check(dev->copy_to_device(*dk_ref, 0, k0.data(), k0.size() * sizeof(float)).is_ok(), "qkkv kref");
                    check(dev->copy_to_device(*dq_fus, 0, q0.data(), q0.size() * sizeof(float)).is_ok(), "qkkv qfus");
                    check(dev->copy_to_device(*dk_src, 0, k0.data(), k0.size() * sizeof(float)).is_ok(), "qkkv ksrc");
                    check(dev->copy_to_device(*dv_src, 0, v0.data(), v0.size() * sizeof(float)).is_ok(), "qkkv vsrc");
                    check(dev->copy_to_device(*dqw, 0, qw.data(), qw.size() * sizeof(float)).is_ok(), "qkkv qw");
                    check(dev->copy_to_device(*dkw, 0, kw.data(), kw.size() * sizeof(float)).is_ok(), "qkkv kw");

                    const si::QkNormRopeParams rp{.tokens = T, .n_q_heads = NH, .n_kv_heads = NKV, .head_dim = HD,
                                                  .pos_offset = POS, .theta = 1000000.0f, .eps = 1e-6f,
                                                  .neox_style = true, .add_one = false, .rope_dim = rope_dim};
                    check(dev->op_qk_norm_rope(dev->default_stream(), *dq_ref, *dk_ref, dqw.get(), dkw.get(), rp).is_ok(), "qkkv ref rope");
                    check(dev->op_kv_store(dev->default_stream(), *dk_ref, *dv_src, *dk_kv_ref, *dv_kv_ref,
                                           {.seq_q = T, .n_kv_heads = NKV, .head_dim = HD,
                                            .dst_pos_offset = POS, .kv_dtype = kv_dt}).is_ok(), "qkkv ref store");
                    check(dev->op_qk_norm_rope_kv_store(dev->default_stream(), *dq_fus, *dk_src, *dv_src,
                                                        dqw.get(), dkw.get(), *dk_kv_fus, *dv_kv_fus, rp, kv_dt).is_ok(),
                          "qkkv fused");
                    check(dev->synchronize().is_ok(), "qkkv sync");

                    std::vector<float> qg(q0.size()), qr(q0.size());
                    const std::size_t off_bytes = static_cast<std::size_t>(POS) * NKV * kv_stride;
                    const std::size_t len_bytes = static_cast<std::size_t>(T) * NKV * kv_stride;
                    std::vector<uint8_t> kgr(len_bytes), kgf(len_bytes), vgr(len_bytes), vgf(len_bytes);
                    check(dev->copy_from_device(qr.data(), *dq_ref, 0, qr.size() * sizeof(float)).is_ok(), "qkkv d2h qr");
                    check(dev->copy_from_device(qg.data(), *dq_fus, 0, qg.size() * sizeof(float)).is_ok(), "qkkv d2h qg");
                    check(dev->copy_from_device(kgr.data(), *dk_kv_ref, off_bytes, len_bytes).is_ok(), "qkkv d2h kr");
                    check(dev->copy_from_device(kgf.data(), *dk_kv_fus, off_bytes, len_bytes).is_ok(), "qkkv d2h kf");
                    check(dev->copy_from_device(vgr.data(), *dv_kv_ref, off_bytes, len_bytes).is_ok(), "qkkv d2h vr");
                    check(dev->copy_from_device(vgf.data(), *dv_kv_fus, off_bytes, len_bytes).is_ok(), "qkkv d2h vf");

                    float qmd = 0.0f;
                    for (std::size_t i = 0; i < qr.size(); ++i) qmd = std::max(qmd, std::fabs(qr[i] - qg[i]));
                    // Decode both KV payloads to F32 to tolerate 1-ULP rounding in FP16/I8/NVFP4
                    std::vector<float> kdr(static_cast<std::size_t>(T) * NKV * HD), kdf(kdr.size());
                    std::vector<float> vdr(kdr.size()), vdf(kdr.size());
                    for (uint32_t h = 0; h < T * NKV; ++h) {
                        si::kv_decode_head(kv_dt, kgr.data() + static_cast<std::size_t>(h) * kv_stride, kdr.data() + static_cast<std::size_t>(h) * HD, HD);
                        si::kv_decode_head(kv_dt, kgf.data() + static_cast<std::size_t>(h) * kv_stride, kdf.data() + static_cast<std::size_t>(h) * HD, HD);
                        si::kv_decode_head(kv_dt, vgr.data() + static_cast<std::size_t>(h) * kv_stride, vdr.data() + static_cast<std::size_t>(h) * HD, HD);
                        si::kv_decode_head(kv_dt, vgf.data() + static_cast<std::size_t>(h) * kv_stride, vdf.data() + static_cast<std::size_t>(h) * HD, HD);
                    }
                    float kmd = 0.0f, vmd = 0.0f;
                    for (std::size_t i = 0; i < kdr.size(); ++i) {
                        kmd = std::max(kmd, std::fabs(kdr[i] - kdf[i]));
                        vmd = std::max(vmd, std::fabs(vdr[i] - vdf[i]));
                    }
                    const float tol = (kv_dt == si::KVDType::F32) ? 1e-5f : 5e-3f;
                    if (!(qmd < 1e-5f && kmd < tol && vmd < tol)) std::printf("    [FAIL-DETAIL %s kv=%u rope=%u] qmd=%.6f kmd=%.6f vmd=%.6f tol=%.6f\n", dev_id, (unsigned)kv_dt, rope_dim, qmd, kmd, vmd, tol);
                    check(qmd < 1e-5f && kmd < tol && vmd < tol, "op_qk_norm_rope_kv_store parity");
                }
            }
            std::printf("  [%-8s FUSED-QK-KV] F32/F16/I8/NVFP4 (rope_dim=128,64) PASS\n", dev_id);

            // (3) Auto-reused A16 cache parity (op_silu_mul -> op_gemm) + write invalidation
            if (std::string(dev_id) == "hip:0") {
                const uint32_t M = 32u, K = 512u, N = 128u;  // M*K = 16384 >= 8192 triggers k_silu_mul_f16_rdna3!
                const std::size_t rb = si::dtype_nbytes(si::DType::Q4_K, K);
                std::vector<float> hg(static_cast<std::size_t>(M) * K), hu(hg.size()), hy(hg.size());
                for (std::size_t i = 0; i < hg.size(); ++i) {
                    hg[i] = static_cast<float>(static_cast<int>((i * 13 + 1) % 21) - 10) * 0.15f;
                    hu[i] = static_cast<float>(static_cast<int>((i * 17 + 3) % 19) - 9) * 0.12f;
                    hy[i] = (hg[i] / (1.0f + std::exp(-hg[i]))) * hu[i];
                }
                std::vector<uint8_t> wb = make_valid_ggml_matrix(si::DType::Q4_K, N, K);
                auto dg = *dev->allocate(hg.size() * sizeof(float)), du = *dev->allocate(hu.size() * sizeof(float));
                auto dy = *dev->allocate(hy.size() * sizeof(float)), dw = *dev->allocate(wb.size());
                auto dc = *dev->allocate(static_cast<std::size_t>(M) * N * sizeof(float));
                check(dev->copy_to_device(*dg, 0, hg.data(), hg.size() * sizeof(float)).is_ok(), "a16 g");
                check(dev->copy_to_device(*du, 0, hu.data(), hu.size() * sizeof(float)).is_ok(), "a16 u");
                check(dev->copy_to_device(*dw, 0, wb.data(), wb.size()).is_ok(), "a16 w");
                // Pass 1: op_silu_mul writes y + pre-populates A16, op_gemm auto-reuses it!
                check(dev->op_silu_mul(dev->default_stream(), *dg, *du, *dy, {.count = M * K, .gelu = false}).is_ok(), "a16 silu");
                check(dev->op_gemm(dev->default_stream(), *dy, *dw, *dc, {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = si::DType::Q4_K}).is_ok(), "a16 gemm1");
                check(dev->synchronize().is_ok(), "a16 sync1");
                std::vector<float> got1(static_cast<std::size_t>(M) * N);
                check(dev->copy_from_device(got1.data(), *dc, 0, got1.size() * sizeof(float)).is_ok(), "a16 d2h1");
                float md1 = 0.0f, mr1 = 1e-6f;
                for (uint32_t m = 0; m < M; ++m) for (uint32_t n = 0; n < N; ++n) {
                    const float r = si::vec_dot_quant_f32(si::DType::Q4_K, hy.data() + static_cast<std::size_t>(m) * K, wb.data() + static_cast<std::size_t>(n) * rb, K);
                    md1 = std::max(md1, std::fabs(got1[static_cast<std::size_t>(m) * N + n] - r));
                    mr1 = std::max(mr1, std::fabs(r));
                }
                // Pass 2: overwrite dy via copy_to_device_async with negated values -> must invalidate cached A16!
                std::vector<float> hy2(hy.size());
                for (std::size_t i = 0; i < hy.size(); ++i) hy2[i] = -2.0f * hy[i];
                check(dev->copy_to_device_async(dev->default_stream(), *dy, 0, hy2.data(), hy2.size() * sizeof(float)).is_ok(), "a16 inv h2d");
                check(dev->op_gemm(dev->default_stream(), *dy, *dw, *dc, {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = si::DType::Q4_K}).is_ok(), "a16 gemm2");
                check(dev->synchronize().is_ok(), "a16 sync2");
                std::vector<float> got2(static_cast<std::size_t>(M) * N);
                check(dev->copy_from_device(got2.data(), *dc, 0, got2.size() * sizeof(float)).is_ok(), "a16 d2h2");
                float md2 = 0.0f, mr2 = 1e-6f;
                for (uint32_t m = 0; m < M; ++m) for (uint32_t n = 0; n < N; ++n) {
                    const float r = si::vec_dot_quant_f32(si::DType::Q4_K, hy2.data() + static_cast<std::size_t>(m) * K, wb.data() + static_cast<std::size_t>(n) * rb, K);
                    md2 = std::max(md2, std::fabs(got2[static_cast<std::size_t>(m) * N + n] - r));
                    mr2 = std::max(mr2, std::fabs(r));
                }
                std::printf("  [hip:0    A16-CACHE] silu_reuse_rel=%.6f inv_rel=%.6f\n", md1 / mr1, md2 / mr2);
                check((md1 / mr1) < 0.005f && (md2 / mr2) < 0.005f, "HIP silu_mul->gemm A16 cache reuse + invalidation");

                // (4) HIP k_rdna3_wmma_16x64_db (M=16, Q8_0/Q4_K/Q6_K/NVFP4, including ldc=192 strided output)
                for (si::DType dt : {si::DType::Q8_0, si::DType::Q4_K, si::DType::Q6_K, si::DType::NVFP4}) {
                    const uint32_t M16 = 16u, N16 = 128u, K16 = 512u, LDC16 = 192u;
                    const std::size_t rb16 = si::dtype_nbytes(dt, K16);
                    std::vector<float> ha16(static_cast<std::size_t>(M16) * K16);
                    for (std::size_t i = 0; i < ha16.size(); ++i) {
                        ha16[i] = static_cast<float>(static_cast<int>((i * 19 + 5) % 23) - 11) * 0.09f;
                    }
                    std::vector<uint8_t> wb16;
                    if (dt == si::DType::NVFP4) {
                        wb16.resize(static_cast<std::size_t>(N16) * rb16);
                        for (uint32_t r = 0; r < N16; ++r) {
                            std::vector<float> rw(K16);
                            for (uint32_t c = 0; c < K16; ++c) rw[c] = static_cast<float>(static_cast<int>((r * 29 + c * 11 + 3) % 19) - 9) * 0.02f;
                            si::quantize_row_nvfp4(rw.data(), wb16.data() + static_cast<std::size_t>(r) * rb16, K16);
                        }
                    } else {
                        wb16 = make_valid_ggml_matrix(dt, N16, K16);
                    }
                    auto da16 = *dev->allocate(ha16.size() * sizeof(float));
                    auto db16 = *dev->allocate(wb16.size());
                    auto dc16 = *dev->allocate(static_cast<std::size_t>(M16) * LDC16 * sizeof(float));
                    std::vector<float> c_init(static_cast<std::size_t>(M16) * LDC16, -7.25f);
                    check(dev->copy_to_device(*da16, 0, ha16.data(), ha16.size() * sizeof(float)).is_ok(), "m16 a");
                    check(dev->copy_to_device(*db16, 0, wb16.data(), wb16.size()).is_ok(), "m16 b");
                    check(dev->copy_to_device(*dc16, 0, c_init.data(), c_init.size() * sizeof(float)).is_ok(), "m16 cinit");
                    check(dev->op_gemm(dev->default_stream(), *da16, *db16, *dc16,
                                       {.M = M16, .N = N16, .K = K16, .trans_b = true, .b_dtype = dt, .ldc = LDC16}).is_ok(), "m16 gemm");
                    check(dev->synchronize().is_ok(), "m16 sync");
                    std::vector<float> g16(c_init.size());
                    check(dev->copy_from_device(g16.data(), *dc16, 0, g16.size() * sizeof(float)).is_ok(), "m16 d2h");
                    float md16 = 0.0f, mr16 = 1e-6f;
                    bool tail_ok = true;
                    for (uint32_t m = 0; m < M16; ++m) {
                        for (uint32_t n = 0; n < N16; ++n) {
                            const float r = si::vec_dot_quant_f32(dt, ha16.data() + static_cast<std::size_t>(m) * K16,
                                                                  wb16.data() + static_cast<std::size_t>(n) * rb16, K16);
                            md16 = std::max(md16, std::fabs(g16[static_cast<std::size_t>(m) * LDC16 + n] - r));
                            mr16 = std::max(mr16, std::fabs(r));
                        }
                        for (uint32_t n = N16; n < LDC16; ++n) {
                            if (g16[static_cast<std::size_t>(m) * LDC16 + n] != -7.25f) tail_ok = false;
                        }
                    }
                    std::printf("  [hip:0    M16-WMMA %-5s] rel=%.6f ldc_guard=%d\n", si::dtype_name(dt), md16 / mr16, tail_ok ? 1 : 0);
                    check(tail_ok && (md16 / mr16) < 0.005f, "HIP 16x64x32 WMMA + ldc parity");
                }

                // (5) HIP Br=64 F16-specialized k_attention_prefill_wmma<128, 1> parity vs cpu:0 (sq=96 crosses Br=64 boundary!)
                if (si::Device* cpu_ref = reg.find_device("cpu:0"); cpu_ref != nullptr) {
                    const uint32_t sq = 96u, NH = 8u, NKV = 2u, HD = 128u;
                    const std::size_t kv_stride = si::kv_head_stride_bytes(si::KVDType::F16, HD);
                    std::vector<float> qh(static_cast<std::size_t>(sq) * NH * HD);
                    std::vector<float> kh(static_cast<std::size_t>(sq) * NKV * HD);
                    std::vector<float> vh(static_cast<std::size_t>(sq) * NKV * HD);
                    for (std::size_t i = 0; i < qh.size(); ++i) qh[i] = static_cast<float>(static_cast<int>((i * 13 + 7) % 21) - 10) * 0.04f;
                    for (std::size_t i = 0; i < kh.size(); ++i) kh[i] = static_cast<float>(static_cast<int>((i * 17 + 3) % 19) - 9) * 0.03f;
                    for (std::size_t i = 0; i < vh.size(); ++i) vh[i] = static_cast<float>(static_cast<int>((i * 23 + 5) % 17) - 8) * 0.03f;
                    auto dq = *dev->allocate(qh.size() * sizeof(float));
                    auto dks = *dev->allocate(kh.size() * sizeof(float)), dvs = *dev->allocate(vh.size() * sizeof(float));
                    auto dkkv = *dev->allocate(static_cast<std::size_t>(sq) * NKV * kv_stride);
                    auto dvkv = *dev->allocate(static_cast<std::size_t>(sq) * NKV * kv_stride);
                    auto dob = *dev->allocate(qh.size() * sizeof(float));
                    check(dev->copy_to_device(*dq, 0, qh.data(), qh.size() * sizeof(float)).is_ok(), "br64 q");
                    check(dev->copy_to_device(*dks, 0, kh.data(), kh.size() * sizeof(float)).is_ok(), "br64 ks");
                    check(dev->copy_to_device(*dvs, 0, vh.data(), vh.size() * sizeof(float)).is_ok(), "br64 vs");
                    check(dev->op_kv_store(dev->default_stream(), *dks, *dvs, *dkkv, *dvkv,
                                           {.seq_q = sq, .n_kv_heads = NKV, .head_dim = HD, .dst_pos_offset = 0u, .kv_dtype = si::KVDType::F16}).is_ok(), "br64 kvs");
                    const si::AttentionParams ap{.seq_q = sq, .seq_kv = sq, .n_heads = NH, .n_kv_heads = NKV,
                                                 .head_dim = HD, .pos_offset = 0u, .causal = true, .kv_dtype = si::KVDType::F16};
                    check(dev->op_attention(dev->default_stream(), *dq, *dkkv, *dvkv, *dob, ap).is_ok(), "br64 attn");
                    check(dev->synchronize().is_ok(), "br64 sync");
                    std::vector<uint8_t> ke(dkkv->size_bytes()), ve(dvkv->size_bytes());
                    std::vector<float> got(qh.size()), ref(qh.size());
                    check(dev->copy_from_device(ke.data(), *dkkv, 0, ke.size()).is_ok(), "br64 ke");
                    check(dev->copy_from_device(ve.data(), *dvkv, 0, ve.size()).is_ok(), "br64 ve");
                    check(dev->copy_from_device(got.data(), *dob, 0, got.size() * sizeof(float)).is_ok(), "br64 out");
                    auto cq = *cpu_ref->allocate(qh.size() * sizeof(float)), ck = *cpu_ref->allocate(ke.size()),
                         cv = *cpu_ref->allocate(ve.size()), co = *cpu_ref->allocate(qh.size() * sizeof(float));
                    check(cpu_ref->copy_to_device(*cq, 0, qh.data(), qh.size() * sizeof(float)).is_ok(), "br64 cq");
                    check(cpu_ref->copy_to_device(*ck, 0, ke.data(), ke.size()).is_ok(), "br64 ck");
                    check(cpu_ref->copy_to_device(*cv, 0, ve.data(), ve.size()).is_ok(), "br64 cv");
                    check(cpu_ref->op_attention(cpu_ref->default_stream(), *cq, *ck, *cv, *co, ap).is_ok(), "br64 cpu");
                    check(cpu_ref->copy_from_device(ref.data(), *co, 0, ref.size() * sizeof(float)).is_ok(), "br64 ref");
                    float md = 0.0f;
                    for (std::size_t i = 0; i < got.size(); ++i) md = std::max(md, std::fabs(got[i] - ref[i]));
                    std::printf("  [hip:0    BR64-ATTN] sq=%u HD=%u F16 max_diff=%.6f\n", sq, HD, md);
                    check(md < 0.002f, "HIP Br=64 F16 WMMA attention parity vs cpu:0");
                }
            }
        }
    }

    // Regression test: Q5_K packed 128-bit header scale/min extraction bit-exactness across all pairs.
    {
        uint32_t rng = 0x5A5A1234u;
        for (int trial = 0; trial < 256; ++trial) {
            uint8_t q[12];
            for (int i = 0; i < 12; ++i) { rng = rng * 1664525u + 1013904223u; q[i] = static_cast<uint8_t>((rng >> 16) & 0xFFu); }
            uint32_t hy = 0u, hz = 0u, hw = 0u;
            std::memcpy(&hy, q + 0, 4);
            std::memcpy(&hz, q + 4, 4);
            std::memcpy(&hw, q + 8, 4);
            for (uint32_t pair = 0u; pair < 4u; ++pair) {
                uint32_t sc0 = 0u, mn0 = 0u, sc1 = 0u, mn1 = 0u;
                if (pair < 2u) {
                    const uint32_t sh = pair << 4u;
                    sc0 = (hy >> sh) & 63u;
                    sc1 = (hy >> (sh + 8u)) & 63u;
                    mn0 = (hz >> sh) & 63u;
                    mn1 = (hz >> (sh + 8u)) & 63u;
                } else {
                    const uint32_t sh = (pair - 2u) << 4u;
                    sc0 = ((hw >> sh) & 15u)        | (((hy >> (sh + 6u))  & 3u) << 4u);
                    sc1 = ((hw >> (sh + 8u)) & 15u) | (((hy >> (sh + 14u)) & 3u) << 4u);
                    mn0 = ((hw >> (sh + 4u)) & 15u) | (((hz >> (sh + 6u))  & 3u) << 4u);
                    mn1 = ((hw >> (sh + 12u)) & 15u)| (((hz >> (sh + 14u)) & 3u) << 4u);
                }
                uint8_t rsc0 = 0u, rmn0 = 0u, rsc1 = 0u, rmn1 = 0u;
                rad_ggml_k4_scale_min(static_cast<int>(pair * 2u),     q, &rsc0, &rmn0);
                rad_ggml_k4_scale_min(static_cast<int>(pair * 2u + 1u), q, &rsc1, &rmn1);
                check(sc0 == rsc0 && mn0 == rmn0 && sc1 == rsc1 && mn1 == rmn1,
                      "Q5_K packed uint4 header scale/min matches rad_ggml_k4_scale_min");
            }
        }
    }

    // Regression test: CUDA aligned 8-lane Q5_K/Q6_K, 2-lane Q8_0/multi, and IQ3_XXS M=1 & M=3 parity
    // (including K=1280 = 5 superblocks to exercise blk+=4 tail path and K=2048 Qwen4 shape).
    if (cuda) {
        const uint32_t kShapes[] = { 1280u, 2048u };
        const uint32_t kMs[]     = { 1u, 3u };
        const si::DType kDts[]   = { si::DType::Q8_0, si::DType::Q5_K, si::DType::Q6_K, si::DType::IQ3_XXS };
        const uint32_t Nc = 64u;
        for (uint32_t Kc : kShapes) {
            for (uint32_t Mc : kMs) {
                std::vector<float> act_c(static_cast<std::size_t>(Mc) * Kc);
                for (std::size_t i = 0; i < act_c.size(); ++i)
                    act_c[i] = std::sin(static_cast<float>(i) * 0.017f + 0.3f) * 0.5f;
                std::vector<float> a_norm_c(Mc, 0.0f);
                for (uint32_t m = 0; m < Mc; ++m) {
                    double ns = 0.0;
                    for (uint32_t k = 0; k < Kc; ++k) ns += static_cast<double>(act_c[m * Kc + k]) * act_c[m * Kc + k];
                    a_norm_c[m] = static_cast<float>(std::sqrt(ns));
                }
                auto a_dev = cuda->allocate(act_c.size() * sizeof(float));
                auto c_dev = cuda->allocate(static_cast<std::size_t>(Mc) * Nc * sizeof(float));
                check(a_dev && c_dev, "cuda quant reg alloc");
                check(cuda->copy_to_device(**a_dev, 0, act_c.data(), act_c.size() * sizeof(float)).is_ok(), "cuda quant reg up A");

                for (si::DType dt : kDts) {
                    auto wb = make_valid_ggml_matrix(dt, Nc, Kc);
                    const std::size_t rb = si::dtype_nbytes(dt, Kc);
                    std::vector<float> wf(static_cast<std::size_t>(Nc) * Kc);
                    std::vector<float> wn(Nc, 0.0f);
                    for (uint32_t j = 0; j < Nc; ++j) {
                        si::dequantize_row(dt, wb.data() + j * rb, wf.data() + j * Kc, Kc);
                        double ns = 0.0;
                        for (uint32_t k = 0; k < Kc; ++k) ns += static_cast<double>(wf[j * Kc + k]) * wf[j * Kc + k];
                        wn[j] = static_cast<float>(std::sqrt(ns));
                    }
                    auto b_dev = cuda->allocate(wb.size());
                    check(static_cast<bool>(b_dev), "cuda quant reg alloc B");
                    check(cuda->copy_to_device(**b_dev, 0, wb.data(), wb.size()).is_ok(), "cuda quant reg up B");
                    si::GemmParams gp{};
                    gp.M = Mc; gp.N = Nc; gp.K = Kc; gp.trans_b = true; gp.b_dtype = dt;
                    check(cuda->op_gemm(cuda->default_stream(), **a_dev, **b_dev, **c_dev, gp).is_ok(), "cuda op_gemm reg");
                    check(cuda->synchronize().is_ok(), "cuda sync reg");
                    std::vector<float> got(static_cast<std::size_t>(Mc) * Nc);
                    check(cuda->copy_from_device(got.data(), **c_dev, 0, got.size() * sizeof(float)).is_ok(), "cuda dl C reg");
                    float max_rel = 0.0f;
                    for (uint32_t m = 0; m < Mc; ++m) {
                        for (uint32_t j = 0; j < Nc; ++j) {
                            const float ref = ref_dot_f32(act_c.data() + m * Kc, wf.data() + j * Kc, Kc);
                            const float denom = std::max(1e-3f, a_norm_c[m] * wn[j]);
                            max_rel = std::max(max_rel, std::fabs(ref - got[m * Nc + j]) / denom);
                        }
                    }
                    std::printf("  [cuda:0 M=%u K=%u] %-8s rel=%.5f\n", Mc, Kc, si::dtype_name(dt), max_rel);
                    check(max_rel < 5e-3f, "CUDA aligned quant GEMV M=1/M=3 parity");
                }

                // 3-way Q8_0 op_gemm_multi parity (exercises parity-grouped 2-lane k_gemv_q8_0_multi_m1/mb)
                const uint32_t Ns[3] = { 48u, 24u, 16u };
                std::vector<uint8_t> wb3[3];
                si::BufferPtr b3[3], c3[3];
                si::Device::GemmMultiOut mouts[3]{};
                for (int i = 0; i < 3; ++i) {
                    wb3[i] = make_valid_ggml_matrix(si::DType::Q8_0, Ns[i], Kc);
                    b3[i] = std::move(*cuda->allocate(wb3[i].size()));
                    c3[i] = std::move(*cuda->allocate(static_cast<std::size_t>(Mc) * Ns[i] * sizeof(float)));
                    check(cuda->copy_to_device(*b3[i], 0, wb3[i].data(), wb3[i].size()).is_ok(), "cuda multi up B");
                    mouts[i] = {b3[i].get(), c3[i].get(), Ns[i], 0u, Ns[i], si::DType::Q8_0, 1.0f, 0.0f};
                }
                check(cuda->op_gemm_multi(cuda->default_stream(), **a_dev, mouts, 3u, Mc, Kc).is_ok(), "cuda op_gemm_multi reg");
                check(cuda->synchronize().is_ok(), "cuda sync multi reg");
                float max_rel_m = 0.0f;
                const std::size_t rb8 = si::dtype_nbytes(si::DType::Q8_0, Kc);
                for (int i = 0; i < 3; ++i) {
                    std::vector<float> got(static_cast<std::size_t>(Mc) * Ns[i]);
                    check(cuda->copy_from_device(got.data(), *c3[i], 0, got.size() * sizeof(float)).is_ok(), "cuda dl multi");
                    std::vector<float> wf(Kc);
                    for (uint32_t j = 0; j < Ns[i]; ++j) {
                        si::dequantize_row(si::DType::Q8_0, wb3[i].data() + j * rb8, wf.data(), Kc);
                        double ns = 0.0;
                        for (uint32_t k = 0; k < Kc; ++k) ns += static_cast<double>(wf[k]) * wf[k];
                        const float wn = static_cast<float>(std::sqrt(ns));
                        for (uint32_t m = 0; m < Mc; ++m) {
                            const float ref = ref_dot_f32(act_c.data() + m * Kc, wf.data(), Kc);
                            const float denom = std::max(1e-3f, a_norm_c[m] * wn);
                            max_rel_m = std::max(max_rel_m, std::fabs(ref - got[m * Ns[i] + j]) / denom);
                        }
                    }
                }
                std::printf("  [cuda:0 M=%u K=%u] q8_multi rel=%.5f\n", Mc, Kc, max_rel_m);
                check(max_rel_m < 5e-3f, "CUDA aligned Q8_0 op_gemm_multi M=1/M=3 parity");
            }
        }
    }

    // ── IQ2_XXS / IQ2_XS / IQ2_S Q8_1 sdot4 & RadGgmlW32Q8 bit-exact host check ──
    {
        auto test_iq2_decode_unpack = [&]<int T>(si::DType dt, const char* name) {
            check(rad_ggml_uses_q8_1(T), "rad_ggml_uses_q8_1 must be true for IQ2");
            const uint32_t K = 512u;
            const auto row = make_valid_ggml_matrix(dt, 1u, K);
            std::vector<float> act(K);
            for (uint32_t i = 0; i < K; ++i) {
                act[i] = std::sin(static_cast<float>(i) * 0.13f + 0.4f) * 1.5f;
            }
            float max_w_diff = 0.0f;
            double ref_sum = 0.0, q8_sum = 0.0;
            for (int u = 0; u < static_cast<int>(K >> 5); ++u) {
                float wf[32];
                rad_ggml_decode32<T>(row.data(), u, wf);
                RadGgmlW32Q8 wu{};
                rad_ggml_unpack_w32_q8<T>(row.data(), u, &wu);
                check(wu.m0 == 0.0f && wu.m1 == 0.0f, "IQ2 RadGgmlW32Q8 bias must be zero");
                for (int j = 0; j < 32; ++j) {
                    const int8_t qv = static_cast<int8_t>((static_cast<uint32_t>(wu.q[j >> 2]) >> ((j & 3) * 8)) & 0xFFu);
                    const float rec = (j < 16 ? wu.d0 : wu.d1) * static_cast<float>(qv);
                    max_w_diff = std::max(max_w_diff, std::fabs(wf[j] - rec));
                }
                RadGgmlQ8_1 xq{};
                rad_ggml_quantize_q8_1(act.data() + u * 32, &xq);
                q8_sum += static_cast<double>(rad_ggml_dot32_q8_1<T>(row.data(), u, xq));
                for (int j = 0; j < 32; ++j) ref_sum += static_cast<double>(wf[j]) * static_cast<double>(act[u * 32 + j]);
            }
            const double rel = std::fabs(ref_sum - q8_sum) / std::max(1e-3, std::fabs(ref_sum));
            std::printf("  [host IQ2 sdot4] %-8s max_w_diff=%.2e dot_rel=%.5f\n", name, max_w_diff, rel);
            check(max_w_diff < 1e-6f, "IQ2 RadGgmlW32Q8 exact reconstruction parity");
            check(rel < 1.5e-2, "IQ2 rad_ggml_dot32_q8_1 parity vs f32");
        };
        test_iq2_decode_unpack.template operator()<RAD_GG_IQ2_XXS>(si::DType::IQ2_XXS, "iq2_xxs");
        test_iq2_decode_unpack.template operator()<RAD_GG_IQ2_XS>(si::DType::IQ2_XS, "iq2_xs");
        test_iq2_decode_unpack.template operator()<RAD_GG_IQ2_S>(si::DType::IQ2_S, "iq2_s");
    }

    // ── HIP IQ2 GEMM + Grouped H=2048 MoE (M=1/3/16) + MTP Argmax / 2-bit Draft Head ──
    {
        si::Device* hip = nullptr;
        for (si::Device* d : reg.devices()) {
            if (d->info().id.rfind("hip:", 0) == 0) { hip = d; break; }
        }
        if (hip) {
            // 1. HIP IQ2 GEMM parity across M=1, M=4, M=20
            const uint32_t Kh = 2048u, Nh = 64u;
            const si::DType iq2_dts[] = { si::DType::IQ2_XXS, si::DType::IQ2_XS, si::DType::IQ2_S };
            for (uint32_t Mh : { 1u, 4u, 20u }) {
                std::vector<float> a_host(static_cast<std::size_t>(Mh) * Kh);
                std::vector<float> a_norm(Mh, 0.0f);
                for (uint32_t m = 0; m < Mh; ++m) {
                    double ss = 0.0;
                    for (uint32_t k = 0; k < Kh; ++k) {
                        const float v = std::sin(static_cast<float>(m * 31u + k) * 0.037f) * 0.5f;
                        a_host[static_cast<std::size_t>(m) * Kh + k] = v;
                        ss += static_cast<double>(v) * v;
                    }
                    a_norm[m] = static_cast<float>(std::sqrt(ss));
                }
                auto a_dev = hip->allocate(a_host.size() * sizeof(float));
                auto c_dev = hip->allocate(static_cast<std::size_t>(Mh) * Nh * sizeof(float));
                check(a_dev.is_ok() && c_dev.is_ok(), "hip iq2 alloc A/C");
                check(hip->copy_to_device(**a_dev, 0, a_host.data(), a_host.size() * sizeof(float)).is_ok(), "hip iq2 up A");
                for (si::DType dt : iq2_dts) {
                    const auto b_host = make_valid_ggml_matrix(dt, Nh, Kh);
                    auto b_dev = hip->allocate(b_host.size());
                    check(b_dev.is_ok(), "hip iq2 alloc B");
                    check(hip->copy_to_device(**b_dev, 0, b_host.data(), b_host.size()).is_ok(), "hip iq2 up B");
                    check(hip->op_gemm(hip->default_stream(), **a_dev, **b_dev, **c_dev,
                                       {.M = Mh, .N = Nh, .K = Kh, .trans_b = true, .b_dtype = dt}).is_ok(),
                          "hip iq2 op_gemm");
                    check(hip->synchronize().is_ok(), "hip iq2 sync");
                    std::vector<float> got(static_cast<std::size_t>(Mh) * Nh);
                    check(hip->copy_from_device(got.data(), **c_dev, 0, got.size() * sizeof(float)).is_ok(), "hip iq2 dl C");
                    const std::size_t rb = si::dtype_nbytes(dt, Kh);
                    std::vector<float> wf(Kh);
                    float max_rel = 0.0f;
                    for (uint32_t j = 0; j < Nh; ++j) {
                        si::dequantize_row(dt, b_host.data() + j * rb, wf.data(), Kh);
                        double ws = 0.0;
                        for (uint32_t k = 0; k < Kh; ++k) ws += static_cast<double>(wf[k]) * wf[k];
                        const float wn = static_cast<float>(std::sqrt(ws));
                        for (uint32_t m = 0; m < Mh; ++m) {
                            const float ref = ref_dot_f32(a_host.data() + static_cast<std::size_t>(m) * Kh, wf.data(), Kh);
                            const float denom = std::max(1e-3f, a_norm[m] * wn);
                            max_rel = std::max(max_rel, std::fabs(ref - got[static_cast<std::size_t>(m) * Nh + j]) / denom);
                        }
                    }
                    std::printf("  [hip:0 GEMM M=%2u K=%u] %-8s rel=%.5f\n", Mh, Kh, si::dtype_name(dt), max_rel);
                    check(max_rel < 6e-3f, "HIP IQ2 op_gemm parity");
                }
            }

            // 2. HIP Grouped H=2048 FF=512 MoE FFN parity across M=1 (decode), M=3 (MTP verify msmall_q8out), M=16 (prefill mixed_h2048)
            struct MoeCase { si::DType g, u, d; const char* tag; };
            const MoeCase moe_cases[] = {
                { si::DType::IQ2_XS,  si::DType::IQ2_XS,  si::DType::IQ2_S,   "iq2_xs/iq2_s" },
                { si::DType::IQ2_S,   si::DType::IQ2_S,   si::DType::IQ3_XXS, "iq2_s/iq3_xxs" },
                { si::DType::IQ2_XXS, si::DType::IQ2_XXS, si::DType::IQ2_XXS, "iq2_xxs" },
            };
            const uint32_t H = 2048u, FF = 512u, E = 16u, top_k = 4u;
            for (const auto& mc : moe_cases) {
                const auto g_host = make_valid_ggml_matrix(mc.g, E * FF, H);
                const auto u_host = make_valid_ggml_matrix(mc.u, E * FF, H);
                const auto d_host = make_valid_ggml_matrix(mc.d, E * H, FF);
                auto g_dev = hip->allocate(g_host.size());
                auto u_dev = hip->allocate(u_host.size());
                auto d_dev = hip->allocate(d_host.size());
                check(g_dev.is_ok() && u_dev.is_ok() && d_dev.is_ok(), "hip iq2 moe alloc weights");
                check(hip->copy_to_device(**g_dev, 0, g_host.data(), g_host.size()).is_ok(), "hip moe up G");
                check(hip->copy_to_device(**u_dev, 0, u_host.data(), u_host.size()).is_ok(), "hip moe up U");
                check(hip->copy_to_device(**d_dev, 0, d_host.data(), d_host.size()).is_ok(), "hip moe up D");

                // Pre-dequantize expert weights once on CPU for fast reference verification
                const std::size_t g_rb = si::dtype_nbytes(mc.g, H);
                const std::size_t u_rb = si::dtype_nbytes(mc.u, H);
                const std::size_t d_rb = si::dtype_nbytes(mc.d, FF);
                std::vector<float> g_f32(static_cast<std::size_t>(E) * FF * H);
                std::vector<float> u_f32(static_cast<std::size_t>(E) * FF * H);
                std::vector<float> d_f32(static_cast<std::size_t>(E) * H * FF);
                for (uint32_t r = 0; r < E * FF; ++r) {
                    si::dequantize_row(mc.g, g_host.data() + static_cast<std::size_t>(r) * g_rb,
                                       g_f32.data() + static_cast<std::size_t>(r) * H, H);
                    si::dequantize_row(mc.u, u_host.data() + static_cast<std::size_t>(r) * u_rb,
                                       u_f32.data() + static_cast<std::size_t>(r) * H, H);
                }
                for (uint32_t r = 0; r < E * H; ++r) {
                    si::dequantize_row(mc.d, d_host.data() + static_cast<std::size_t>(r) * d_rb,
                                       d_f32.data() + static_cast<std::size_t>(r) * FF, FF);
                }

                for (uint32_t Mm : { 1u, 3u, 16u, 48u }) {
                    std::vector<float> x_host(static_cast<std::size_t>(Mm) * H);
                    std::vector<int32_t> tids(static_cast<std::size_t>(Mm) * top_k);
                    std::vector<float> tw(static_cast<std::size_t>(Mm) * top_k);
                    for (uint32_t m = 0; m < Mm; ++m) {
                        for (uint32_t k = 0; k < H; ++k) {
                            x_host[static_cast<std::size_t>(m) * H + k] =
                                std::cos(static_cast<float>(m * 17u + k) * 0.023f) * 0.4f;
                        }
                        for (uint32_t k = 0; k < top_k; ++k) {
                            // Deliberately overlap experts across tokens so grouped reuse paths are exercised!
                            tids[static_cast<std::size_t>(m) * top_k + k] = static_cast<int32_t>((m + k * 3u) % E);
                            tw[static_cast<std::size_t>(m) * top_k + k] = 0.25f;
                        }
                    }
                    auto x_dev  = hip->allocate(x_host.size() * sizeof(float));
                    auto id_dev = hip->allocate(tids.size() * sizeof(int32_t));
                    auto w_dev  = hip->allocate(tw.size() * sizeof(float));
                    auto o_dev  = hip->allocate(x_host.size() * sizeof(float));
                    check(x_dev.is_ok() && id_dev.is_ok() && w_dev.is_ok() && o_dev.is_ok(), "hip moe alloc io");
                    check(hip->copy_to_device(**x_dev, 0, x_host.data(), x_host.size() * sizeof(float)).is_ok(), "hip moe up X");
                    check(hip->copy_to_device(**id_dev, 0, tids.data(), tids.size() * sizeof(int32_t)).is_ok(), "hip moe up ids");
                    check(hip->copy_to_device(**w_dev, 0, tw.data(), tw.size() * sizeof(float)).is_ok(), "hip moe up tw");

                    si::MoeFusedParams mp{};
                    mp.M = Mm; mp.H = H; mp.FF = FF; mp.num_experts = E; mp.top_k = top_k;
                    mp.gate_dtype = mc.g; mp.up_dtype = mc.u; mp.down_dtype = mc.d;
                    mp.preselected_topk = true;
                    check(hip->op_moe_fused_ffn(hip->default_stream(), **x_dev, **id_dev,
                                                **g_dev, **u_dev, **d_dev, **o_dev, mp,
                                                nullptr, nullptr, nullptr, nullptr, w_dev->get()).is_ok(),
                          "hip iq2 op_moe_fused_ffn");
                    check(hip->synchronize().is_ok(), "hip moe sync");
                    std::vector<float> got(static_cast<std::size_t>(Mm) * H);
                    check(hip->copy_from_device(got.data(), **o_dev, 0, got.size() * sizeof(float)).is_ok(), "hip moe dl out");

                    // CPU F32 reference
                    std::vector<float> ref(static_cast<std::size_t>(Mm) * H, 0.0f);
                    std::vector<float> act(FF);
                    for (uint32_t m = 0; m < Mm; ++m) {
                        const float* xm = x_host.data() + static_cast<std::size_t>(m) * H;
                        for (uint32_t k = 0; k < top_k; ++k) {
                            const uint32_t eid = static_cast<uint32_t>(tids[static_cast<std::size_t>(m) * top_k + k]);
                            const float wgt = tw[static_cast<std::size_t>(m) * top_k + k];
                            const float* ge = g_f32.data() + static_cast<std::size_t>(eid) * FF * H;
                            const float* ue = u_f32.data() + static_cast<std::size_t>(eid) * FF * H;
                            const float* de = d_f32.data() + static_cast<std::size_t>(eid) * H * FF;
                            for (uint32_t f = 0; f < FF; ++f) {
                                const float gv = ref_dot_f32(xm, ge + static_cast<std::size_t>(f) * H, H);
                                const float uv = ref_dot_f32(xm, ue + static_cast<std::size_t>(f) * H, H);
                                act[f] = (gv / (1.0f + std::exp(-gv))) * uv;
                            }
                            for (uint32_t h = 0; h < H; ++h) {
                                ref[static_cast<std::size_t>(m) * H + h] +=
                                    wgt * ref_dot_f32(act.data(), de + static_cast<std::size_t>(h) * FF, FF);
                            }
                        }
                    }
                    double diff2 = 0.0, ref2 = 0.0;
                    for (std::size_t i = 0; i < ref.size(); ++i) {
                        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
                        diff2 += d * d;
                        ref2 += static_cast<double>(ref[i]) * ref[i];
                    }
                    const double rel_l2 = std::sqrt(diff2) / std::max(1e-6, std::sqrt(ref2));
                    std::printf("  [hip:0 MoE M=%2u H=%u FF=%u] %-14s rel_l2=%.5f\n", Mm, H, FF, mc.tag, rel_l2);
                    check(rel_l2 < 2.5e-2, "HIP IQ2 grouped MoE FFN parity");
                }
            }

            // 3. HIP MTP argmax ops (op_argmax_offset, op_argmax_batch_launch + read_argmax_results, op_argmax_rows)
            //    + 2-bit draft head build & exact-reranked argmax for Q6_K lm_head!
            {
                const uint32_t rows = 4u, cols = 4096u;
                std::vector<float> logits(static_cast<std::size_t>(rows) * cols, -2.0f);
                const int32_t expected[4] = { 17, 1029, 4095, 2500 };
                for (uint32_t r = 0; r < rows; ++r) {
                    for (uint32_t c = 0; c < cols; ++c) {
                        logits[static_cast<std::size_t>(r) * cols + c] = std::sin(static_cast<float>(r * 13u + c) * 0.1f);
                    }
                    logits[static_cast<std::size_t>(r) * cols + static_cast<uint32_t>(expected[r])] = 12.5f + static_cast<float>(r);
                }
                auto l_dev = hip->allocate(logits.size() * sizeof(float));
                check(l_dev.is_ok(), "hip argmax alloc");
                check(hip->copy_to_device(**l_dev, 0, logits.data(), logits.size() * sizeof(float)).is_ok(), "hip argmax up");

                for (uint32_t r = 0; r < rows; ++r) {
                    auto ao = hip->op_argmax_offset(hip->default_stream(), **l_dev,
                                                    static_cast<std::size_t>(r) * cols, cols);
                    check(ao.is_ok() && *ao == expected[r], "hip op_argmax_offset exact match");
                }
                check(hip->op_argmax_batch_launch(hip->default_stream(), **l_dev, rows, cols).is_ok(),
                      "hip op_argmax_batch_launch");
                int32_t batch_ids[4] = {-1, -1, -1, -1};
                check(hip->read_argmax_results(hip->default_stream(), batch_ids, rows).is_ok(),
                      "hip read_argmax_results");
                for (uint32_t r = 0; r < rows; ++r) {
                    check(batch_ids[r] == expected[r], "hip read_argmax_results exact match");
                }
                auto rows_or = hip->op_argmax_rows(hip->default_stream(), **l_dev, rows, cols);
                check(rows_or.is_ok() && rows_or->size() == rows, "hip op_argmax_rows ok");
                if (rows_or) {
                    for (uint32_t r = 0; r < rows; ++r) {
                        check((*rows_or)[r] == expected[r], "hip op_argmax_rows exact match");
                    }
                }

                // 2-bit MTP draft head build + exact Q6_K rerank argmax parity
                const uint32_t V = 4096u, K = 2048u;
                auto w_q6 = make_valid_ggml_matrix(si::DType::Q6_K, V, K);
                const std::size_t rb_q6 = si::dtype_nbytes(si::DType::Q6_K, K);
                std::vector<float> wf(K);
                // Align x_dh with a planted target row (+ small perturbation) so the 2-bit screener + Q6_K rerank
                // must recover the exact argmax across all 4096 rows.
                std::vector<float> x_dh(K);
                si::dequantize_row(si::DType::Q6_K, w_q6.data() + static_cast<std::size_t>(2731u) * rb_q6, x_dh.data(), K);
                for (uint32_t k = 0; k < K; ++k) x_dh[k] += std::cos(static_cast<float>(k) * 0.019f) * 0.05f;
                // Compute CPU exact Q6_K argmax
                int32_t ref_best = 0;
                float ref_max = -1e30f;
                for (uint32_t v = 0; v < V; ++v) {
                    si::dequantize_row(si::DType::Q6_K, w_q6.data() + static_cast<std::size_t>(v) * rb_q6, wf.data(), K);
                    const float dot = ref_dot_f32(x_dh.data(), wf.data(), K);
                    if (dot > ref_max) { ref_max = dot; ref_best = static_cast<int32_t>(v); }
                }
                auto w_dev = hip->allocate(w_q6.size());
                auto x_dev = hip->allocate(x_dh.size() * sizeof(float));
                auto s_dev = hip->allocate(static_cast<std::size_t>(V) * (K >> 4u) * sizeof(uint32_t));
                auto c_dev = hip->allocate(static_cast<std::size_t>(V) * (K >> 6u) * sizeof(uint16_t));
                check(w_dev.is_ok() && x_dev.is_ok() && s_dev.is_ok() && c_dev.is_ok(), "hip dhead alloc");
                check(hip->copy_to_device(**w_dev, 0, w_q6.data(), w_q6.size()).is_ok(), "hip dhead up W");
                check(hip->copy_to_device(**x_dev, 0, x_dh.data(), x_dh.size() * sizeof(float)).is_ok(), "hip dhead up X");
                check(hip->op_build_draft_head_1bit(hip->default_stream(), **w_dev, si::DType::Q6_K, V, K, **s_dev, **c_dev).is_ok(),
                      "hip op_build_draft_head_1bit Q6_K");
                auto dh_tok = hip->op_draft_head_1bit_argmax(hip->default_stream(), **x_dev, **s_dev, **c_dev,
                                                             **w_dev, si::DType::Q6_K, V, K);
                check(dh_tok.is_ok(), "hip op_draft_head_1bit_argmax Q6_K ok");
                if (dh_tok) {
                    std::printf("  [hip:0 2-bit MTP draft head Q6_K V=%u] got=%d ref=%d\n", V, *dh_tok, ref_best);
                    check(*dh_tok == ref_best, "hip 2-bit draft head Q6_K exact argmax match");
                }
            }

            // 4. HIP Q5_K RDNA3 WMMA prefill parity (M=16 -> 16x64_db, M=68 -> 64x128_db, plus ldc guard)
            {
                const uint32_t K5 = 512u, N5 = 192u, ldc5 = 256u;
                const auto b5 = make_valid_ggml_matrix(si::DType::Q5_K, N5, K5);
                auto b5_dev = hip->allocate(b5.size());
                check(b5_dev.is_ok(), "hip q5_k wmma alloc B");
                check(hip->copy_to_device(**b5_dev, 0, b5.data(), b5.size()).is_ok(), "hip q5_k wmma up B");
                const std::size_t rb5 = si::dtype_nbytes(si::DType::Q5_K, K5);
                std::vector<float> b5_f32(static_cast<std::size_t>(N5) * K5);
                std::vector<float> bn5(N5, 0.0f);
                for (uint32_t n = 0; n < N5; ++n) {
                    si::dequantize_row(si::DType::Q5_K, b5.data() + static_cast<std::size_t>(n) * rb5,
                                       b5_f32.data() + static_cast<std::size_t>(n) * K5, K5);
                    double ws = 0.0;
                    for (uint32_t k = 0; k < K5; ++k) ws += static_cast<double>(b5_f32[static_cast<std::size_t>(n) * K5 + k]) *
                                                           b5_f32[static_cast<std::size_t>(n) * K5 + k];
                    bn5[n] = static_cast<float>(std::sqrt(ws));
                }
                for (uint32_t M5 : { 16u, 68u }) {
                    std::vector<float> a5(static_cast<std::size_t>(M5) * K5);
                    std::vector<float> an5(M5, 0.0f);
                    for (uint32_t m = 0; m < M5; ++m) {
                        double ss = 0.0;
                        for (uint32_t k = 0; k < K5; ++k) {
                            const float v = std::sin(static_cast<float>(m * 19u + k) * 0.041f) * 0.6f;
                            a5[static_cast<std::size_t>(m) * K5 + k] = v;
                            ss += static_cast<double>(v) * v;
                        }
                        an5[m] = static_cast<float>(std::sqrt(ss));
                    }
                    std::vector<float> c_init(static_cast<std::size_t>(M5) * ldc5, -77.5f);
                    auto a5_dev = hip->allocate(a5.size() * sizeof(float));
                    auto c5_dev = hip->allocate(c_init.size() * sizeof(float));
                    check(a5_dev.is_ok() && c5_dev.is_ok(), "hip q5_k wmma alloc A/C");
                    check(hip->copy_to_device(**a5_dev, 0, a5.data(), a5.size() * sizeof(float)).is_ok(), "hip q5_k up A");
                    check(hip->copy_to_device(**c5_dev, 0, c_init.data(), c_init.size() * sizeof(float)).is_ok(), "hip q5_k up C");
                    check(hip->op_gemm(hip->default_stream(), **a5_dev, **b5_dev, **c5_dev,
                                       {.M = M5, .N = N5, .K = K5, .trans_b = true, .b_dtype = si::DType::Q5_K, .ldc = ldc5}).is_ok(),
                          "hip q5_k wmma op_gemm");
                    check(hip->synchronize().is_ok(), "hip q5_k wmma sync");
                    std::vector<float> got(c_init.size());
                    check(hip->copy_from_device(got.data(), **c5_dev, 0, got.size() * sizeof(float)).is_ok(), "hip q5_k dl C");
                    float max_rel = 0.0f;
                    bool ldc_ok = true;
                    for (uint32_t m = 0; m < M5; ++m) {
                        for (uint32_t n = 0; n < N5; ++n) {
                            const float ref = ref_dot_f32(a5.data() + static_cast<std::size_t>(m) * K5,
                                                          b5_f32.data() + static_cast<std::size_t>(n) * K5, K5);
                            const float denom = std::max(1e-3f, an5[m] * bn5[n]);
                            max_rel = std::max(max_rel, std::fabs(ref - got[static_cast<std::size_t>(m) * ldc5 + n]) / denom);
                        }
                        for (uint32_t n = N5; n < ldc5; ++n) {
                            if (got[static_cast<std::size_t>(m) * ldc5 + n] != -77.5f) ldc_ok = false;
                        }
                    }
                    std::printf("  [hip:0 WMMA M=%2u q5_k] rel=%.6f ldc_guard=%d\n", M5, max_rel, ldc_ok ? 1 : 0);
                    check(max_rel < 2e-3f && ldc_ok, "HIP Q5_K RDNA3 WMMA parity & ldc guard");
                }
            }

            // 5. HIP op_hc_read_fused for up_dtype = Q6_K / Q5_K / Q4_K (M=1 & M=4, with prev_y/prev_inj + cached XQ8)
            {
                const uint32_t H = 256u, HC = 4u, LR = 256u, HN = HC * H;
                const auto w_dn = make_valid_ggml_matrix(si::DType::Q8_0, LR + HC, HN);
                auto w_dn_dev = hip->allocate(w_dn.size());
                check(w_dn_dev.is_ok(), "hip hc alloc dn");
                check(hip->copy_to_device(**w_dn_dev, 0, w_dn.data(), w_dn.size()).is_ok(), "hip hc up dn");
                std::vector<float> w_norm(HN);
                for (uint32_t i = 0; i < HN; ++i) w_norm[i] = 0.8f + 0.3f * std::sin(static_cast<float>(i) * 0.07f);
                auto wn_dev = hip->allocate(w_norm.size() * sizeof(float));
                check(wn_dev.is_ok(), "hip hc alloc wn");
                check(hip->copy_to_device(**wn_dev, 0, w_norm.data(), w_norm.size() * sizeof(float)).is_ok(), "hip hc up wn");

                const std::size_t dn_rb = si::dtype_nbytes(si::DType::Q8_0, HN);
                std::vector<float> w_dn_f32(static_cast<std::size_t>(LR + HC) * HN);
                for (uint32_t r = 0; r < LR + HC; ++r) {
                    si::dequantize_row(si::DType::Q8_0, w_dn.data() + static_cast<std::size_t>(r) * dn_rb,
                                       w_dn_f32.data() + static_cast<std::size_t>(r) * HN, HN);
                }

                for (si::DType up_dt : { si::DType::Q6_K, si::DType::Q5_K, si::DType::Q4_K, si::DType::Q8_0 }) {
                    const auto w_up = make_valid_ggml_matrix(up_dt, HN, LR);
                    auto w_up_dev = hip->allocate(w_up.size());
                    check(w_up_dev.is_ok(), "hip hc alloc up");
                    check(hip->copy_to_device(**w_up_dev, 0, w_up.data(), w_up.size()).is_ok(), "hip hc up up");
                    const std::size_t up_rb = si::dtype_nbytes(up_dt, LR);
                    std::vector<float> w_up_f32(static_cast<std::size_t>(HN) * LR);
                    for (uint32_t r = 0; r < HN; ++r) {
                        si::dequantize_row(up_dt, w_up.data() + static_cast<std::size_t>(r) * up_rb,
                                           w_up_f32.data() + static_cast<std::size_t>(r) * LR, LR);
                    }
                    // Also allocate a small Q8_0 projection matrix to verify fused XQ8 cache reuse!
                    const uint32_t Np = 32u;
                    const auto w_p = make_valid_ggml_matrix(si::DType::Q8_0, Np, H);
                    auto w_p_dev = hip->allocate(w_p.size());
                    check(w_p_dev.is_ok(), "hip hc alloc wp");
                    check(hip->copy_to_device(**w_p_dev, 0, w_p.data(), w_p.size()).is_ok(), "hip hc up wp");
                    const std::size_t wp_rb = si::dtype_nbytes(si::DType::Q8_0, H);
                    std::vector<float> wp_f32(static_cast<std::size_t>(Np) * H);
                    for (uint32_t r = 0; r < Np; ++r) {
                        si::dequantize_row(si::DType::Q8_0, w_p.data() + static_cast<std::size_t>(r) * wp_rb,
                                           wp_f32.data() + static_cast<std::size_t>(r) * H, H);
                    }

                    for (uint32_t Mh : { 1u, 4u, 16u, 68u }) {
                        std::vector<float> h_in(static_cast<std::size_t>(Mh) * HN);
                        std::vector<float> py(static_cast<std::size_t>(Mh) * H);
                        std::vector<float> pi(static_cast<std::size_t>(Mh) * HC);
                        for (std::size_t i = 0; i < h_in.size(); ++i) h_in[i] = std::sin(static_cast<float>(i) * 0.053f) * 0.7f;
                        for (std::size_t i = 0; i < py.size(); ++i) py[i] = std::cos(static_cast<float>(i) * 0.031f) * 0.4f;
                        for (std::size_t i = 0; i < pi.size(); ++i) pi[i] = 0.5f + 0.25f * static_cast<float>(i % 4u);

                        auto h_dev  = hip->allocate(h_in.size() * sizeof(float));
                        auto py_dev = hip->allocate(py.size() * sizeof(float));
                        auto pi_dev = hip->allocate(pi.size() * sizeof(float));
                        auto xo_dev = hip->allocate(static_cast<std::size_t>(Mh) * H * sizeof(float));
                        auto io_dev = hip->allocate(static_cast<std::size_t>(Mh) * HC * sizeof(float));
                        auto po_dev = hip->allocate(static_cast<std::size_t>(Mh) * Np * sizeof(float));
                        check(h_dev.is_ok() && py_dev.is_ok() && pi_dev.is_ok() && xo_dev.is_ok() && io_dev.is_ok() && po_dev.is_ok(),
                              "hip hc alloc io");
                        check(hip->copy_to_device(**h_dev, 0, h_in.data(), h_in.size() * sizeof(float)).is_ok(), "hip hc up h");
                        check(hip->copy_to_device(**py_dev, 0, py.data(), py.size() * sizeof(float)).is_ok(), "hip hc up py");
                        check(hip->copy_to_device(**pi_dev, 0, pi.data(), pi.size() * sizeof(float)).is_ok(), "hip hc up pi");

                        si::HcParams hp{};
                        hp.tokens = Mh; hp.hidden_dim = H; hp.hc_count = HC; hp.low_rank = LR;
                        hp.eps = 1e-6f; hp.add_one = false;
                        hp.down_inj_dtype = si::DType::Q8_0; hp.up_dtype = up_dt;
                        check(hip->op_hc_read_fused(hip->default_stream(), **h_dev, py_dev->get(), pi_dev->get(),
                                                    **wn_dev, **w_dn_dev, **w_up_dev, **xo_dev, **io_dev, hp).is_ok(),
                              "hip op_hc_read_fused Q6K/Q5K/Q4K");
                        // Immediately consume x_out with reuse_a_preq=true to verify fused XQ8 output!
                        check(hip->op_gemm(hip->default_stream(), **xo_dev, **w_p_dev, **po_dev,
                                           {.M = Mh, .N = Np, .K = H, .trans_b = true, .b_dtype = si::DType::Q8_0, .reuse_a_preq = true}).is_ok(),
                              "hip hc fused XQ8 consumer op_gemm");
                        check(hip->synchronize().is_ok(), "hip hc sync");

                        std::vector<float> got_x(static_cast<std::size_t>(Mh) * H);
                        std::vector<float> got_inj(static_cast<std::size_t>(Mh) * HC);
                        std::vector<float> got_p(static_cast<std::size_t>(Mh) * Np);
                        check(hip->copy_from_device(got_x.data(), **xo_dev, 0, got_x.size() * sizeof(float)).is_ok(), "hip hc dl x");
                        check(hip->copy_from_device(got_inj.data(), **io_dev, 0, got_inj.size() * sizeof(float)).is_ok(), "hip hc dl inj");
                        check(hip->copy_from_device(got_p.data(), **po_dev, 0, got_p.size() * sizeof(float)).is_ok(), "hip hc dl p");

                        // CPU reference
                        std::vector<float> ref_x(got_x.size(), 0.0f);
                        std::vector<float> ref_inj(got_inj.size(), 0.0f);
                        std::vector<float> ref_p(got_p.size(), 0.0f);
                        for (uint32_t m = 0; m < Mh; ++m) {
                            std::vector<float> hn_v(HN);
                            for (uint32_t c = 0; c < HC; ++c) {
                                double ss = 0.0;
                                for (uint32_t d = 0; d < H; ++d) {
                                    const float hv = h_in[m * HN + c * H + d] + pi[m * HC + c] * py[m * H + d];
                                    hn_v[c * H + d] = hv;
                                    ss += static_cast<double>(hv) * hv;
                                }
                                const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(H)) + 1e-6f);
                                for (uint32_t d = 0; d < H; ++d) hn_v[c * H + d] *= inv * w_norm[c * H + d];
                            }
                            std::vector<float> lo_v(LR);
                            for (uint32_t i = 0; i < LR; ++i) {
                                const float v = ref_dot_f32(hn_v.data(), w_dn_f32.data() + static_cast<std::size_t>(i) * HN, HN) * 0.25f;
                                lo_v[i] = v / (1.0f + std::exp(-v));
                            }
                            for (uint32_t c = 0; c < HC; ++c) {
                                const float v = ref_dot_f32(hn_v.data(), w_dn_f32.data() + static_cast<std::size_t>(LR + c) * HN, HN) * 0.25f;
                                ref_inj[m * HC + c] = 2.0f / (1.0f + std::exp(-v));
                            }
                            for (uint32_t d = 0; d < H; ++d) {
                                float acc = 0.0f;
                                for (uint32_t c = 0; c < HC; ++c) {
                                    const float gv = ref_dot_f32(lo_v.data(), w_up_f32.data() + static_cast<std::size_t>(c * H + d) * LR, LR);
                                    acc += (1.0f / (1.0f + std::exp(-gv))) * hn_v[c * H + d];
                                }
                                ref_x[m * H + d] = acc * 0.25f;
                            }

                        }
                        auto rel_l2 = [](const std::vector<float>& a, const std::vector<float>& b) {
                            double d2 = 0.0, r2 = 0.0;
                            for (std::size_t i = 0; i < a.size(); ++i) {
                                const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
                                d2 += d * d; r2 += static_cast<double>(b[i]) * b[i];
                            }
                            return std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
                        };
                        // Also run unfused GPU path on identical inputs to distinguish Q8_1 sensitivity from kernel bugs
                        auto h2_dev  = hip->allocate(h_in.size() * sizeof(float));
                        auto n2_dev  = hip->allocate(h_in.size() * sizeof(float));
                        auto li2_dev = hip->allocate(static_cast<std::size_t>(Mh) * (LR + HC) * sizeof(float));
                        auto lo2_dev = hip->allocate(static_cast<std::size_t>(Mh) * LR * sizeof(float));
                        auto ij2_dev = hip->allocate(static_cast<std::size_t>(Mh) * HC * sizeof(float));
                        auto g2_dev  = hip->allocate(h_in.size() * sizeof(float));
                        auto x2_dev  = hip->allocate(static_cast<std::size_t>(Mh) * H * sizeof(float));
                        check(hip->copy_to_device(**h2_dev, 0, h_in.data(), h_in.size() * sizeof(float)).is_ok(), "hc2 up h");
                        check(hip->op_hc_write(hip->default_stream(), **py_dev, **pi_dev, **h2_dev, hp).is_ok(), "hc2 wr");
                        check(hip->op_hc_norm(hip->default_stream(), **h2_dev, **wn_dev, **n2_dev, hp).is_ok(), "hc2 norm");
                        check(hip->op_gemm(hip->default_stream(), **n2_dev, **w_dn_dev, **li2_dev,
                                           {.M = Mh, .N = LR + HC, .K = HN, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok(), "hc2 dn");
                        check(hip->op_hc_split_gate(hip->default_stream(), **li2_dev, **lo2_dev, ij2_dev->get(), hp).is_ok(), "hc2 sp");
                        check(hip->op_gemm(hip->default_stream(), **lo2_dev, **w_up_dev, **g2_dev,
                                           {.M = Mh, .N = HN, .K = LR, .trans_b = true, .b_dtype = up_dt}).is_ok(), "hc2 up");
                        check(hip->op_hc_mix(hip->default_stream(), **n2_dev, **g2_dev, **x2_dev, hp).is_ok(), "hc2 mix");
                        check(hip->synchronize().is_ok(), "hc2 sync");
                        std::vector<float> unf_x(got_x.size());
                        check(hip->copy_from_device(unf_x.data(), **x2_dev, 0, unf_x.size() * sizeof(float)).is_ok(), "hc2 dl x");

                        for (uint32_t m = 0; m < Mh; ++m) {
                            for (uint32_t n = 0; n < Np; ++n) {
                                ref_p[m * Np + n] = ref_dot_f32(unf_x.data() + m * H, wp_f32.data() + static_cast<std::size_t>(n) * H, H);
                            }
                        }
                        const double rx_gpu = rel_l2(got_x, unf_x);
                        const double ri = rel_l2(got_inj, ref_inj);
                        const double rp = rel_l2(got_p, ref_p);
                        std::vector<float> unf_ij(got_inj.size());
                        check(hip->copy_from_device(unf_ij.data(), **ij2_dev, 0, unf_ij.size() * sizeof(float)).is_ok(), "hc2 dl ij");
                        float mdx = 0.0f, mdij = 0.0f; int bad_x = 0;
                        for (std::size_t i = 0; i < got_x.size(); ++i) { float d = std::fabs(got_x[i] - unf_x[i]); mdx = std::max(mdx, d); if (d > 1e-4f) ++bad_x; }
                        for (std::size_t i = 0; i < got_inj.size(); ++i) mdij = std::max(mdij, std::fabs(got_inj[i] - unf_ij[i]));
                        std::printf("  [hip:0 HC-FUSED M=%u up=%-4s] vs_unfused_gpu=%.6f (mdx=%.5f bad=%d/%zu mdij=%.6f) inj_rel=%.5f xq8_proj_rel=%.5f\n",
                                    Mh, si::dtype_name(up_dt), rx_gpu, mdx, bad_x, got_x.size(), mdij, ri, rp);

                        const double rx_lim = (Mh > 8u) ? 1e-3 : 1e-4;
                        check(rx_gpu < rx_lim && ri < 5e-3 && rp < 1e-2, "HIP op_hc_read_fused Q6K/Q5K/Q4K/Q8_0 parity");
                    }
                }
            }

            // 6. HIP op_gdn_step R=1 RDNA3 recurrence (seq_len=1, 4 w/ snap, 32 w/ pre-l2norm + F16_out preq reuse)
            {
                const uint32_t nk = 2u, nv = 4u, hk = 128u, hv = 128u, ck = 4u;
                const uint32_t q_dim = nk * hk, v_dim = nv * hv;
                const uint32_t conv_dim = 2u * q_dim + v_dim;
                const uint32_t qkvz_stride = conv_dim + v_dim;
                const uint32_t ba_stride = 2u * nv;
                std::vector<float> cw(static_cast<std::size_t>(conv_dim) * ck);
                std::vector<float> alog(nv), dtb(nv), nw(hv);
                for (std::size_t i = 0; i < cw.size(); ++i) cw[i] = std::sin(static_cast<float>(i) * 0.17f) * 0.2f;
                for (uint32_t i = 0; i < nv; ++i) { alog[i] = -0.3f - 0.1f * static_cast<float>(i); dtb[i] = -1.0f + 0.2f * static_cast<float>(i); }
                for (uint32_t i = 0; i < hv; ++i) nw[i] = 0.9f + 0.1f * std::cos(static_cast<float>(i) * 0.09f);
                auto cw_d = hip->allocate(cw.size() * sizeof(float));
                auto al_d = hip->allocate(alog.size() * sizeof(float));
                auto dt_d = hip->allocate(dtb.size() * sizeof(float));
                auto nw_d = hip->allocate(nw.size() * sizeof(float));
                check(cw_d.is_ok() && al_d.is_ok() && dt_d.is_ok() && nw_d.is_ok(), "hip gdn alloc params");
                check(hip->copy_to_device(**cw_d, 0, cw.data(), cw.size() * sizeof(float)).is_ok(), "gdn up cw");
                check(hip->copy_to_device(**al_d, 0, alog.data(), alog.size() * sizeof(float)).is_ok(), "gdn up al");
                check(hip->copy_to_device(**dt_d, 0, dtb.data(), dtb.size() * sizeof(float)).is_ok(), "gdn up dt");
                check(hip->copy_to_device(**nw_d, 0, nw.data(), nw.size() * sizeof(float)).is_ok(), "gdn up nw");

                // Small Q6_K output projection to verify fused F16_out preq cache at seq_len=32
                const uint32_t No = 64u;
                const auto wo_q6 = make_valid_ggml_matrix(si::DType::Q6_K, No, v_dim);
                auto wo_d = hip->allocate(wo_q6.size());
                check(wo_d.is_ok() && hip->copy_to_device(**wo_d, 0, wo_q6.data(), wo_q6.size()).is_ok(), "gdn up wo");
                const std::size_t wo_rb = si::dtype_nbytes(si::DType::Q6_K, v_dim);
                std::vector<float> wo_f32(static_cast<std::size_t>(No) * v_dim);
                for (uint32_t r = 0; r < No; ++r) {
                    si::dequantize_row(si::DType::Q6_K, wo_q6.data() + static_cast<std::size_t>(r) * wo_rb,
                                       wo_f32.data() + static_cast<std::size_t>(r) * v_dim, v_dim);
                }

                for (uint32_t sl : { 1u, 4u, 32u }) {
                    std::vector<float> qkvz(static_cast<std::size_t>(sl) * qkvz_stride);
                    std::vector<float> ba(static_cast<std::size_t>(sl) * ba_stride);
                    std::vector<float> cs_ref(static_cast<std::size_t>(conv_dim) * (ck - 1u), 0.0f);
                    std::vector<float> ss_ref(static_cast<std::size_t>(nv) * hv * hk, 0.0f);
                    for (std::size_t i = 0; i < qkvz.size(); ++i) qkvz[i] = std::sin(static_cast<float>(i) * 0.043f + sl) * 0.6f;
                    for (std::size_t i = 0; i < ba.size(); ++i) ba[i] = std::cos(static_cast<float>(i) * 0.21f) * 0.8f;
                    for (std::size_t i = 0; i < cs_ref.size(); ++i) cs_ref[i] = std::sin(static_cast<float>(i) * 0.11f) * 0.2f;
                    for (std::size_t i = 0; i < ss_ref.size(); ++i) ss_ref[i] = std::cos(static_cast<float>(i) * 0.07f) * 0.05f;

                    auto qkvz_d = hip->allocate(qkvz.size() * sizeof(float));
                    auto ba_d   = hip->allocate(ba.size() * sizeof(float));
                    auto cs_d   = hip->allocate(cs_ref.size() * sizeof(float));
                    auto ss_d   = hip->allocate(ss_ref.size() * sizeof(float));
                    auto out_d  = hip->allocate(static_cast<std::size_t>(sl) * v_dim * sizeof(float));
                    auto proj_d = hip->allocate(static_cast<std::size_t>(sl) * No * sizeof(float));
                    si::BufferPtr snap_c_d, snap_s_d;
                    if (sl == 4u) {
                        snap_c_d = std::move(*hip->allocate(static_cast<std::size_t>(sl - 1u) * cs_ref.size() * sizeof(float)));
                        snap_s_d = std::move(*hip->allocate(static_cast<std::size_t>(sl - 1u) * ss_ref.size() * sizeof(float)));
                    }
                    check(hip->copy_to_device(**qkvz_d, 0, qkvz.data(), qkvz.size() * sizeof(float)).is_ok(), "gdn up qkvz");
                    check(hip->copy_to_device(**ba_d, 0, ba.data(), ba.size() * sizeof(float)).is_ok(), "gdn up ba");
                    check(hip->copy_to_device(**cs_d, 0, cs_ref.data(), cs_ref.size() * sizeof(float)).is_ok(), "gdn up cs");
                    check(hip->copy_to_device(**ss_d, 0, ss_ref.data(), ss_ref.size() * sizeof(float)).is_ok(), "gdn up ss");

                    si::GdnGpuParams gp{};
                    gp.seq_len = sl; gp.conv_dim = conv_dim; gp.conv_kernel = ck;
                    gp.n_k_heads = nk; gp.n_v_heads = nv; gp.head_k_dim = hk; gp.head_v_dim = hv;
                    gp.qkvz_stride = qkvz_stride; gp.ba_stride = ba_stride;
                    gp.norm_eps = 1e-6f; gp.a_is_neg_exp = true; gp.sigmoid_gate = false;
                    gp.tiled_v_heads = false; gp.householder_count = 1u; gp.decay_min = 0.0f; gp.gate_before_norm = false;
                    check(hip->op_gdn_step(hip->default_stream(), **qkvz_d, nullptr, **ba_d, nullptr,
                                           **cw_d, al_d->get(), dt_d->get(), nw_d->get(),
                                           **cs_d, **ss_d, **out_d, gp,
                                           snap_c_d.get(), snap_s_d.get()).is_ok(), "hip op_gdn_step R=1");
                    check(hip->op_gemm(hip->default_stream(), **out_d, **wo_d, **proj_d,
                                       {.M = sl, .N = No, .K = v_dim, .trans_b = true, .b_dtype = si::DType::Q6_K, .reuse_a_preq = true}).is_ok(),
                          "hip gdn_out F16/Q8 preq consumer");
                    check(hip->synchronize().is_ok(), "gdn sync");

                    std::vector<float> got_o(static_cast<std::size_t>(sl) * v_dim);
                    std::vector<float> got_ss(ss_ref.size());
                    std::vector<float> got_p(static_cast<std::size_t>(sl) * No);
                    check(hip->copy_from_device(got_o.data(), **out_d, 0, got_o.size() * sizeof(float)).is_ok(), "gdn dl o");
                    check(hip->copy_from_device(got_ss.data(), **ss_d, 0, got_ss.size() * sizeof(float)).is_ok(), "gdn dl ss");
                    check(hip->copy_from_device(got_p.data(), **proj_d, 0, got_p.size() * sizeof(float)).is_ok(), "gdn dl p");

                    // CPU F32 exact reference for GDN R=1
                    std::vector<float> ref_o(got_o.size(), 0.0f);
                    std::vector<float> snap_s_ref;
                    if (sl == 4u) snap_s_ref.resize(static_cast<std::size_t>(sl - 1u) * ss_ref.size(), 0.0f);
                    for (uint32_t t = 0; t < sl; ++t) {
                        std::vector<float> co(conv_dim, 0.0f);
                        for (uint32_t c = 0; c < conv_dim; ++c) {
                            float acc = cs_ref[c * 3u + 0u] * cw[c * 4u + 0u] +
                                        cs_ref[c * 3u + 1u] * cw[c * 4u + 1u] +
                                        cs_ref[c * 3u + 2u] * cw[c * 4u + 2u] +
                                        qkvz[t * qkvz_stride + c] * cw[c * 4u + 3u];
                            cs_ref[c * 3u + 0u] = cs_ref[c * 3u + 1u];
                            cs_ref[c * 3u + 1u] = cs_ref[c * 3u + 2u];
                            cs_ref[c * 3u + 2u] = qkvz[t * qkvz_stride + c];
                            co[c] = acc / (1.0f + std::exp(-acc));
                        }
                        for (uint32_t h = 0; h < 2u * nk; ++h) {
                            double n2 = 0.0;
                            for (uint32_t d = 0; d < hk; ++d) { double v = co[h * hk + d]; n2 += v * v; }
                            float inv = 1.0f / std::sqrt(static_cast<float>(n2) + 1e-6f);
                            if (h < nk) inv /= std::sqrt(static_cast<float>(hk));
                            for (uint32_t d = 0; d < hk; ++d) co[h * hk + d] *= inv;
                        }
                        for (uint32_t vh = 0; vh < nv; ++vh) {
                            const uint32_t kh = vh / (nv / nk);
                            const float x_sp = ba[t * ba_stride + nv + vh] + dtb[vh];
                            const float sp = (x_sp > 20.0f) ? x_sp : std::log1p(std::exp(x_sp));
                            const float dec = std::exp(alog[vh] * sp);
                            const float beta = 1.0f / (1.0f + std::exp(-ba[t * ba_stride + vh]));
                            float* S = ss_ref.data() + static_cast<std::size_t>(vh) * hv * hk;
                            const float* qv = co.data() + kh * hk;
                            const float* kv = co.data() + q_dim + kh * hk;
                            const float* vv = co.data() + 2u * q_dim + vh * hv;
                            std::vector<float> oh(hv, 0.0f);
                            double os = 0.0;
                            for (uint32_t iv = 0; iv < hv; ++iv) {
                                float* Sr = S + iv * hk;
                                float pred = 0.0f;
                                for (uint32_t k = 0; k < hk; ++k) { Sr[k] *= dec; pred += Sr[k] * kv[k]; }
                                const float delta = beta * (vv[iv] - pred);
                                float outv = 0.0f;
                                for (uint32_t k = 0; k < hk; ++k) { Sr[k] += delta * kv[k]; outv += Sr[k] * qv[k]; }
                                oh[iv] = outv;
                                os += static_cast<double>(outv) * outv;
                            }
                            const float inv_rms = 1.0f / std::sqrt(static_cast<float>(os / hv) + 1e-6f);
                            for (uint32_t iv = 0; iv < hv; ++iv) {
                                const float zv = qkvz[t * qkvz_stride + conv_dim + vh * hv + iv];
                                const float silu_z = zv / (1.0f + std::exp(-zv));
                                ref_o[(t * nv + vh) * hv + iv] = oh[iv] * inv_rms * nw[iv] * silu_z;
                            }
                        }
                        if (sl == 4u && t + 1u < sl) {
                            std::memcpy(snap_s_ref.data() + static_cast<std::size_t>(t) * ss_ref.size(),
                                        ss_ref.data(), ss_ref.size() * sizeof(float));
                        }
                    }
                    std::vector<float> ref_p(got_p.size(), 0.0f);
                    for (uint32_t t = 0; t < sl; ++t) {
                        for (uint32_t n = 0; n < No; ++n) {
                            ref_p[t * No + n] = ref_dot_f32(ref_o.data() + t * v_dim, wo_f32.data() + static_cast<std::size_t>(n) * v_dim, v_dim);
                        }
                    }
                    auto rl2 = [](const std::vector<float>& a, const std::vector<float>& b) {
                        double d2 = 0.0, r2 = 0.0;
                        for (std::size_t i = 0; i < a.size(); ++i) {
                            double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
                            d2 += d * d; r2 += static_cast<double>(b[i]) * b[i];
                        }
                        return std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
                    };
                    const double ro = rl2(got_o, ref_o);
                    const double rs = rl2(got_ss, ss_ref);
                    const double rp = rl2(got_p, ref_p);
                    double rsn = 0.0;
                    if (sl == 4u) {
                        std::vector<float> got_snap(snap_s_ref.size());
                        check(hip->copy_from_device(got_snap.data(), *snap_s_d, 0, got_snap.size() * sizeof(float)).is_ok(), "gdn dl snap");
                        rsn = rl2(got_snap, snap_s_ref);
                    }
                    std::printf("  [hip:0 GDN-R1 sl=%2u] out_rel=%.6f ssm_rel=%.6f snap_rel=%.6f proj_rel=%.5f\n",
                                sl, ro, rs, rsn, rp);
                    const double ro_lim = (sl >= 16u) ? 1.5e-3 : 1e-4;
                    const double rp_lim = (sl >= 8u) ? 2e-3 : 1.5e-2;
                    check(ro < ro_lim && rs < ro_lim && rsn < 1e-4 && rp < rp_lim, "HIP GDN-R1 RDNA3 parity");
                }
            }

            // 6b. HIP op_gdn_step R=3 Chunk-16 WY RDNA3 WMMA parity (NemoChonk GDP shape: hk=128, hv=64, sl=32)
            {
                for (uint32_t sl : {12u, 32u}) { const uint32_t R = 3u, nk = 2u, nv = 4u, hk = 128u, hv = 64u, ck = 4u;
                const uint32_t q_dim = nk * hk, v_dim = nv * hv;
                const uint32_t conv_dim = (1u + R) * q_dim + R * v_dim;
                const uint32_t qkvz_stride = conv_dim + v_dim;
                const uint32_t ba_stride = R * nv;
                std::vector<float> cw(static_cast<std::size_t>(conv_dim) * ck);
                std::vector<float> alog(nv), dtb(nv), nw(hv), qkvz(static_cast<std::size_t>(sl) * qkvz_stride);
                std::vector<float> ba(static_cast<std::size_t>(sl) * ba_stride), asep(static_cast<std::size_t>(sl) * nv);
                for (std::size_t i = 0; i < cw.size(); ++i) cw[i] = std::sin(static_cast<float>(i) * 0.13f) * 0.15f;
                for (uint32_t i = 0; i < nv; ++i) { alog[i] = -0.35f - 0.1f * static_cast<float>(i); dtb[i] = -0.8f + 0.15f * static_cast<float>(i); }
                for (uint32_t i = 0; i < hv; ++i) nw[i] = 0.85f + 0.004f * static_cast<float>(i);
                for (std::size_t i = 0; i < qkvz.size(); ++i) qkvz[i] = std::sin(static_cast<float>(i) * 0.053f + 0.2f) * 0.35f;
                for (std::size_t i = 0; i < ba.size(); ++i) ba[i] = std::cos(static_cast<float>(i) * 0.27f) * 0.4f;
                for (std::size_t i = 0; i < asep.size(); ++i) asep[i] = std::sin(static_cast<float>(i) * 0.31f) * 0.4f;

                std::vector<float> cs_ref(static_cast<std::size_t>(conv_dim) * (ck - 1u), 0.0f);
                std::vector<float> ss_ref(static_cast<std::size_t>(nv) * hv * hk, 0.0f);
                std::vector<float> ref_o(static_cast<std::size_t>(sl) * v_dim, 0.0f);
                for (uint32_t t = 0; t < sl; ++t) {
                    std::vector<float> co(conv_dim, 0.0f);
                    for (uint32_t d = 0; d < conv_dim; ++d) {
                        float acc = 0.0f;
                        for (uint32_t k = 0; k < ck - 1u; ++k) acc += cs_ref[d * (ck - 1u) + k] * cw[d * ck + k];
                        const float x_cur = qkvz[t * qkvz_stride + d];
                        acc += x_cur * cw[d * ck + (ck - 1u)];
                        for (uint32_t k = 0; k + 1u < ck - 1u; ++k) cs_ref[d * (ck - 1u) + k] = cs_ref[d * (ck - 1u) + k + 1u];
                        cs_ref[d * (ck - 1u) + (ck - 2u)] = x_cur;
                        co[d] = acc / (1.0f + std::exp(-acc));
                    }
                    const float inv_s = 1.0f / std::sqrt(static_cast<float>(hk));
                    for (uint32_t kh = 0; kh < nk; ++kh) {
                        float qn = 1e-6f;
                        for (uint32_t i = 0; i < hk; ++i) { float v = co[kh * hk + i]; qn += v * v; }
                        const float iq = inv_s / std::sqrt(qn);
                        for (uint32_t i = 0; i < hk; ++i) co[kh * hk + i] *= iq;
                        for (uint32_t r = 0; r < R; ++r) {
                            float kn = 1e-6f;
                            for (uint32_t i = 0; i < hk; ++i) { float v = co[q_dim + (r * nk + kh) * hk + i]; kn += v * v; }
                            const float ik = 1.0f / std::sqrt(kn);
                            for (uint32_t i = 0; i < hk; ++i) co[q_dim + (r * nk + kh) * hk + i] *= ik;
                        }
                    }
                    for (uint32_t vh = 0; vh < nv; ++vh) {
                        const uint32_t kh = vh / (nv / nk);
                        const float x_sp = asep[t * nv + vh] + dtb[vh];
                        const float sp = (x_sp > 20.0f) ? x_sp : std::log1pf(std::exp(x_sp));
                        const float dec = std::exp(-std::exp(alog[vh]) * sp);
                        float* S = ss_ref.data() + static_cast<std::size_t>(vh) * hv * hk;
                        for (uint32_t i = 0; i < hv * hk; ++i) S[i] *= dec;
                        for (uint32_t r = 0; r < R; ++r) {
                            const float beta = 1.0f / (1.0f + std::exp(-ba[t * ba_stride + r * nv + vh]));
                            const float* kp = co.data() + q_dim + (r * nk + kh) * hk;
                            const float* vp = co.data() + (1u + R) * q_dim + (r * nv + vh) * hv;
                            for (uint32_t iv = 0; iv < hv; ++iv) {
                                float pred = 0.0f;
                                for (uint32_t ik = 0; ik < hk; ++ik) pred += S[iv * hk + ik] * kp[ik];
                                const float delta = beta * (vp[iv] - pred);
                                for (uint32_t ik = 0; ik < hk; ++ik) S[iv * hk + ik] += delta * kp[ik];
                            }
                        }
                        const float* qp = co.data() + kh * hk;
                        float ss_n = 0.0f;
                        std::vector<float> ov(hv, 0.0f);
                        for (uint32_t iv = 0; iv < hv; ++iv) {
                            float acc = 0.0f;
                            for (uint32_t ik = 0; ik < hk; ++ik) acc += S[iv * hk + ik] * qp[ik];
                            ov[iv] = acc; ss_n += acc * acc;
                        }
                        const float inv_n = 1.0f / std::sqrt(ss_n / static_cast<float>(hv) + 1e-6f);
                        for (uint32_t iv = 0; iv < hv; ++iv) {
                            const float z = qkvz[t * qkvz_stride + conv_dim + vh * hv + iv];
                            const float g = z / (1.0f + std::exp(-z));
                            ref_o[t * v_dim + vh * hv + iv] = ov[iv] * inv_n * nw[iv] * g;
                        }
                    }
                }

                auto cw_d = *hip->allocate(cw.size() * sizeof(float));
                auto al_d = *hip->allocate(alog.size() * sizeof(float));
                auto dt_d = *hip->allocate(dtb.size() * sizeof(float));
                auto nw_d = *hip->allocate(nw.size() * sizeof(float));
                auto qz_d = *hip->allocate(qkvz.size() * sizeof(float));
                auto ba_d = *hip->allocate(ba.size() * sizeof(float));
                auto as_d = *hip->allocate(asep.size() * sizeof(float));
                auto cs_d = *hip->allocate(cs_ref.size() * sizeof(float));
                auto ss_d = *hip->allocate(ss_ref.size() * sizeof(float));
                auto oo_d = *hip->allocate(ref_o.size() * sizeof(float));
                std::vector<float> z_cs(cs_ref.size(), 0.0f), z_ss(ss_ref.size(), 0.0f);
                check(hip->copy_to_device(*cw_d, 0, cw.data(), cw.size() * sizeof(float)).is_ok(), "gdn3 h2d cw");
                check(hip->copy_to_device(*al_d, 0, alog.data(), alog.size() * sizeof(float)).is_ok(), "gdn3 h2d al");
                check(hip->copy_to_device(*dt_d, 0, dtb.data(), dtb.size() * sizeof(float)).is_ok(), "gdn3 h2d dt");
                check(hip->copy_to_device(*nw_d, 0, nw.data(), nw.size() * sizeof(float)).is_ok(), "gdn3 h2d nw");
                check(hip->copy_to_device(*qz_d, 0, qkvz.data(), qkvz.size() * sizeof(float)).is_ok(), "gdn3 h2d qz");
                check(hip->copy_to_device(*ba_d, 0, ba.data(), ba.size() * sizeof(float)).is_ok(), "gdn3 h2d ba");
                check(hip->copy_to_device(*as_d, 0, asep.data(), asep.size() * sizeof(float)).is_ok(), "gdn3 h2d as");
                check(hip->copy_to_device(*cs_d, 0, z_cs.data(), z_cs.size() * sizeof(float)).is_ok(), "gdn3 h2d cs");
                check(hip->copy_to_device(*ss_d, 0, z_ss.data(), z_ss.size() * sizeof(float)).is_ok(), "gdn3 h2d ss");

                si::GdnGpuParams gp3{};
                gp3.seq_len = sl; gp3.conv_dim = conv_dim; gp3.conv_kernel = ck;
                gp3.n_k_heads = nk; gp3.n_v_heads = nv; gp3.head_k_dim = hk; gp3.head_v_dim = hv;
                gp3.qkvz_stride = qkvz_stride; gp3.ba_stride = ba_stride;
                gp3.norm_eps = 1e-6f; gp3.a_is_neg_exp = false; gp3.sigmoid_gate = false; gp3.householder_count = R;
                check(hip->op_gdn_step(hip->default_stream(), *qz_d, nullptr, *ba_d, as_d.get(),
                                       *cw_d, al_d.get(), dt_d.get(), nw_d.get(),
                                       *cs_d, *ss_d, *oo_d, gp3).is_ok(), "gdn3 op");
                check(hip->synchronize().is_ok(), "gdn3 sync");
                std::vector<float> got_o(ref_o.size()), got_ss(ss_ref.size());
                check(hip->copy_from_device(got_o.data(), *oo_d, 0, got_o.size() * sizeof(float)).is_ok(), "gdn3 d2h o");
                check(hip->copy_from_device(got_ss.data(), *ss_d, 0, got_ss.size() * sizeof(float)).is_ok(), "gdn3 d2h ss");
                auto rl2_3 = [](const std::vector<float>& a, const std::vector<float>& b) {
                    double d2 = 0.0, r2 = 0.0;
                    for (std::size_t i = 0; i < a.size(); ++i) {
                        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
                        d2 += d * d; r2 += static_cast<double>(b[i]) * static_cast<double>(b[i]);
                    }
                    return std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
                };
                const double ro3 = rl2_3(got_o, ref_o);
                const double rs3 = rl2_3(got_ss, ss_ref);
                std::printf("  [hip:0 GDN-R3 sl=%2u hv=%u] out_rel=%.6f ssm_rel=%.6f\n", sl, hv, ro3, rs3);
                check(ro3 < 1.5e-3 && rs3 < 1.5e-3, "HIP GDN-R3 Chunk-16 RDNA3 parity"); }
            }
        }
    }

    // Vulkan native MXFP8 (code 27) GEMM (ldc=0 & ldc!=0) + Embedding parity
    if (si::Device* vk = reg.find_device("vulkan:0")) {
        const uint32_t M = 3u, N = 32u, K = 256u, LDC = 48u;
        uint32_t lcg = 202612u;
        auto next_f = [&]() -> float {
            lcg = lcg * 1664525u + 1013904223u;
            return (static_cast<float>(lcg & 0xFFFFu) / 32768.0f) - 1.0f;
        };
        std::vector<float> a_h(M * K);
        for (float& v : a_h) v = next_f();

        const uint32_t nb32 = K / 32u;
        const std::size_t row_b = K + nb32;
        std::vector<uint8_t> b_mx8(static_cast<std::size_t>(N) * row_b, 0u);
        std::vector<float> b_ref(static_cast<std::size_t>(N) * K, 0.0f);
        for (uint32_t n = 0; n < N; ++n) {
            uint8_t* brow = b_mx8.data() + static_cast<std::size_t>(n) * row_b;
            for (uint32_t b = 0; b < nb32; ++b) {
                brow[K + b] = static_cast<uint8_t>(124u + ((n + b) % 7u));
            }
            for (uint32_t k = 0; k < K; ++k) {
                brow[k] = si::f32_to_fp8_e4m3(next_f() * 4.0f);
            }
            check(si::dequantize_row(si::DType::MXFP8, brow, b_ref.data() + static_cast<std::size_t>(n) * K, K), "mxfp8 dequant");
        }
        std::vector<float> c_ref(M * N, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                c_ref[m * N + n] = ref_dot_f32(a_h.data() + m * K, b_ref.data() + n * K, K);
            }
        }
        auto ab = vk->allocate(a_h.size() * sizeof(float));
        auto bb = vk->allocate(b_mx8.size());
        auto cb = vk->allocate(M * N * sizeof(float));
        auto cb_ldc = vk->allocate(M * LDC * sizeof(float));
        auto ids_b = vk->allocate(2u * sizeof(int32_t));
        auto emb_b = vk->allocate(2u * K * sizeof(float));
        check(ab.is_ok() && bb.is_ok() && cb.is_ok() && cb_ldc.is_ok() && ids_b.is_ok() && emb_b.is_ok(), "vk mxfp8 alloc");
        if (ab && bb && cb && cb_ldc && ids_b && emb_b) {
            check(vk->copy_to_device(**ab, 0, a_h.data(), a_h.size() * sizeof(float)).is_ok(), "vk mxfp8 copy a");
            check(vk->copy_to_device(**bb, 0, b_mx8.data(), b_mx8.size()).is_ok(), "vk mxfp8 copy b");
            std::vector<float> zero_ldc(M * LDC, -99.0f);
            check(vk->copy_to_device(**cb_ldc, 0, zero_ldc.data(), zero_ldc.size() * sizeof(float)).is_ok(), "vk mxfp8 init ldc");
            check(vk->op_gemm(vk->default_stream(), **ab, **bb, **cb,
                              {.M = M, .N = N, .K = K, .trans_b = true, .alpha = 1.5f, .b_dtype = si::DType::MXFP8}).is_ok(),
                  "vk mxfp8 gemm");
            check(vk->op_gemm(vk->default_stream(), **ab, **bb, **cb_ldc,
                              {.M = M, .N = N, .K = K, .trans_b = true, .alpha = 1.0f, .b_dtype = si::DType::MXFP8, .ldc = LDC}).is_ok(),
                  "vk mxfp8 gemm ldc");
            const int32_t tids[2] = {3, 19};
            check(vk->copy_to_device(**ids_b, 0, tids, sizeof(tids)).is_ok(), "vk mxfp8 copy ids");
            check(vk->op_embedding(vk->default_stream(), **bb, **ids_b, **emb_b,
                                   {.tokens = 2u, .hidden_dim = K, .vocab_size = N, .weight_dtype = si::DType::MXFP8, .scale = 1.0f}).is_ok(),
                  "vk mxfp8 emb");
            check(vk->synchronize().is_ok(), "vk mxfp8 sync");

            std::vector<float> got_c(M * N), got_ldc(M * LDC), got_emb(2u * K);
            check(vk->copy_from_device(got_c.data(), **cb, 0, got_c.size() * sizeof(float)).is_ok(), "vk mxfp8 dl c");
            check(vk->copy_from_device(got_ldc.data(), **cb_ldc, 0, got_ldc.size() * sizeof(float)).is_ok(), "vk mxfp8 dl ldc");
            check(vk->copy_from_device(got_emb.data(), **emb_b, 0, got_emb.size() * sizeof(float)).is_ok(), "vk mxfp8 dl emb");
            double max_c_err = 0.0, max_ldc_err = 0.0, max_emb_err = 0.0;
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n = 0; n < N; ++n) {
                    max_c_err = std::max(max_c_err, std::abs(static_cast<double>(got_c[m * N + n]) - 1.5 * c_ref[m * N + n]));
                    max_ldc_err = std::max(max_ldc_err, std::abs(static_cast<double>(got_ldc[m * LDC + n]) - c_ref[m * N + n]));
                }
                for (uint32_t n = N; n < LDC; ++n) {
                    check(got_ldc[m * LDC + n] == -99.0f, "vk mxfp8 ldc padding untouched");
                }
            }
            for (uint32_t ti = 0; ti < 2u; ++ti) {
                for (uint32_t k = 0; k < K; ++k) {
                    max_emb_err = std::max(max_emb_err, std::abs(static_cast<double>(got_emb[ti * K + k]) - b_ref[tids[ti] * K + k]));
                }
            }
            std::printf("  [vk:0 MXFP8] gemm_err=%.6f ldc_err=%.6f emb_err=%.6f\n", max_c_err, max_ldc_err, max_emb_err);
            check(max_c_err < 1e-3 && max_ldc_err < 1e-3 && max_emb_err < 1e-5, "vk MXFP8 GEMM+ldc+emb parity");

            // Pass-3 Vulkan regression: strided ldc + c_col_offset for both MXFP8 and F32!
            const uint32_t COL_OFF = 12u, LDC2 = 64u;
            auto cb_off = vk->allocate(M * LDC2 * sizeof(float));
            auto bf32_b = vk->allocate(b_ref.size() * sizeof(float));
            check(cb_off.is_ok() && bf32_b.is_ok(), "vk strided c_col_offset alloc");
            if (cb_off && bf32_b) {
                check(vk->copy_to_device(**bf32_b, 0, b_ref.data(), b_ref.size() * sizeof(float)).is_ok(), "vk strided f32 copy");
                for (si::DType sdt : {si::DType::MXFP8, si::DType::F32}) {
                    std::vector<float> sentinel(M * LDC2, -77.0f);
                    check(vk->copy_to_device(**cb_off, 0, sentinel.data(), sentinel.size() * sizeof(float)).is_ok(), "vk strided init");
                    const si::Buffer& bw = (sdt == si::DType::MXFP8) ? **bb : **bf32_b;
                    check(vk->op_gemm(vk->default_stream(), **ab, bw, **cb_off,
                                      {.M = M, .N = N, .K = K, .trans_b = true, .alpha = 1.0f,
                                       .b_dtype = sdt, .ldc = LDC2, .c_col_offset = COL_OFF}).is_ok(),
                          "vk strided c_col_offset gemm");
                    check(vk->synchronize().is_ok(), "vk strided sync");
                    std::vector<float> got_off(M * LDC2);
                    check(vk->copy_from_device(got_off.data(), **cb_off, 0, got_off.size() * sizeof(float)).is_ok(), "vk strided dl");
                    double max_off_err = 0.0;
                    for (uint32_t m = 0; m < M; ++m) {
                        for (uint32_t c = 0; c < COL_OFF; ++c) {
                            check(got_off[m * LDC2 + c] == -77.0f, "vk c_col_offset prefix untouched");
                        }
                        for (uint32_t n = 0; n < N; ++n) {
                            max_off_err = std::max(max_off_err, std::abs(static_cast<double>(got_off[m * LDC2 + COL_OFF + n]) - c_ref[m * N + n]));
                        }
                        for (uint32_t c = COL_OFF + N; c < LDC2; ++c) {
                            check(got_off[m * LDC2 + c] == -77.0f, "vk c_col_offset suffix untouched");
                        }
                    }
                    check(max_off_err < 1e-3, "vk strided c_col_offset numerical parity");
                }
            }
        }
    }

    // Pass-2 CPU regression: split-row MXFP8 & NVFP4_SPLIT K-tiled prefill (M=8, K=1024 > 512)
    // and AVX-512 VNNI 4-row strided output (ldc=96, c_col_offset=16).
    if (si::Device* cpu = reg.find_device("cpu:0")) {
        uint32_t lcg = 0x55AA1234u;
        auto next_f = [&]() -> float {
            lcg = lcg * 1664525u + 1013904223u;
            return (static_cast<float>(lcg & 0xFFFFu) / 32768.0f) - 1.0f;
        };
        // 1) MXFP8 K=1024 (2 K-tiles of 512) prefill M=8
        {
            const uint32_t M = 8u, N = 32u, K = 1024u;
            std::vector<float> a_h(M * K);
            for (float& v : a_h) v = next_f();
            const std::size_t row_b = K + (K / 32u);
            std::vector<uint8_t> b_mx8(static_cast<std::size_t>(N) * row_b, 0u);
            std::vector<float> b_ref(static_cast<std::size_t>(N) * K, 0.0f);
            for (uint32_t n = 0; n < N; ++n) {
                uint8_t* brow = b_mx8.data() + static_cast<std::size_t>(n) * row_b;
                for (uint32_t b = 0; b < K / 32u; ++b) brow[K + b] = static_cast<uint8_t>(124u + ((n + b) % 7u));
                for (uint32_t k = 0; k < K; ++k) brow[k] = si::f32_to_fp8_e4m3(next_f() * 2.0f);
                check(si::dequantize_row(si::DType::MXFP8, brow, b_ref.data() + static_cast<std::size_t>(n) * K, K), "cpu mxfp8 k1024 deq");
            }
            std::vector<float> c_got(M * N, 0.0f);
            auto ab = cpu->allocate(a_h.size() * sizeof(float));
            auto bb = cpu->allocate(b_mx8.size());
            auto cb = cpu->allocate(c_got.size() * sizeof(float));
            check(ab.is_ok() && bb.is_ok() && cb.is_ok(), "cpu mxfp8 k1024 alloc");
            if (ab && bb && cb) {
                check(cpu->copy_to_device(**ab, 0, a_h.data(), a_h.size() * sizeof(float)).is_ok(), "cpu mxfp8 k1024 cp a");
                check(cpu->copy_to_device(**bb, 0, b_mx8.data(), b_mx8.size()).is_ok(), "cpu mxfp8 k1024 cp b");
                check(cpu->op_gemm(cpu->default_stream(), **ab, **bb, **cb,
                                   {.M = M, .N = N, .K = K, .trans_b = true, .alpha = 1.0f, .b_dtype = si::DType::MXFP8}).is_ok(),
                      "cpu mxfp8 k1024 gemm");
                check(cpu->synchronize().is_ok(), "cpu mxfp8 k1024 sync");
                check(cpu->copy_from_device(c_got.data(), **cb, 0, c_got.size() * sizeof(float)).is_ok(), "cpu mxfp8 k1024 dl");
                double d2 = 0.0, r2 = 0.0;
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t n = 0; n < N; ++n) {
                        const double ref = ref_dot_f32(a_h.data() + m * K, b_ref.data() + n * K, K);
                        const double diff = static_cast<double>(c_got[m * N + n]) - ref;
                        d2 += diff * diff; r2 += ref * ref;
                    }
                }
                const double rel_l2 = std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
                std::printf("  [cpu:0 MXFP8 K=1024 M=8] rel_l2=%.6f\n", rel_l2);
                check(rel_l2 < 5e-3, "cpu MXFP8 K=1024 tiled prefill parity");
            }
        }
        // 2) NVFP4_SPLIT K=1024 prefill M=8
        {
            const uint32_t M = 8u, N = 32u, K = 1024u;
            std::vector<float> a_h(M * K);
            for (float& v : a_h) v = next_f();
            const std::size_t row_b = (K / 2u) + (K / 16u);
            std::vector<uint8_t> b_nv(static_cast<std::size_t>(N) * row_b, 0u);
            std::vector<float> b_ref(static_cast<std::size_t>(N) * K, 0.0f);
            for (uint32_t n = 0; n < N; ++n) {
                uint8_t* brow = b_nv.data() + static_cast<std::size_t>(n) * row_b;
                for (uint32_t i = 0; i < K / 2u; ++i) {
                    const uint8_t lo = static_cast<uint8_t>((n + i) & 0x0Fu);
                    const uint8_t hi = static_cast<uint8_t>((n + i + 5u) & 0x0Fu);
                    brow[i] = static_cast<uint8_t>(lo | (hi << 4));
                }
                for (uint32_t b = 0; b < K / 16u; ++b) {
                    brow[(K / 2u) + b] = si::f32_to_fp8_e4m3(0.25f + 0.125f * static_cast<float>((n + b) % 6u));
                }
                check(si::dequantize_row(si::DType::NVFP4_SPLIT, brow, b_ref.data() + static_cast<std::size_t>(n) * K, K), "cpu nvfp4_split k1024 deq");
            }
            std::vector<float> c_got(M * N, 0.0f);
            auto ab = cpu->allocate(a_h.size() * sizeof(float));
            auto bb = cpu->allocate(b_nv.size());
            auto cb = cpu->allocate(c_got.size() * sizeof(float));
            check(ab.is_ok() && bb.is_ok() && cb.is_ok(), "cpu nvfp4_split k1024 alloc");
            if (ab && bb && cb) {
                check(cpu->copy_to_device(**ab, 0, a_h.data(), a_h.size() * sizeof(float)).is_ok(), "cpu nvfp4_split k1024 cp a");
                check(cpu->copy_to_device(**bb, 0, b_nv.data(), b_nv.size()).is_ok(), "cpu nvfp4_split k1024 cp b");
                check(cpu->op_gemm(cpu->default_stream(), **ab, **bb, **cb,
                                   {.M = M, .N = N, .K = K, .trans_b = true, .alpha = 1.0f, .b_dtype = si::DType::NVFP4_SPLIT}).is_ok(),
                      "cpu nvfp4_split k1024 gemm");
                check(cpu->synchronize().is_ok(), "cpu nvfp4_split k1024 sync");
                check(cpu->copy_from_device(c_got.data(), **cb, 0, c_got.size() * sizeof(float)).is_ok(), "cpu nvfp4_split k1024 dl");
                double d2 = 0.0, r2 = 0.0;
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t n = 0; n < N; ++n) {
                        const double ref = ref_dot_f32(a_h.data() + m * K, b_ref.data() + n * K, K);
                        const double diff = static_cast<double>(c_got[m * N + n]) - ref;
                        d2 += diff * diff; r2 += ref * ref;
                    }
                }
                const double rel_l2 = std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
                std::printf("  [cpu:0 NVFP4_SPLIT K=1024 M=8] rel_l2=%.6f\n", rel_l2);
                check(rel_l2 < 5e-3, "cpu NVFP4_SPLIT K=1024 tiled prefill parity");
            }
        }
        // 3) Q8_0 AVX-512 VNNI strided output (M=2, N=64, K=256, ldc=96, c_col_offset=16)
        {
            const uint32_t M = 2u, N = 64u, K = 256u, LDC = 96u, COL_OFF = 16u;
            std::vector<float> a_h(M * K);
            for (float& v : a_h) v = next_f();
            const std::size_t row_b = si::dtype_nbytes(si::DType::Q8_0, K);
            std::vector<uint8_t> b_q8(static_cast<std::size_t>(N) * row_b, 0u);
            std::vector<float> b_ref(static_cast<std::size_t>(N) * K, 0.0f);
            for (uint32_t n = 0; n < N; ++n) {
                std::vector<float> row_f(K);
                for (float& v : row_f) v = next_f();
                si::quantize_row_q8_0(row_f.data(), b_q8.data() + static_cast<std::size_t>(n) * row_b, K);
                check(si::dequantize_row(si::DType::Q8_0, b_q8.data() + static_cast<std::size_t>(n) * row_b,
                                         b_ref.data() + static_cast<std::size_t>(n) * K, K), "cpu q8 strided deq");
            }
            std::vector<float> c_init(M * LDC, -77.0f), c_got(M * LDC, 0.0f);
            auto ab = cpu->allocate(a_h.size() * sizeof(float));
            auto bb = cpu->allocate(b_q8.size());
            auto cb = cpu->allocate(c_init.size() * sizeof(float));
            check(ab.is_ok() && bb.is_ok() && cb.is_ok(), "cpu q8 strided alloc");
            if (ab && bb && cb) {
                check(cpu->copy_to_device(**ab, 0, a_h.data(), a_h.size() * sizeof(float)).is_ok(), "cpu q8 strided cp a");
                check(cpu->copy_to_device(**bb, 0, b_q8.data(), b_q8.size()).is_ok(), "cpu q8 strided cp b");
                check(cpu->copy_to_device(**cb, 0, c_init.data(), c_init.size() * sizeof(float)).is_ok(), "cpu q8 strided cp c");
                check(cpu->op_gemm(cpu->default_stream(), **ab, **bb, **cb,
                                   {.M = M, .N = N, .K = K, .trans_b = true, .alpha = 1.0f,
                                    .b_dtype = si::DType::Q8_0, .ldc = LDC, .c_col_offset = COL_OFF}).is_ok(),
                      "cpu q8 strided gemm");
                check(cpu->synchronize().is_ok(), "cpu q8 strided sync");
                check(cpu->copy_from_device(c_got.data(), **cb, 0, c_got.size() * sizeof(float)).is_ok(), "cpu q8 strided dl");
                double d2 = 0.0, r2 = 0.0;
                bool sentinels_ok = true;
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t col = 0; col < COL_OFF; ++col) if (c_got[m * LDC + col] != -77.0f) sentinels_ok = false;
                    for (uint32_t col = COL_OFF + N; col < LDC; ++col) if (c_got[m * LDC + col] != -77.0f) sentinels_ok = false;
                    for (uint32_t n = 0; n < N; ++n) {
                        const double ref = ref_dot_f32(a_h.data() + m * K, b_ref.data() + n * K, K);
                        const double diff = static_cast<double>(c_got[m * LDC + COL_OFF + n]) - ref;
                        d2 += diff * diff; r2 += ref * ref;
                    }
                }
                const double rel_l2 = std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
                std::printf("  [cpu:0 Q8_0 VNNI strided ldc=96 off=16] rel_l2=%.6f sentinels=%d\n", rel_l2, sentinels_ok ? 1 : 0);
                check(sentinels_ok && rel_l2 < 1e-2, "cpu Q8_0 VNNI strided ldc+c_col_offset parity");
            }
        }
    }

    // Regression test: HIP Q5_K M=1 2-row/warp (N=1025 odd tail + beta), Q8_1 auto-reuse across
    // op_rmsnorm -> op_gemm, copy_buffer invalidation, and HIP decode graph capture/replay invalidation.
    {
        si::DeviceRegistry reg;
        check(reg.discover().is_ok(), "q5k2r/preq discover");
        if (si::Device* hip = reg.find_device("hip:0"); hip != nullptr) {
            const uint32_t N = 1025u, K = 512u;
            const std::size_t rb_q5 = si::dtype_nbytes(si::DType::Q5_K, K);
            std::vector<float> hx1(K), hx2(K), hw_norm(K, 1.0f), hc_init(N);
            for (uint32_t k = 0; k < K; ++k) {
                hx1[k] = static_cast<float>(static_cast<int>((k * 17 + 5) % 23) - 11) * 0.12f;
                hx2[k] = static_cast<float>(static_cast<int>((k * 29 + 11) % 19) - 9) * 0.14f;
                hw_norm[k] = 0.75f + 0.01f * static_cast<float>(k % 17);
            }
            for (uint32_t n = 0; n < N; ++n) {
                hc_init[n] = static_cast<float>(static_cast<int>((n * 7 + 3) % 13) - 6) * 0.05f;
            }
            auto wb = make_valid_ggml_matrix(si::DType::Q5_K, N, K);

            auto dx = *hip->allocate(K * sizeof(float));
            auto dx_src = *hip->allocate(K * sizeof(float));
            auto dwn = *hip->allocate(K * sizeof(float));
            auto dy = *hip->allocate(K * sizeof(float));
            auto db = *hip->allocate(wb.size());
            auto dc = *hip->allocate(N * sizeof(float));
            check(hip->copy_to_device(*dx, 0, hx1.data(), K * sizeof(float)).is_ok(), "q5k2r h2d x1");
            check(hip->copy_to_device(*dx_src, 0, hx2.data(), K * sizeof(float)).is_ok(), "q5k2r h2d x2");
            check(hip->copy_to_device(*dwn, 0, hw_norm.data(), K * sizeof(float)).is_ok(), "q5k2r h2d wn");
            check(hip->copy_to_device(*db, 0, wb.data(), wb.size()).is_ok(), "q5k2r h2d b");
            check(hip->copy_to_device(*dc, 0, hc_init.data(), N * sizeof(float)).is_ok(), "q5k2r h2d c0");

            // 1) op_rmsnorm populates preq_ (kind=1 Q8_1); op_gemm (Q5_K, N=1025, beta=0.5) auto-reuses it!
            check(hip->op_rmsnorm(hip->default_stream(), *dx, *dwn, *dy,
                                  {.rows = 1u, .cols = K, .eps = 1e-6f}).is_ok(), "q5k2r rmsnorm");
            check(hip->op_gemm(hip->default_stream(), *dy, *db, *dc,
                               {.M = 1u, .N = N, .K = K, .trans_b = true, .alpha = 1.0f, .beta = 0.5f,
                                .b_dtype = si::DType::Q5_K}).is_ok(), "q5k2r gemm beta");
            check(hip->synchronize().is_ok(), "q5k2r sync1");

            std::vector<float> y1(K), got1(N);
            check(hip->copy_from_device(y1.data(), *dy, 0, K * sizeof(float)).is_ok(), "q5k2r d2h y1");
            check(hip->copy_from_device(got1.data(), *dc, 0, N * sizeof(float)).is_ok(), "q5k2r d2h c1");
            double d2 = 0.0, r2 = 0.0;
            for (uint32_t n = 0; n < N; ++n) {
                const float ref = si::vec_dot_quant_f32(si::DType::Q5_K, y1.data(),
                                                        wb.data() + static_cast<std::size_t>(n) * rb_q5, K) +
                                  0.5f * hc_init[n];
                const double diff = static_cast<double>(got1[n]) - static_cast<double>(ref);
                d2 += diff * diff;
                r2 += static_cast<double>(ref) * static_cast<double>(ref);
            }
            const double rel1 = std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
            std::printf("  [hip:0 Q5_K-2r N=%u + Q8_1 auto-reuse] rel_l2=%.6f\n", N, rel1);
            check(rel1 < 0.01, "hip Q5_K M=1 2r + Q8_1 auto-reuse parity");

            // 2) copy_buffer overwrites *dy -> must invalidate preq_ so next op_gemm reflects hx2!
            check(hip->copy_buffer(hip->default_stream(), *dx_src, 0, *dy, 0, K * sizeof(float)).is_ok(), "q5k2r copy_buf");
            check(hip->op_gemm(hip->default_stream(), *dy, *db, *dc,
                               {.M = 1u, .N = N, .K = K, .trans_b = true, .alpha = 1.0f, .beta = 0.0f,
                                .b_dtype = si::DType::Q5_K}).is_ok(), "q5k2r gemm post-copy");
            check(hip->synchronize().is_ok(), "q5k2r sync2");
            std::vector<float> got2(N);
            check(hip->copy_from_device(got2.data(), *dc, 0, N * sizeof(float)).is_ok(), "q5k2r d2h c2");
            d2 = 0.0; r2 = 0.0;
            for (uint32_t n = 0; n < N; ++n) {
                const float ref = si::vec_dot_quant_f32(si::DType::Q5_K, hx2.data(),
                                                        wb.data() + static_cast<std::size_t>(n) * rb_q5, K);
                const double diff = static_cast<double>(got2[n]) - static_cast<double>(ref);
                d2 += diff * diff;
                r2 += static_cast<double>(ref) * static_cast<double>(ref);
            }
            const double rel2 = std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
            std::printf("  [hip:0 copy_buffer preq invalidation] rel_l2=%.6f\n", rel2);
            check(rel2 < 0.01, "hip copy_buffer preq invalidation parity");

            // 3) HIP graph capture + launch with auto-reused Q8_1 inside graph + post-graph invalidation
            check(hip->copy_to_device(*dx, 0, hx1.data(), K * sizeof(float)).is_ok(), "q5k2r h2d g1");
            check(hip->begin_decode_graph_capture(0u, 0u).is_ok(), "q5k2r graph begin");
            check(hip->op_rmsnorm(hip->default_stream(), *dx, *dwn, *dy,
                                  {.rows = 1u, .cols = K, .eps = 1e-6f}).is_ok(), "q5k2r graph rmsnorm");
            check(hip->op_gemm(hip->default_stream(), *dy, *db, *dc,
                               {.M = 1u, .N = N, .K = K, .trans_b = true, .alpha = 1.0f, .beta = 0.0f,
                                .b_dtype = si::DType::Q5_K}).is_ok(), "q5k2r graph gemm");
            check(hip->end_decode_graph_capture(0u).is_ok(), "q5k2r graph end");
            check(hip->launch_decode_graph(0u, 0u).is_ok(), "q5k2r graph launch");
            check(hip->synchronize().is_ok(), "q5k2r graph sync");
            std::vector<float> got_g(N);
            check(hip->copy_from_device(got_g.data(), *dc, 0, N * sizeof(float)).is_ok(), "q5k2r d2h cg");
            d2 = 0.0; r2 = 0.0;
            for (uint32_t n = 0; n < N; ++n) {
                const float ref = si::vec_dot_quant_f32(si::DType::Q5_K, y1.data(),
                                                        wb.data() + static_cast<std::size_t>(n) * rb_q5, K);
                const double diff = static_cast<double>(got_g[n]) - static_cast<double>(ref);
                d2 += diff * diff;
                r2 += static_cast<double>(ref) * static_cast<double>(ref);
            }
            const double rel_g = std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
            // Post-graph eager op_gemm on overwritten *dy must NOT read stale graph preq_ slot!
            check(hip->copy_to_device(*dy, 0, hx2.data(), K * sizeof(float)).is_ok(), "q5k2r h2d post-g");
            check(hip->op_gemm(hip->default_stream(), *dy, *db, *dc,
                               {.M = 1u, .N = N, .K = K, .trans_b = true, .alpha = 1.0f, .beta = 0.0f,
                                .b_dtype = si::DType::Q5_K}).is_ok(), "q5k2r post-graph gemm");
            check(hip->synchronize().is_ok(), "q5k2r post-graph sync");
            std::vector<float> got_pg(N);
            check(hip->copy_from_device(got_pg.data(), *dc, 0, N * sizeof(float)).is_ok(), "q5k2r d2h cpg");
            double d2p = 0.0, r2p = 0.0;
            for (uint32_t n = 0; n < N; ++n) {
                const double diff = static_cast<double>(got_pg[n]) - static_cast<double>(got2[n]);
                d2p += diff * diff;
                r2p += static_cast<double>(got2[n]) * static_cast<double>(got2[n]);
            }
            const double rel_pg = std::sqrt(d2p) / std::max(1e-6, std::sqrt(r2p));
            std::printf("  [hip:0 graph Q8_1 reuse + post-graph inv] graph_rel=%.6f post_rel=%.6f\n", rel_g, rel_pg);
            check(rel_g < 0.01 && rel_pg < 1e-5, "hip graph Q8_1 auto-reuse + post-graph invalidation parity");
            hip->invalidate_decode_graph();

            // 4) HIP Q6_K M=1 2-row/warp (N=1025 odd tail + beta=0.5) parity
            {
                const std::size_t rb_q6 = si::dtype_nbytes(si::DType::Q6_K, K);
                auto wb6 = make_valid_ggml_matrix(si::DType::Q6_K, N, K);
                auto db6 = *hip->allocate(wb6.size());
                check(hip->copy_to_device(*db6, 0, wb6.data(), wb6.size()).is_ok(), "q6k2r h2d b");
                check(hip->copy_to_device(*dc, 0, hc_init.data(), N * sizeof(float)).is_ok(), "q6k2r h2d c0");
                check(hip->op_gemm(hip->default_stream(), *dy, *db6, *dc,
                                   {.M = 1u, .N = N, .K = K, .trans_b = true, .alpha = 1.0f, .beta = 0.5f,
                                    .b_dtype = si::DType::Q6_K}).is_ok(), "q6k2r gemm beta");
                check(hip->synchronize().is_ok(), "q6k2r sync");
                std::vector<float> got6(N);
                check(hip->copy_from_device(got6.data(), *dc, 0, N * sizeof(float)).is_ok(), "q6k2r d2h c");
                double d2_6 = 0.0, r2_6 = 0.0;
                for (uint32_t n = 0; n < N; ++n) {
                    const float ref = si::vec_dot_quant_f32(si::DType::Q6_K, hx2.data(),
                                                            wb6.data() + static_cast<std::size_t>(n) * rb_q6, K) +
                                      0.5f * hc_init[n];
                    const double diff = static_cast<double>(got6[n]) - static_cast<double>(ref);
                    d2_6 += diff * diff;
                    r2_6 += static_cast<double>(ref) * static_cast<double>(ref);
                }
                const double rel6 = std::sqrt(d2_6) / std::max(1e-6, std::sqrt(r2_6));
                std::printf("  [hip:0 Q6_K-2r N=%u beta=0.5] rel_l2=%.6f\n", N, rel6);
                check(rel6 < 0.01, "hip Q6_K M=1 2r parity");
            }
        }
    }

    // Direct 4x4 Q8_0 & Q4_K VNNI/AVX-VNNI/AVX2 micro-kernel parity (m_cnt=1..4) + op_gemm M=3,6,13
    {
        constexpr uint32_t K = 512u;
        constexpr uint32_t N = 37u; // non-multiple of 4 to test tail rows
        std::mt19937 rng4(202607);
        std::uniform_real_distribution<float> dist4(-0.6f, 0.6f);
        for (si::DType dt : {si::DType::Q8_0, si::DType::Q4_K, si::DType::Q5_K, si::DType::Q6_K}) {
            const std::size_t rb = si::dtype_nbytes(dt, K);
            auto wb = make_valid_ggml_matrix(dt, N, K);
            std::vector<float> a_f32(4u * K);
            for (auto& v : a_f32) v = dist4(rng4);
            std::vector<si::BlockQ8_1> a_q8(4u * (K >> 5));
            for (uint32_t m = 0; m < 4u; ++m) {
                si::quantize_row_q8_1(a_f32.data() + m * K, a_q8.data() + m * (K >> 5), K);
            }
            const si::BlockQ8_1* ptrs[4] = {
                a_q8.data() + 0u * (K >> 5), a_q8.data() + 1u * (K >> 5),
                a_q8.data() + 2u * (K >> 5), a_q8.data() + 3u * (K >> 5),
            };
            for (uint32_t mc = 1u; mc <= 4u; ++mc) {
                float out4[4][4]{};
                if (dt == si::DType::Q8_0) {
                    si::vec_dot_q8_0_q8_1_4x4(ptrs, mc, wb.data() + 0 * rb, wb.data() + 1 * rb,
                                              wb.data() + 2 * rb, wb.data() + 3 * rb, K, out4);
                } else if (dt == si::DType::Q4_K) {
                    si::vec_dot_q4_k_q8_1_4x4(ptrs, mc, wb.data() + 0 * rb, wb.data() + 1 * rb,
                                              wb.data() + 2 * rb, wb.data() + 3 * rb, K, out4);
                } else if (dt == si::DType::Q5_K) {
                    si::vec_dot_q5_k_q8_1_4x4(ptrs, mc, wb.data() + 0 * rb, wb.data() + 1 * rb,
                                              wb.data() + 2 * rb, wb.data() + 3 * rb, K, out4);
                } else {
                    si::vec_dot_q6_k_q8_1_4x4(ptrs, mc, wb.data() + 0 * rb, wb.data() + 1 * rb,
                                              wb.data() + 2 * rb, wb.data() + 3 * rb, K, out4);
                }
                double d2 = 0.0, r2 = 0.0;
                for (uint32_t m = 0; m < mc; ++m) {
                    for (uint32_t r = 0; r < 4u; ++r) {
                        const float ref = si::vec_dot_quant_f32(dt, a_f32.data() + m * K, wb.data() + r * rb, K);
                        const double diff = static_cast<double>(out4[m][r]) - static_cast<double>(ref);
                        d2 += diff * diff;
                        r2 += static_cast<double>(ref) * static_cast<double>(ref);
                    }
                }
                const double rel = std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
                check(rel < 0.015, "4x4 quant kernel parity");
            }
            // Also exercise CPU op_gemm at M=3, 6, 13 (covers 4x4 + tail rows + multi-batch)
            auto db = *cpu->allocate(wb.size());
            check(cpu->copy_to_device(*db, 0, wb.data(), wb.size()).is_ok(), "4x4 gemm b");
            for (uint32_t M : {3u, 6u, 13u}) {
                std::vector<float> ha(M * K);
                for (auto& v : ha) v = dist4(rng4);
                auto da = *cpu->allocate(ha.size() * sizeof(float));
                auto dc = *cpu->allocate(static_cast<std::size_t>(M) * N * sizeof(float));
                check(cpu->copy_to_device(*da, 0, ha.data(), ha.size() * sizeof(float)).is_ok(), "4x4 gemm a");
                check(cpu->op_gemm(cpu->default_stream(), *da, *db, *dc,
                                   {.M = M, .N = N, .K = K, .trans_b = true, .alpha = 1.0f, .beta = 0.0f,
                                    .b_dtype = dt}).is_ok(), "4x4 cpu op_gemm");
                std::vector<float> got(static_cast<std::size_t>(M) * N);
                check(cpu->copy_from_device(got.data(), *dc, 0, got.size() * sizeof(float)).is_ok(), "4x4 gemm c");
                double d2 = 0.0, r2 = 0.0;
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t n = 0; n < N; ++n) {
                        const float ref = si::vec_dot_quant_f32(dt, ha.data() + m * K, wb.data() + n * rb, K);
                        const double diff = static_cast<double>(got[m * N + n]) - static_cast<double>(ref);
                        d2 += diff * diff;
                        r2 += static_cast<double>(ref) * static_cast<double>(ref);
                    }
                }
                const double rel = std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
                std::printf("  [cpu:0 4x4 %s M=%u N=%u] rel_l2=%.6f\n", si::dtype_name(dt), M, N, rel);
                check(rel < 0.015, "cpu 4x4 op_gemm parity");
            }
        }
    }

    // Verify CPU fused Gate+Up+SiLU/GeGLU and fused QKV at M=1, 3, 5 across Q8_0 / Q4_K / Q6_K / MXFP4 / NVFP4
    if (cpu) {
        std::mt19937 rngf(98765);
        std::uniform_real_distribution<float> distf(-1.0f, 1.0f);
        constexpr uint32_t H = 256u, FF = 41u, Q_dim = 40u, KV_dim = 24u;
        const si::DType f_dts[] = {
            si::DType::Q8_0, si::DType::Q4_K, si::DType::Q5_K, si::DType::Q6_K, si::DType::MXFP4, si::DType::NVFP4
        };
        auto quant_mat = [&](si::DType dt, uint32_t rows, uint32_t cols) {
            if (dt == si::DType::Q5_K) return make_valid_ggml_matrix(si::DType::Q5_K, rows, cols);
            const std::size_t rb = si::dtype_nbytes(dt, cols);
            std::vector<uint8_t> out(rows * rb);
            std::vector<float> row(cols);
            for (uint32_t r = 0; r < rows; ++r) {
                for (auto& v : row) v = distf(rngf);
                if (dt == si::DType::Q8_0)       si::quantize_row_q8_0(row.data(), out.data() + r * rb, cols);
                else if (dt == si::DType::Q4_K)  si::quantize_row_q4_k(row.data(), out.data() + r * rb, cols);
                else if (dt == si::DType::Q6_K)  si::quantize_row_q6_k(row.data(), out.data() + r * rb, cols);
                else if (dt == si::DType::MXFP4) si::quantize_row_mxfp4(row.data(), out.data() + r * rb, cols);
                else                             si::quantize_row_nvfp4(row.data(), out.data() + r * rb, cols);
            }
            return out;
        };
        for (si::DType dt : f_dts) {
            const std::size_t rb = si::dtype_nbytes(dt, H);
            auto wg = quant_mat(dt, FF, H), wu = quant_mat(dt, FF, H);
            auto wq = quant_mat(dt, Q_dim, H), wk = quant_mat(dt, KV_dim, H), wv = quant_mat(dt, KV_dim, H);
            auto dbg = *cpu->allocate(wg.size()), dbu = *cpu->allocate(wu.size());
            auto dbq = *cpu->allocate(wq.size()), dbk = *cpu->allocate(wk.size()), dbv = *cpu->allocate(wv.size());
            check(cpu->copy_to_device(*dbg, 0, wg.data(), wg.size()).is_ok(), "fused wg");
            check(cpu->copy_to_device(*dbu, 0, wu.data(), wu.size()).is_ok(), "fused wu");
            check(cpu->copy_to_device(*dbq, 0, wq.data(), wq.size()).is_ok(), "fused wq");
            check(cpu->copy_to_device(*dbk, 0, wk.data(), wk.size()).is_ok(), "fused wk");
            check(cpu->copy_to_device(*dbv, 0, wv.data(), wv.size()).is_ok(), "fused wv");
            for (uint32_t M : {1u, 3u, 5u}) {
                std::vector<float> hx(M * H);
                for (auto& v : hx) v = distf(rngf);
                auto dx = *cpu->allocate(hx.size() * sizeof(float));
                check(cpu->copy_to_device(*dx, 0, hx.data(), hx.size() * sizeof(float)).is_ok(), "fused x");
                auto dact = *cpu->allocate(static_cast<std::size_t>(M) * FF * sizeof(float));
                for (bool gelu : {false, true}) {
                    si::Status st = cpu->op_fused_gate_up_silu(cpu->default_stream(), *dx, *dbg, *dbu, *dact,
                                                               M, FF, H, dt, dt, gelu);
                    if (st.is_ok()) {
                        std::vector<float> got(M * FF);
                        check(cpu->copy_from_device(got.data(), *dact, 0, got.size() * sizeof(float)).is_ok(), "fused act");
                        double d2 = 0.0, r2 = 0.0;
                        for (uint32_t m = 0; m < M; ++m) {
                            for (uint32_t n = 0; n < FF; ++n) {
                                const float g = si::vec_dot_quant_f32(dt, hx.data() + m * H, wg.data() + n * rb, H);
                                const float u = si::vec_dot_quant_f32(dt, hx.data() + m * H, wu.data() + n * rb, H);
                                const float a = gelu
                                    ? (0.5f * g * (1.0f + std::tanh(0.7978845608028654f * (g + 0.044715f * g * g * g))))
                                    : (g / (1.0f + std::exp(-g)));
                                const float ref = a * u;
                                const double diff = static_cast<double>(got[m * FF + n]) - static_cast<double>(ref);
                                d2 += diff * diff;
                                r2 += static_cast<double>(ref) * static_cast<double>(ref);
                            }
                        }
                        const double rel = std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
                        check(rel < 0.02, "cpu fused gate+up+act parity");
                    }
                }
                auto dq = *cpu->allocate(static_cast<std::size_t>(M) * Q_dim * sizeof(float));
                auto dk = *cpu->allocate(static_cast<std::size_t>(M) * KV_dim * sizeof(float));
                auto dv = *cpu->allocate(static_cast<std::size_t>(M) * KV_dim * sizeof(float));
                si::Status st_qkv = cpu->op_fused_qkv(cpu->default_stream(), *dx, *dbq, *dbk, *dbv,
                                                      *dq, *dk, *dv, M, Q_dim, KV_dim, H, dt, dt, dt);
                if (st_qkv.is_ok()) {
                    std::vector<float> gq(M * Q_dim), gk(M * KV_dim), gv(M * KV_dim);
                    check(cpu->copy_from_device(gq.data(), *dq, 0, gq.size() * sizeof(float)).is_ok(), "fused q");
                    check(cpu->copy_from_device(gk.data(), *dk, 0, gk.size() * sizeof(float)).is_ok(), "fused k");
                    check(cpu->copy_from_device(gv.data(), *dv, 0, gv.size() * sizeof(float)).is_ok(), "fused v");
                    auto check_mat = [&](const std::vector<float>& got, const std::vector<uint8_t>& w, uint32_t N) {
                        double d2 = 0.0, r2 = 0.0;
                        for (uint32_t m = 0; m < M; ++m) {
                            for (uint32_t n = 0; n < N; ++n) {
                                const float ref = si::vec_dot_quant_f32(dt, hx.data() + m * H, w.data() + n * rb, H);
                                const double diff = static_cast<double>(got[m * N + n]) - static_cast<double>(ref);
                                d2 += diff * diff;
                                r2 += static_cast<double>(ref) * static_cast<double>(ref);
                            }
                        }
                        const double rel = std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
                        check(rel < 0.015, "cpu fused qkv parity");
                    };
                    check_mat(gq, wq, Q_dim);
                    check_mat(gk, wk, KV_dim);
                    check_mat(gv, wv, KV_dim);
                }
            }
        }
    }

    // Verify vectorized AVX2/AVX-512 op_silu_mul (SiLU & GeGLU) and op_softmax over wide range [-30, +30]
    if (cpu) {
        constexpr uint32_t N_ACT = 1031u;
        std::vector<float> g(N_ACT), u(N_ACT), y(N_ACT);
        for (uint32_t i = 0; i < N_ACT; ++i) {
            g[i] = -30.0f + 60.0f * (static_cast<float>(i) / static_cast<float>(N_ACT - 1u));
            u[i] = std::cos(static_cast<float>(i) * 0.19f);
        }
        auto dg = *cpu->allocate(N_ACT * sizeof(float));
        auto du = *cpu->allocate(N_ACT * sizeof(float));
        auto dy = *cpu->allocate(N_ACT * sizeof(float));
        check(cpu->copy_to_device(*dg, 0, g.data(), N_ACT * sizeof(float)).is_ok(), "act g");
        check(cpu->copy_to_device(*du, 0, u.data(), N_ACT * sizeof(float)).is_ok(), "act u");
        for (bool gelu : {false, true}) {
            check(cpu->op_silu_mul(cpu->default_stream(), *dg, *du, *dy, {.count = N_ACT, .gelu = gelu}).is_ok(), "op_silu_mul");
            check(cpu->copy_from_device(y.data(), *dy, 0, N_ACT * sizeof(float)).is_ok(), "act y");
            float max_err = 0.0f;
            for (uint32_t i = 0; i < N_ACT; ++i) {
                const float gv = g[i];
                const float ref = (gelu
                    ? (0.5f * gv * (1.0f + std::tanh(0.7978845608028654f * (gv + 0.044715f * gv * gv * gv))))
                    : (gv / (1.0f + std::exp(-gv)))) * u[i];
                max_err = std::max(max_err, std::fabs(y[i] - ref));
            }
            check(max_err < 1e-5f, gelu ? "vectorized GeGLU parity" : "vectorized SiLU parity");
        }
        check(cpu->op_softmax(cpu->default_stream(), *dg, *dy, {.rows = 1u, .cols = N_ACT}).is_ok(), "op_softmax");
        check(cpu->copy_from_device(y.data(), *dy, 0, N_ACT * sizeof(float)).is_ok(), "sm y");
        float mx = *std::max_element(g.begin(), g.end()), sum = 0.0f;
        for (float v : g) sum += std::exp(v - mx);
        float sm_err = 0.0f;
        for (uint32_t i = 0; i < N_ACT; ++i) sm_err = std::max(sm_err, std::fabs(y[i] - std::exp(g[i] - mx) / sum));
        check(sm_err < 1e-6f, "vectorized softmax parity");
    }

    // Verify CUDA vectorized uint4 FP8_E4M3 GEMV (1row/1w/2r/msmall + M=32 cuBLAS FP16 dequant)
    // and unified q8_preq_ norm-fusion, cache-hit, buffer-overwrite invalidation, and CUDA Graph capture.
    if (cuda) {
        constexpr uint32_t K_FP8 = 512u;
        const std::pair<uint32_t, uint32_t> fp8_shapes[] = {
            {1u, 256u}, {1u, 1536u}, {1u, 2048u}, {5u, 256u}, {5u, 1536u}, {32u, 256u}
        };
        for (const auto& [M, N] : fp8_shapes) {
            std::vector<float> h_a(static_cast<std::size_t>(M) * K_FP8);
            std::vector<uint8_t> h_b(static_cast<std::size_t>(N) * K_FP8);
            std::vector<float> h_c_init(static_cast<std::size_t>(M) * N);
            for (std::size_t i = 0; i < h_a.size(); ++i) h_a[i] = 0.05f * std::sin(static_cast<float>(i) * 0.13f + 0.3f);
            for (std::size_t i = 0; i < h_b.size(); ++i) {
                uint8_t code = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
                if ((code & 0x7Fu) == 0x7Fu) code = 0x7Eu; // all 254 finite E4M3FN values (+0/-0/subnormals/normals)
                h_b[i] = code;
            }
            for (std::size_t i = 0; i < h_c_init.size(); ++i) h_c_init[i] = 0.1f * std::cos(static_cast<float>(i) * 0.17f);
            const float alpha = 0.75f, beta = 0.25f;

            std::vector<float> ref(static_cast<std::size_t>(M) * N, 0.0f);
            std::vector<float> brow(K_FP8);
            for (uint32_t n = 0; n < N; ++n) {
                si::dequantize_row(si::DType::FP8_E4M3, h_b.data() + static_cast<std::size_t>(n) * K_FP8, brow.data(), K_FP8);
                for (uint32_t m = 0; m < M; ++m) {
                    double acc = 0.0;
                    const float* ar = h_a.data() + static_cast<std::size_t>(m) * K_FP8;
                    for (uint32_t k = 0; k < K_FP8; ++k) acc += static_cast<double>(ar[k]) * static_cast<double>(brow[k]);
                    ref[static_cast<std::size_t>(m) * N + n] = alpha * static_cast<float>(acc) + beta * h_c_init[static_cast<std::size_t>(m) * N + n];
                }
            }
            auto da = *cuda->allocate(h_a.size() * sizeof(float));
            auto db = *cuda->allocate(h_b.size());
            auto dc = *cuda->allocate(h_c_init.size() * sizeof(float));
            check(cuda->copy_to_device(*da, 0, h_a.data(), h_a.size() * sizeof(float)).is_ok(), "fp8 da");
            check(cuda->copy_to_device(*db, 0, h_b.data(), h_b.size()).is_ok(), "fp8 db");
            check(cuda->copy_to_device(*dc, 0, h_c_init.data(), h_c_init.size() * sizeof(float)).is_ok(), "fp8 dc");
            check(cuda->op_gemm(cuda->default_stream(), *da, *db, *dc,
                                {.M = M, .N = N, .K = K_FP8, .trans_b = true, .alpha = alpha, .beta = beta,
                                 .b_dtype = si::DType::FP8_E4M3}).is_ok(), "cuda fp8 gemm");
            std::vector<float> got(ref.size());
            check(cuda->copy_from_device(got.data(), *dc, 0, got.size() * sizeof(float)).is_ok(), "fp8 out");
            double d2 = 0.0, r2 = 0.0;
            for (std::size_t i = 0; i < ref.size(); ++i) {
                const double e = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
                d2 += e * e;
                r2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
            }
            const double rel = std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
            std::printf("  [cuda:0 FP8_E4M3 M=%u N=%u K=%u] rel=%.6f\n", M, N, K_FP8, rel);
            check(rel < (M >= 32u ? 2e-3 : 5e-5), "cuda vectorized FP8_E4M3 GEMV/cuBLAS parity");
        }

        // Unified q8_preq_ norm-fusion, cache reuse, overwrite invalidation, and CUDA Graph capture test
        {
            constexpr uint32_t H = 512u, FF = 1536u, N_OUT = 256u;
            std::vector<float> h_x(H), h_b_res(H), h_w1(H), h_w2(H), h_x2(H);
            for (uint32_t i = 0; i < H; ++i) {
                h_x[i]     = 0.4f * std::sin(static_cast<float>(i) * 0.11f + 0.2f);
                h_b_res[i] = 0.2f * std::cos(static_cast<float>(i) * 0.07f);
                h_w1[i]    = 0.8f + 0.1f * std::sin(static_cast<float>(i) * 0.05f);
                h_w2[i]    = 0.9f + 0.1f * std::cos(static_cast<float>(i) * 0.09f);
                h_x2[i]    = -0.5f * std::cos(static_cast<float>(i) * 0.17f - 0.4f);
            }
            auto q_g  = make_valid_ggml_matrix(si::DType::Q8_0, FF, H);
            auto q_u  = make_valid_ggml_matrix(si::DType::Q8_0, FF, H);
            auto q_dn = make_valid_ggml_matrix(si::DType::Q8_0, H, FF);
            auto q_o  = make_valid_ggml_matrix(si::DType::Q8_0, N_OUT, H);

            auto dx = *cuda->allocate(H * sizeof(float));
            auto db = *cuda->allocate(H * sizeof(float));
            auto dw1 = *cuda->allocate(H * sizeof(float));
            auto dw2 = *cuda->allocate(H * sizeof(float));
            auto dh = *cuda->allocate(H * sizeof(float));
            auto dy = *cuda->allocate(H * sizeof(float));
            auto dact = *cuda->allocate(FF * sizeof(float));
            auto ddn = *cuda->allocate(H * sizeof(float));
            auto dout = *cuda->allocate(N_OUT * sizeof(float));
            auto dwg = *cuda->allocate(q_g.size());
            auto dwu = *cuda->allocate(q_u.size());
            auto dwd = *cuda->allocate(q_dn.size());
            auto dwo = *cuda->allocate(q_o.size());
            check(cuda->copy_to_device(*dx, 0, h_x.data(), H * sizeof(float)).is_ok(), "preq dx");
            check(cuda->copy_to_device(*db, 0, h_b_res.data(), H * sizeof(float)).is_ok(), "preq db");
            check(cuda->copy_to_device(*dw1, 0, h_w1.data(), H * sizeof(float)).is_ok(), "preq dw1");
            check(cuda->copy_to_device(*dw2, 0, h_w2.data(), H * sizeof(float)).is_ok(), "preq dw2");
            check(cuda->copy_to_device(*dwg, 0, q_g.data(), q_g.size()).is_ok(), "preq dwg");
            check(cuda->copy_to_device(*dwu, 0, q_u.data(), q_u.size()).is_ok(), "preq dwu");
            check(cuda->copy_to_device(*dwd, 0, q_dn.data(), q_dn.size()).is_ok(), "preq dwd");
            check(cuda->copy_to_device(*dwo, 0, q_o.data(), q_o.size()).is_ok(), "preq dwo");

            auto& cs = cuda->default_stream();
            // 1) op_postnorm_add_rmsnorm -> op_fused_gate_up_silu (hit_x + double-buffer out_q8) -> op_gemm (hit_act)
            check(cuda->op_postnorm_add_rmsnorm(cs, *dx, *db, *dw1, *dw2, *dh, *dy, 1u, H, 1e-5f, false, 1e-5f, false).is_ok(), "preq postnorm");
            check(cuda->op_fused_gate_up_silu(cs, *dy, *dwg, *dwu, *dact, 1u, FF, H, si::DType::Q8_0, si::DType::Q8_0, false).is_ok(), "preq fgu");
            check(cuda->op_gemm(cs, *dact, *dwd, *ddn, {.M = 1u, .N = H, .K = FF, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok(), "preq down");
            std::vector<float> got_eager(H);
            check(cuda->copy_from_device(got_eager.data(), *ddn, 0, H * sizeof(float)).is_ok(), "preq eager read");

            // Compare against CPU reference for the exact same chain!
            std::vector<float> y_host(H), act_host(FF), ref_dn(H);
            check(cuda->copy_from_device(y_host.data(), *dy, 0, H * sizeof(float)).is_ok(), "preq y_host");
            check(cuda->copy_from_device(act_host.data(), *dact, 0, FF * sizeof(float)).is_ok(), "preq act_host");
            std::vector<float> deq_row(FF);
            double d2 = 0.0, r2 = 0.0;
            for (uint32_t r = 0; r < H; ++r) {
                si::dequantize_row(si::DType::Q8_0, q_dn.data() + static_cast<std::size_t>(r) * si::dtype_nbytes(si::DType::Q8_0, FF), deq_row.data(), FF);
                double acc = 0.0;
                for (uint32_t k = 0; k < FF; ++k) acc += static_cast<double>(act_host[k]) * static_cast<double>(deq_row[k]);
                const double e = static_cast<double>(got_eager[r]) - acc;
                d2 += e * e;
                r2 += acc * acc;
            }
            const double preq_rel = std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
            // Also verify fused q8_preq_ matches fresh k_quantize_q8_1 on the exact same inputs to < 1e-4!
            check(cuda->copy_to_device(*dy, 0, y_host.data(), H * sizeof(float)).is_ok(), "preq fresh dy");
            check(cuda->op_fused_gate_up_silu(cs, *dy, *dwg, *dwu, *dact, 1u, FF, H, si::DType::Q8_0, si::DType::Q8_0, false).is_ok(), "preq fresh fgu");
            check(cuda->copy_to_device(*dact, 0, act_host.data(), FF * sizeof(float)).is_ok(), "preq fresh dact");
            check(cuda->op_gemm(cs, *dact, *dwd, *ddn, {.M = 1u, .N = H, .K = FF, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok(), "preq fresh down");
            std::vector<float> got_fresh(H);
            check(cuda->copy_from_device(got_fresh.data(), *ddn, 0, H * sizeof(float)).is_ok(), "preq fresh read");
            double fd2 = 0.0, fr2 = 0.0;
            for (uint32_t i = 0; i < H; ++i) {
                const double e = static_cast<double>(got_eager[i]) - static_cast<double>(got_fresh[i]);
                fd2 += e * e;
                fr2 += static_cast<double>(got_fresh[i]) * static_cast<double>(got_fresh[i]);
            }
            const double fresh_rel = std::sqrt(fd2) / std::max(1e-6, std::sqrt(fr2));
            std::printf("  [cuda:0 q8_preq postnorm->fgu->down] fp32_rel=%.6f fused_vs_fresh_rel=%.6f\n", preq_rel, fresh_rel);
            check(preq_rel < 1e-2 && fresh_rel < 1e-4, "cuda q8_preq postnorm->fgu->down parity");

            // 2) Buffer overwrite invalidation check: rmsnorm populates cache for dy, then copy_to_device overwrites dy -> op_gemm MUST reflect h_x2!
            check(cuda->op_rmsnorm(cs, *dx, *dw1, *dy, {.rows = 1u, .cols = H, .eps = 1e-5f}).is_ok(), "preq rmsnorm");
            check(cuda->copy_to_device(*dy, 0, h_x2.data(), H * sizeof(float)).is_ok(), "preq overwrite dy");
            check(cuda->op_gemm(cs, *dy, *dwo, *dout, {.M = 1u, .N = N_OUT, .K = H, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok(), "preq after overwrite");
            std::vector<float> got_inv(N_OUT);
            check(cuda->copy_from_device(got_inv.data(), *dout, 0, N_OUT * sizeof(float)).is_ok(), "preq inv read");
            std::vector<float> deq_o(H);
            d2 = 0.0; r2 = 0.0;
            for (uint32_t r = 0; r < N_OUT; ++r) {
                si::dequantize_row(si::DType::Q8_0, q_o.data() + static_cast<std::size_t>(r) * si::dtype_nbytes(si::DType::Q8_0, H), deq_o.data(), H);
                double acc = 0.0;
                for (uint32_t k = 0; k < H; ++k) acc += static_cast<double>(h_x2[k]) * static_cast<double>(deq_o[k]);
                const double e = static_cast<double>(got_inv[r]) - acc;
                d2 += e * e;
                r2 += acc * acc;
            }
            check(std::sqrt(d2) / std::max(1e-6, std::sqrt(r2)) < 5e-3, "cuda q8_preq overwrite invalidation parity");

            // 3) CUDA Graph capture + replay with fused norm + double-buffered FGU + down GEMM
            if (cuda->supports_decode_graph()) {
                check(cuda->begin_decode_graph_capture(0u, 0u).is_ok(), "preq graph begin");
                check(cuda->op_postnorm_add_rmsnorm(cs, *dx, *db, *dw1, *dw2, *dh, *dy, 1u, H, 1e-5f, false, 1e-5f, false).is_ok(), "preq graph postnorm");
                check(cuda->op_fused_gate_up_silu(cs, *dy, *dwg, *dwu, *dact, 1u, FF, H, si::DType::Q8_0, si::DType::Q8_0, false).is_ok(), "preq graph fgu");
                check(cuda->op_gemm(cs, *dact, *dwd, *ddn, {.M = 1u, .N = H, .K = FF, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok(), "preq graph down");
                check(cuda->end_decode_graph_capture(0u).is_ok(), "preq graph end");
                check(cuda->fill_zero(cs, *ddn, 0, H * sizeof(float)).is_ok(), "preq graph zero");
                check(cuda->launch_decode_graph(0u, 0u).is_ok(), "preq graph replay");
                std::vector<float> got_graph(H);
                check(cuda->copy_from_device(got_graph.data(), *ddn, 0, H * sizeof(float)).is_ok(), "preq graph read");
                float max_gd = 0.0f;
                for (uint32_t i = 0; i < H; ++i) max_gd = std::max(max_gd, std::fabs(got_graph[i] - got_eager[i]));
                std::printf("  [cuda:0 q8_preq Graph] eager_vs_graph_max_diff=%.6f\n", max_gd);
                check(max_gd < 1e-5f, "cuda q8_preq CUDA Graph capture+replay parity");
            }
        }

        // 4) High-occupancy 1-row/warp M==1 fused MoE (IQ3_XXS gate + IQ4_XS up/down, w/ & w/o Q8_0 shared expert, SiLU/GeLU, acc)
        {
            const uint32_t H = 512u, FF = 256u, E = 16u, TK = 4u;
            std::vector<float> h_x(H), h_rlogits(E), h_sh_ginp(H), h_init_out(H);
            for (uint32_t i = 0; i < H; ++i) {
                h_x[i]        = 0.35f * std::sin(static_cast<float>(i) * 0.13f + 0.2f);
                h_sh_ginp[i]  = 0.20f * std::cos(static_cast<float>(i) * 0.09f - 0.1f);
                h_init_out[i] = 0.25f * std::sin(static_cast<float>(i) * 0.05f + 0.7f);
            }
            for (uint32_t e = 0; e < E; ++e) {
                h_rlogits[e] = 0.8f * std::sin(static_cast<float>(e) * 1.17f + 0.3f);
            }
            auto q_g   = make_valid_ggml_matrix(si::DType::IQ3_XXS, E * FF, H);
            auto q_u   = make_valid_ggml_matrix(si::DType::IQ4_XS,  E * FF, H);
            auto q_dn  = make_valid_ggml_matrix(si::DType::IQ4_XS,  E * H,  FF);
            auto q_shg = make_valid_ggml_matrix(si::DType::Q8_0,    FF,     H);
            auto q_shu = make_valid_ggml_matrix(si::DType::Q8_0,    FF,     H);
            auto q_shd = make_valid_ggml_matrix(si::DType::Q8_0,    H,      FF);

            // Exact FP32 CPU reference
            float lmax = h_rlogits[0];
            for (uint32_t e = 1; e < E; ++e) lmax = std::max(lmax, h_rlogits[e]);
            std::vector<float> probs(E);
            double lsum = 0.0;
            for (uint32_t e = 0; e < E; ++e) { probs[e] = std::exp(h_rlogits[e] - lmax); lsum += probs[e]; }
            for (uint32_t e = 0; e < E; ++e) probs[e] = static_cast<float>(probs[e] / lsum);
            std::vector<uint32_t> order(E);
            for (uint32_t e = 0; e < E; ++e) order[e] = e;
            std::partial_sort(order.begin(), order.begin() + TK, order.end(),
                              [&](uint32_t a, uint32_t b) { return probs[a] > probs[b]; });
            double wsum = 0.0;
            for (uint32_t k = 0; k < TK; ++k) wsum += probs[order[k]];

            std::vector<double> ref(H, 0.0);
            std::vector<float> row_h(H), row_ff(FF), act_ff(FF);
            const std::size_t g_rb = si::dtype_nbytes(si::DType::IQ3_XXS, H);
            const std::size_t u_rb = si::dtype_nbytes(si::DType::IQ4_XS,  H);
            const std::size_t d_rb = si::dtype_nbytes(si::DType::IQ4_XS,  FF);
            const std::size_t sh_grb = si::dtype_nbytes(si::DType::Q8_0, H);
            const std::size_t sh_drb = si::dtype_nbytes(si::DType::Q8_0, FF);
            for (uint32_t k = 0; k < TK; ++k) {
                const uint32_t eid = order[k];
                const double ew = static_cast<double>(probs[eid]) / wsum;
                for (uint32_t f = 0; f < FF; ++f) {
                    si::dequantize_row(si::DType::IQ3_XXS, q_g.data() + static_cast<std::size_t>(eid * FF + f) * g_rb, row_h.data(), H);
                    double gacc = 0.0;
                    for (uint32_t j = 0; j < H; ++j) gacc += static_cast<double>(h_x[j]) * row_h[j];
                    si::dequantize_row(si::DType::IQ4_XS,  q_u.data() + static_cast<std::size_t>(eid * FF + f) * u_rb, row_h.data(), H);
                    double uacc = 0.0;
                    for (uint32_t j = 0; j < H; ++j) uacc += static_cast<double>(h_x[j]) * row_h[j];
                    act_ff[f] = static_cast<float>((gacc / (1.0 + std::exp(-gacc))) * uacc);
                }
                for (uint32_t o = 0; o < H; ++o) {
                    si::dequantize_row(si::DType::IQ4_XS, q_dn.data() + static_cast<std::size_t>(eid * H + o) * d_rb, row_ff.data(), FF);
                    double dacc = 0.0;
                    for (uint32_t f = 0; f < FF; ++f) dacc += static_cast<double>(act_ff[f]) * row_ff[f];
                    ref[o] += ew * dacc;
                }
            }
            double sh_gate_dot = 0.0;
            for (uint32_t j = 0; j < H; ++j) sh_gate_dot += static_cast<double>(h_x[j]) * h_sh_ginp[j];
            const double sh_scale = 1.0 / (1.0 + std::exp(-sh_gate_dot));
            for (uint32_t f = 0; f < FF; ++f) {
                si::dequantize_row(si::DType::Q8_0, q_shg.data() + static_cast<std::size_t>(f) * sh_grb, row_h.data(), H);
                double gacc = 0.0;
                for (uint32_t j = 0; j < H; ++j) gacc += static_cast<double>(h_x[j]) * row_h[j];
                si::dequantize_row(si::DType::Q8_0, q_shu.data() + static_cast<std::size_t>(f) * sh_grb, row_h.data(), H);
                double uacc = 0.0;
                for (uint32_t j = 0; j < H; ++j) uacc += static_cast<double>(h_x[j]) * row_h[j];
                act_ff[f] = static_cast<float>((gacc / (1.0 + std::exp(-gacc))) * uacc);
            }
            for (uint32_t o = 0; o < H; ++o) {
                si::dequantize_row(si::DType::Q8_0, q_shd.data() + static_cast<std::size_t>(o) * sh_drb, row_ff.data(), FF);
                double dacc = 0.0;
                for (uint32_t f = 0; f < FF; ++f) dacc += static_cast<double>(act_ff[f]) * row_ff[f];
                ref[o] += sh_scale * dacc;
            }

            auto dx   = *cuda->allocate(H * sizeof(float));
            auto drl  = *cuda->allocate(E * sizeof(float));
            auto dg   = *cuda->allocate(q_g.size());
            auto du   = *cuda->allocate(q_u.size());
            auto ddn  = *cuda->allocate(q_dn.size());
            auto dshg = *cuda->allocate(q_shg.size());
            auto dshu = *cuda->allocate(q_shu.size());
            auto dshd = *cuda->allocate(q_shd.size());
            auto dshi = *cuda->allocate(H * sizeof(float));
            auto dout = *cuda->allocate(H * sizeof(float));
            check(cuda->copy_to_device(*dx, 0, h_x.data(), H * sizeof(float)).is_ok(), "moe2l dx");
            check(cuda->copy_to_device(*drl, 0, h_rlogits.data(), E * sizeof(float)).is_ok(), "moe2l drl");
            check(cuda->copy_to_device(*dg, 0, q_g.data(), q_g.size()).is_ok(), "moe2l dg");
            check(cuda->copy_to_device(*du, 0, q_u.data(), q_u.size()).is_ok(), "moe2l du");
            check(cuda->copy_to_device(*ddn, 0, q_dn.data(), q_dn.size()).is_ok(), "moe2l ddn");
            check(cuda->copy_to_device(*dshg, 0, q_shg.data(), q_shg.size()).is_ok(), "moe2l dshg");
            check(cuda->copy_to_device(*dshu, 0, q_shu.data(), q_shu.size()).is_ok(), "moe2l dshu");
            check(cuda->copy_to_device(*dshd, 0, q_shd.data(), q_shd.size()).is_ok(), "moe2l dshd");
            check(cuda->copy_to_device(*dshi, 0, h_sh_ginp.data(), H * sizeof(float)).is_ok(), "moe2l dshi");

            auto& cs = cuda->default_stream();
            for (bool acc_out : {false, true}) {
                check(cuda->copy_to_device(*dout, 0, h_init_out.data(), H * sizeof(float)).is_ok(), "moe2l init out");
                si::MoeFusedParams mp{};
                mp.M = 1u; mp.H = H; mp.FF = FF; mp.num_experts = E; mp.top_k = TK;
                mp.norm_topk_prob = true; mp.gelu = false;
                mp.gate_dtype = si::DType::IQ3_XXS; mp.up_dtype = si::DType::IQ4_XS; mp.down_dtype = si::DType::IQ4_XS;
                mp.shexp_ff = FF; mp.shexp_dtype = si::DType::Q8_0;
                mp.accumulate_out = acc_out;
                check(cuda->op_moe_fused_ffn(cs, *dx, *drl, *dg, *du, *ddn, *dout, mp,
                                             dshg.get(), dshu.get(), dshd.get(), dshi.get()).is_ok(),
                      "cuda 2-launch MoE+ShExp");
                std::vector<float> got(H);
                check(cuda->copy_from_device(got.data(), *dout, 0, H * sizeof(float)).is_ok(), "moe2l read");
                double d2 = 0.0, r2 = 0.0;
                for (uint32_t o = 0; o < H; ++o) {
                    const double expect = ref[o] + (acc_out ? static_cast<double>(h_init_out[o]) : 0.0);
                    const double e = static_cast<double>(got[o]) - expect;
                    d2 += e * e;
                    r2 += expect * expect;
                }
                const double rel = std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
                std::printf("  [cuda:0 1r-MoE+ShExp IQ3_XXS/IQ4_XS acc=%d] rel_l2=%.6f\n", acc_out ? 1 : 0, rel);
                check(rel < 2e-2, "cuda 1r-MoE+ShExp parity");
            }
            // Also verify routed-only (ShGate=nullptr) with GeLU activation
            {
                std::vector<double> ref_g(H, 0.0);
                for (uint32_t k = 0; k < TK; ++k) {
                    const uint32_t eid = order[k];
                    const double ew = static_cast<double>(probs[eid]) / wsum;
                    for (uint32_t f = 0; f < FF; ++f) {
                        si::dequantize_row(si::DType::IQ3_XXS, q_g.data() + static_cast<std::size_t>(eid * FF + f) * g_rb, row_h.data(), H);
                        double gacc = 0.0;
                        for (uint32_t j = 0; j < H; ++j) gacc += static_cast<double>(h_x[j]) * row_h[j];
                        si::dequantize_row(si::DType::IQ4_XS, q_u.data() + static_cast<std::size_t>(eid * FF + f) * u_rb, row_h.data(), H);
                        double uacc = 0.0;
                        for (uint32_t j = 0; j < H; ++j) uacc += static_cast<double>(h_x[j]) * row_h[j];
                        const double g_act = 0.5 * gacc * (1.0 + std::tanh(0.7978845608028654 * (gacc + 0.044715 * gacc * gacc * gacc)));
                        act_ff[f] = static_cast<float>(g_act * uacc);
                    }
                    for (uint32_t o = 0; o < H; ++o) {
                        si::dequantize_row(si::DType::IQ4_XS, q_dn.data() + static_cast<std::size_t>(eid * H + o) * d_rb, row_ff.data(), FF);
                        double dacc = 0.0;
                        for (uint32_t f = 0; f < FF; ++f) dacc += static_cast<double>(act_ff[f]) * row_ff[f];
                        ref_g[o] += ew * dacc;
                    }
                }
                si::MoeFusedParams mp{};
                mp.M = 1u; mp.H = H; mp.FF = FF; mp.num_experts = E; mp.top_k = TK;
                mp.norm_topk_prob = true; mp.gelu = true;
                mp.gate_dtype = si::DType::IQ3_XXS; mp.up_dtype = si::DType::IQ4_XS; mp.down_dtype = si::DType::IQ4_XS;
                check(cuda->op_moe_fused_ffn(cs, *dx, *drl, *dg, *du, *ddn, *dout, mp).is_ok(),
                      "cuda 1r-MoE routed-only GeLU");
                std::vector<float> got_g(H);
                check(cuda->copy_from_device(got_g.data(), *dout, 0, H * sizeof(float)).is_ok(), "moe1r gelu read");
                double d2 = 0.0, r2 = 0.0;
                for (uint32_t o = 0; o < H; ++o) {
                    const double e = static_cast<double>(got_g[o]) - ref_g[o];
                    d2 += e * e; r2 += ref_g[o] * ref_g[o];
                }
                const double rel_g = std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
                std::printf("  [cuda:0 1r-MoE routed-only GeLU] rel_l2=%.6f\n", rel_g);
                check(rel_g < 2e-2, "cuda 1r-MoE routed-only GeLU parity");
            }
        }

        // 5) Fused op_hc_read_fused (M=1, hc4, lr256) -> Q5_K GEMM (verifies fused q8out emission)
        {
            const uint32_t H = 512u, HC = 4u, LR = 256u, N_OUT = 256u;
            const uint32_t HN = H * HC;
            std::vector<float> h_streams(HN), h_wn(HN);
            for (uint32_t i = 0; i < HN; ++i) {
                h_streams[i] = 0.4f * std::sin(static_cast<float>(i) * 0.07f + 0.1f);
                h_wn[i]      = 0.8f + 0.2f * std::cos(static_cast<float>(i) * 0.05f);
            }
            auto q_down = make_valid_ggml_matrix(si::DType::Q8_0, LR + HC, HN);
            auto q_up   = make_valid_ggml_matrix(si::DType::Q8_0, HN, LR);
            auto q_q5k  = make_valid_ggml_matrix(si::DType::Q5_K, N_OUT, H);

            auto dh    = *cuda->allocate(HN * sizeof(float));
            auto dwn   = *cuda->allocate(HN * sizeof(float));
            auto dwd   = *cuda->allocate(q_down.size());
            auto dwu   = *cuda->allocate(q_up.size());
            auto dwq5  = *cuda->allocate(q_q5k.size());
            auto dxout = *cuda->allocate(H * sizeof(float));
            auto dinj  = *cuda->allocate(HC * sizeof(float));
            auto dout  = *cuda->allocate(N_OUT * sizeof(float));
            check(cuda->copy_to_device(*dh,   0, h_streams.data(), HN * sizeof(float)).is_ok(), "hcq8 dh");
            check(cuda->copy_to_device(*dwn,  0, h_wn.data(),      HN * sizeof(float)).is_ok(), "hcq8 dwn");
            check(cuda->copy_to_device(*dwd,  0, q_down.data(),    q_down.size()).is_ok(), "hcq8 dwd");
            check(cuda->copy_to_device(*dwu,  0, q_up.data(),      q_up.size()).is_ok(), "hcq8 dwu");
            check(cuda->copy_to_device(*dwq5, 0, q_q5k.data(),     q_q5k.size()).is_ok(), "hcq8 dwq5");

            auto& cs = cuda->default_stream();
            si::HcParams hp{};
            hp.tokens = 1u; hp.hidden_dim = H; hp.hc_count = HC; hp.low_rank = LR;
            hp.eps = 1e-6f; hp.add_one = false;
            hp.down_inj_dtype = si::DType::Q8_0; hp.up_dtype = si::DType::Q8_0;
            check(cuda->op_hc_read_fused(cs, *dh, nullptr, nullptr, *dwn, *dwd, *dwu, *dxout, *dinj, hp).is_ok(),
                  "cuda op_hc_read_fused M=1");
            check(cuda->op_gemm(cs, *dxout, *dwq5, *dout,
                                {.M = 1u, .N = N_OUT, .K = H, .trans_b = true, .b_dtype = si::DType::Q5_K}).is_ok(),
                  "cuda hc q8out -> Q5_K gemm");
            std::vector<float> got_fused(N_OUT), x_host(H);
            check(cuda->copy_from_device(got_fused.data(), *dout, 0, N_OUT * sizeof(float)).is_ok(), "hcq8 read fused");
            check(cuda->copy_from_device(x_host.data(), *dxout, 0, H * sizeof(float)).is_ok(), "hcq8 read x");
            // Invalidate q8_preq_ via copy_to_device of identical x_host and re-run Q5_K GEMM via fresh k_quantize_q8_1
            check(cuda->copy_to_device(*dxout, 0, x_host.data(), H * sizeof(float)).is_ok(), "hcq8 fresh x");
            check(cuda->op_gemm(cs, *dxout, *dwq5, *dout,
                                {.M = 1u, .N = N_OUT, .K = H, .trans_b = true, .b_dtype = si::DType::Q5_K}).is_ok(),
                  "cuda hc fresh -> Q5_K gemm");
            std::vector<float> got_fresh(N_OUT);
            check(cuda->copy_from_device(got_fresh.data(), *dout, 0, N_OUT * sizeof(float)).is_ok(), "hcq8 read fresh");
            double fd2 = 0.0, fr2 = 0.0;
            for (uint32_t i = 0; i < N_OUT; ++i) {
                const double e = static_cast<double>(got_fused[i]) - static_cast<double>(got_fresh[i]);
                fd2 += e * e;
                fr2 += static_cast<double>(got_fresh[i]) * static_cast<double>(got_fresh[i]);
            }
            const double hc_rel = std::sqrt(fd2) / std::max(1e-6, std::sqrt(fr2));
            std::printf("  [cuda:0 hc_read_fused q8out->Q5_K] fused_vs_fresh_rel=%.6f\n", hc_rel);
            check(hc_rel < 1e-4, "cuda hc_read_fused q8out -> Q5_K parity");
        }

        // 6) Fused k_gdn_m1_coop OutQ8 -> Q8_0 GEMM parity
        {
            const uint32_t NKH = 4u, NVH = 8u, HKD = 128u, HVD = 128u, CK = 4u;
            const uint32_t CDIM = NKH * HKD * 2u + NVH * HVD;
            const uint32_t QKVZ = CDIM + NVH * HVD;
            const uint32_t OUT_D = NVH * HVD, N_OUT = 256u;
            std::vector<float> h_qkvz(QKVZ), h_ba(NVH * 2u), h_cw(CDIM * CK), h_alog(NVH), h_dt(NVH), h_nw(HVD);
            std::vector<float> h_cstate(CDIM * (CK - 1u), 0.0f), h_sstate(NVH * HKD * HVD, 0.0f);
            for (uint32_t i = 0; i < QKVZ; ++i) h_qkvz[i] = 0.25f * std::sin(static_cast<float>(i) * 0.11f);
            for (uint32_t i = 0; i < NVH * 2u; ++i) h_ba[i] = 0.1f * std::cos(static_cast<float>(i) * 0.3f);
            for (uint32_t i = 0; i < CDIM * CK; ++i) h_cw[i] = 0.2f * std::sin(static_cast<float>(i) * 0.07f);
            for (uint32_t i = 0; i < NVH; ++i) { h_alog[i] = -0.5f; h_dt[i] = 0.1f; }
            for (uint32_t i = 0; i < HVD; ++i) h_nw[i] = 1.0f;
            auto q_o = make_valid_ggml_matrix(si::DType::Q8_0, N_OUT, OUT_D);

            auto dqkvz = *cuda->allocate(QKVZ * sizeof(float));
            auto dba   = *cuda->allocate(NVH * 2u * sizeof(float));
            auto dcw   = *cuda->allocate(CDIM * CK * sizeof(float));
            auto dalog = *cuda->allocate(NVH * sizeof(float));
            auto ddt   = *cuda->allocate(NVH * sizeof(float));
            auto dnw   = *cuda->allocate(HVD * sizeof(float));
            auto dcs   = *cuda->allocate(h_cstate.size() * sizeof(float));
            auto dss   = *cuda->allocate(h_sstate.size() * sizeof(float));
            auto dgout = *cuda->allocate(OUT_D * sizeof(float));
            auto dwo   = *cuda->allocate(q_o.size());
            auto dpout = *cuda->allocate(N_OUT * sizeof(float));
            check(cuda->copy_to_device(*dqkvz, 0, h_qkvz.data(), h_qkvz.size() * sizeof(float)).is_ok(), "gdnq8 qkvz");
            check(cuda->copy_to_device(*dba,   0, h_ba.data(),   h_ba.size() * sizeof(float)).is_ok(), "gdnq8 ba");
            check(cuda->copy_to_device(*dcw,   0, h_cw.data(),   h_cw.size() * sizeof(float)).is_ok(), "gdnq8 cw");
            check(cuda->copy_to_device(*dalog, 0, h_alog.data(), h_alog.size() * sizeof(float)).is_ok(), "gdnq8 alog");
            check(cuda->copy_to_device(*ddt,   0, h_dt.data(),   h_dt.size() * sizeof(float)).is_ok(), "gdnq8 dt");
            check(cuda->copy_to_device(*dnw,   0, h_nw.data(),   h_nw.size() * sizeof(float)).is_ok(), "gdnq8 nw");
            check(cuda->copy_to_device(*dcs,   0, h_cstate.data(), h_cstate.size() * sizeof(float)).is_ok(), "gdnq8 cs");
            check(cuda->copy_to_device(*dss,   0, h_sstate.data(), h_sstate.size() * sizeof(float)).is_ok(), "gdnq8 ss");
            check(cuda->copy_to_device(*dwo,   0, q_o.data(),    q_o.size()).is_ok(), "gdnq8 wo");

            auto& cs = cuda->default_stream();
            si::GdnGpuParams gp{};
            gp.seq_len = 1u; gp.conv_dim = CDIM; gp.conv_kernel = CK;
            gp.n_k_heads = NKH; gp.n_v_heads = NVH; gp.head_k_dim = HKD; gp.head_v_dim = HVD;
            gp.qkvz_stride = QKVZ; gp.ba_stride = NVH * 2u; gp.norm_eps = 1e-6f;
            gp.a_is_neg_exp = true; gp.sigmoid_gate = false;
            check(cuda->op_gdn_step(cs, *dqkvz, nullptr, *dba, nullptr, *dcw, dalog.get(), ddt.get(), dnw.get(),
                                    *dcs, *dss, *dgout, gp).is_ok(), "cuda op_gdn_step M=1");
            check(cuda->op_gemm(cs, *dgout, *dwo, *dpout,
                                {.M = 1u, .N = N_OUT, .K = OUT_D, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok(),
                  "cuda gdn OutQ8 -> Q8_0 gemm");
            std::vector<float> got_fused(N_OUT), g_host(OUT_D);
            check(cuda->copy_from_device(got_fused.data(), *dpout, 0, N_OUT * sizeof(float)).is_ok(), "gdnq8 read fused");
            check(cuda->copy_from_device(g_host.data(), *dgout, 0, OUT_D * sizeof(float)).is_ok(), "gdnq8 read out");
            check(cuda->copy_to_device(*dgout, 0, g_host.data(), OUT_D * sizeof(float)).is_ok(), "gdnq8 fresh out");
            check(cuda->op_gemm(cs, *dgout, *dwo, *dpout,
                                {.M = 1u, .N = N_OUT, .K = OUT_D, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok(),
                  "cuda gdn fresh -> Q8_0 gemm");
            std::vector<float> got_fresh(N_OUT);
            check(cuda->copy_from_device(got_fresh.data(), *dpout, 0, N_OUT * sizeof(float)).is_ok(), "gdnq8 read fresh");
            double fd2 = 0.0, fr2 = 0.0;
            for (uint32_t i = 0; i < N_OUT; ++i) {
                const double e = static_cast<double>(got_fused[i]) - static_cast<double>(got_fresh[i]);
                fd2 += e * e;
                fr2 += static_cast<double>(got_fresh[i]) * static_cast<double>(got_fresh[i]);
            }
            const double gdn_rel = std::sqrt(fd2) / std::max(1e-6, std::sqrt(fr2));
            // Also verify 8-lane 128B k_gdn_m1_coop output & SsmState match CPU reference directly!
            std::vector<float> got_ss(h_sstate.size());
            check(cuda->copy_from_device(got_ss.data(), *dss, 0, got_ss.size() * sizeof(float)).is_ok(), "gdnq8 read ss");
            auto cqkvz = *cpu->allocate(h_qkvz.size() * 4), cba = *cpu->allocate(h_ba.size() * 4);
            auto ccw = *cpu->allocate(h_cw.size() * 4), calog = *cpu->allocate(h_alog.size() * 4);
            auto cdt = *cpu->allocate(h_dt.size() * 4), cnw = *cpu->allocate(h_nw.size() * 4);
            auto ccs = *cpu->allocate(h_cstate.size() * 4), css = *cpu->allocate(h_sstate.size() * 4);
            auto cgout = *cpu->allocate(OUT_D * 4);
            check(cpu->copy_to_device(*cqkvz, 0, h_qkvz.data(), h_qkvz.size() * 4).is_ok(), "cpu gdn qkvz");
            check(cpu->copy_to_device(*cba, 0, h_ba.data(), h_ba.size() * 4).is_ok(), "cpu gdn ba");
            check(cpu->copy_to_device(*ccw, 0, h_cw.data(), h_cw.size() * 4).is_ok(), "cpu gdn cw");
            check(cpu->copy_to_device(*calog, 0, h_alog.data(), h_alog.size() * 4).is_ok(), "cpu gdn alog");
            check(cpu->copy_to_device(*cdt, 0, h_dt.data(), h_dt.size() * 4).is_ok(), "cpu gdn dt");
            check(cpu->copy_to_device(*cnw, 0, h_nw.data(), h_nw.size() * 4).is_ok(), "cpu gdn nw");
            check(cpu->copy_to_device(*ccs, 0, h_cstate.data(), h_cstate.size() * 4).is_ok(), "cpu gdn cs");
            check(cpu->copy_to_device(*css, 0, h_sstate.data(), h_sstate.size() * 4).is_ok(), "cpu gdn ss");
            check(cpu->op_gdn_step(cpu->default_stream(), *cqkvz, nullptr, *cba, nullptr, *ccw,
                                   calog.get(), cdt.get(), cnw.get(), *ccs, *css, *cgout, gp).is_ok(),
                  "cpu op_gdn_step ref");
            std::vector<float> ref_gout(OUT_D), ref_ss(h_sstate.size());
            check(cpu->copy_from_device(ref_gout.data(), *cgout, 0, OUT_D * 4).is_ok(), "cpu gdn out");
            check(cpu->copy_from_device(ref_ss.data(), *css, 0, ref_ss.size() * 4).is_ok(), "cpu gdn ss");
            float gdn_out_max = 0.0f, gdn_ss_max = 0.0f;
            for (uint32_t i = 0; i < OUT_D; ++i) gdn_out_max = std::max(gdn_out_max, std::fabs(g_host[i] - ref_gout[i]));
            for (std::size_t i = 0; i < ref_ss.size(); ++i) gdn_ss_max = std::max(gdn_ss_max, std::fabs(got_ss[i] - ref_ss[i]));
            std::printf("  [cuda:0 gdn_m1_coop 8-lane OutQ8->Q8_0] fused_vs_fresh_rel=%.6f out_max=%.2e ss_max=%.2e\n",
                        gdn_rel, gdn_out_max, gdn_ss_max);
            check(gdn_rel < 1e-4, "cuda gdn_m1_coop OutQ8 -> Q8_0 parity");
            check(gdn_out_max < 1e-4f && gdn_ss_max < 1e-4f, "cuda 8-lane gdn_m1_coop vs cpu parity");
        }

        // 7) 8-warp/expert op_moe_router_topk (BLOCK_EXPS=1) parity for E=128 & E=256 (F32 + Q8_0)
        {
            const uint32_t H = 512u, TK = 8u;
            std::vector<float> h_x(H), h_wn(H, 1.0f);
            for (uint32_t i = 0; i < H; ++i) h_x[i] = 0.3f * std::sin(static_cast<float>(i) * 0.19f + 0.4f);
            auto dx = *cuda->allocate(H * sizeof(float));
            auto dwn = *cuda->allocate(H * sizeof(float));
            auto dy = *cuda->allocate(H * sizeof(float));
            auto dids = *cuda->allocate(TK * sizeof(int32_t));
            auto dtw  = *cuda->allocate(TK * sizeof(float));
            check(cuda->copy_to_device(*dx, 0, h_x.data(), H * sizeof(float)).is_ok(), "rtr dx");
            check(cuda->copy_to_device(*dwn, 0, h_wn.data(), H * sizeof(float)).is_ok(), "rtr dwn");
            auto& cs = cuda->default_stream();
            for (uint32_t E : {128u, 256u}) {
                // F32 router
                std::vector<float> h_rw(E * H);
                for (uint32_t e = 0; e < E; ++e) {
                    for (uint32_t j = 0; j < H; ++j) {
                        h_rw[e * H + j] = 0.15f * std::cos(static_cast<float>(e * 37u + j) * 0.03f);
                    }
                }
                auto drw = *cuda->allocate(h_rw.size() * sizeof(float));
                check(cuda->copy_to_device(*drw, 0, h_rw.data(), h_rw.size() * sizeof(float)).is_ok(), "rtr drw");
                check(cuda->op_moe_router_topk(cs, *dx, *drw, *dids, *dtw, 1u, H, E, TK,
                                               si::DType::F32, 1.0f, true).is_ok(), "cuda router F32");
                std::vector<int32_t> got_ids(TK);
                std::vector<float> got_w(TK);
                check(cuda->copy_from_device(got_ids.data(), *dids, 0, TK * sizeof(int32_t)).is_ok(), "rtr ids");
                check(cuda->copy_from_device(got_w.data(),   *dtw,  0, TK * sizeof(float)).is_ok(), "rtr w");

                std::vector<float> ref_lg(E, 0.0f);
                float lmax = -1e30f;
                for (uint32_t e = 0; e < E; ++e) {
                    double s = 0.0;
                    for (uint32_t j = 0; j < H; ++j) s += static_cast<double>(h_x[j]) * h_rw[e * H + j];
                    ref_lg[e] = static_cast<float>(s);
                    lmax = std::max(lmax, ref_lg[e]);
                }
                std::vector<float> ref_p(E);
                double ps = 0.0;
                for (uint32_t e = 0; e < E; ++e) { ref_p[e] = std::exp(ref_lg[e] - lmax); ps += ref_p[e]; }
                for (uint32_t e = 0; e < E; ++e) ref_p[e] = static_cast<float>(ref_p[e] / ps);
                std::vector<uint32_t> ord(E);
                for (uint32_t e = 0; e < E; ++e) ord[e] = e;
                std::partial_sort(ord.begin(), ord.begin() + TK, ord.end(),
                                  [&](uint32_t a, uint32_t b) { return ref_p[a] > ref_p[b]; });
                double ws = 0.0;
                for (uint32_t k = 0; k < TK; ++k) ws += ref_p[ord[k]];
                float max_wd = 0.0f;
                for (uint32_t k = 0; k < TK; ++k) {
                    check(got_ids[k] == static_cast<int32_t>(ord[k]), "cuda router F32 topk id match");
                    max_wd = std::max(max_wd, std::fabs(got_w[k] - static_cast<float>(ref_p[ord[k]] / ws)));
                }
                std::printf("  [cuda:0 router F32 E=%u BLOCK_EXPS=1] max_w_diff=%.6f\n", E, max_wd);
                check(max_wd < 1e-4f, "cuda router F32 topk weight parity");
            }
            // Q8_0 router with q8_preq_ hit from op_rmsnorm
            const uint32_t E = 256u;
            auto q_rw = make_valid_ggml_matrix(si::DType::Q8_0, E, H);
            auto dqrw = *cuda->allocate(q_rw.size());
            check(cuda->copy_to_device(*dqrw, 0, q_rw.data(), q_rw.size()).is_ok(), "rtr dqrw");
            check(cuda->op_rmsnorm(cs, *dx, *dwn, *dy, {.rows = 1u, .cols = H, .eps = 1e-5f}).is_ok(), "rtr rmsnorm");
            check(cuda->op_moe_router_topk(cs, *dy, *dqrw, *dids, *dtw, 1u, H, E, TK,
                                           si::DType::Q8_0, 1.0f, true).is_ok(), "cuda router Q8_0 preq");
            std::vector<int32_t> ids_preq(TK), ids_fresh(TK);
            std::vector<float> w_preq(TK), w_fresh(TK), y_host(H);
            check(cuda->copy_from_device(ids_preq.data(), *dids, 0, TK * sizeof(int32_t)).is_ok(), "rtr q8 ids1");
            check(cuda->copy_from_device(w_preq.data(),   *dtw,  0, TK * sizeof(float)).is_ok(), "rtr q8 w1");
            check(cuda->copy_from_device(y_host.data(),   *dy,   0, H * sizeof(float)).is_ok(), "rtr q8 y");
            check(cuda->copy_to_device(*dy, 0, y_host.data(), H * sizeof(float)).is_ok(), "rtr q8 inv");
            check(cuda->op_moe_router_topk(cs, *dy, *dqrw, *dids, *dtw, 1u, H, E, TK,
                                           si::DType::Q8_0, 1.0f, true).is_ok(), "cuda router Q8_0 fresh");
            check(cuda->copy_from_device(ids_fresh.data(), *dids, 0, TK * sizeof(int32_t)).is_ok(), "rtr q8 ids2");
            check(cuda->copy_from_device(w_fresh.data(),   *dtw,  0, TK * sizeof(float)).is_ok(), "rtr q8 w2");
            float max_qw = 0.0f;
            for (uint32_t k = 0; k < TK; ++k) {
                check(ids_preq[k] == ids_fresh[k], "cuda router Q8_0 preq vs fresh id");
                max_qw = std::max(max_qw, std::fabs(w_preq[k] - w_fresh[k]));
            }
            std::printf("  [cuda:0 router Q8_0 E=256 preq] max_w_diff=%.6f\n", max_qw);
            check(max_qw < 1e-5f, "cuda router Q8_0 preq vs fresh parity");
        }

        // 8) CUDA fused op_sigmoid_mul Q8_1 emission -> Q8_0 GEMM parity (elem + scalar_gate) & 1-row Q5_K/Q6_K M==1 parity
        {
            auto& cs = cuda->default_stream();
            const uint32_t K = 512u, N = 1024u;
            std::vector<float> hy(K), hgate(K);
            for (uint32_t i = 0; i < K; ++i) {
                hy[i]    = 0.45f * std::sin(static_cast<float>(i) * 0.037f + 0.1f);
                hgate[i] = 1.1f  * std::cos(static_cast<float>(i) * 0.023f - 0.2f);
            }
            auto qw8 = make_valid_ggml_matrix(si::DType::Q8_0, N, K);
            auto dy = *cuda->allocate(K * 4), dg = *cuda->allocate(K * 4);
            auto dw8 = *cuda->allocate(qw8.size()), do1 = *cuda->allocate(N * 4), do2 = *cuda->allocate(N * 4);
            check(cuda->copy_to_device(*dg, 0, hgate.data(), K * 4).is_ok(), "sigq8 dg");
            check(cuda->copy_to_device(*dw8, 0, qw8.data(), qw8.size()).is_ok(), "sigq8 dw8");
            for (bool sg : {false, true}) {
                check(cuda->copy_to_device(*dy, 0, hy.data(), K * 4).is_ok(), "sigq8 dy");
                check(cuda->op_sigmoid_mul(cs, *dg, *dy, {.rows = 1u, .cols = K, .scalar_gate = sg}).is_ok(), "cuda op_sigmoid_mul q8out");
                check(cuda->op_gemm(cs, *dy, *dw8, *do1, {.M = 1u, .N = N, .K = K, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok(), "cuda sigq8 fused gemm");
                std::vector<float> y_after(K), g1(N), g2(N);
                check(cuda->copy_from_device(y_after.data(), *dy, 0, K * 4).is_ok(), "sigq8 read y");
                check(cuda->copy_from_device(g1.data(), *do1, 0, N * 4).is_ok(), "sigq8 read g1");
                // Invalidate q8_preq_ via copy_to_device and rerun GEMM for fresh quantization comparison
                check(cuda->copy_to_device(*dy, 0, y_after.data(), K * 4).is_ok(), "sigq8 inv");
                check(cuda->op_gemm(cs, *dy, *dw8, *do2, {.M = 1u, .N = N, .K = K, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok(), "cuda sigq8 fresh gemm");
                check(cuda->copy_from_device(g2.data(), *do2, 0, N * 4).is_ok(), "sigq8 read g2");
                double d2 = 0.0, r2 = 0.0;
                for (uint32_t i = 0; i < N; ++i) {
                    const double df = g1[i] - g2[i];
                    d2 += df * df; r2 += static_cast<double>(g2[i]) * g2[i];
                }
                const double rel = std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
                std::printf("  [cuda:0 sigmoid_mul(%s) q8out->Q8_0] fused_vs_fresh_rel=%.6f\n",
                            sg ? "scalar" : "elem", rel);
                check(rel < 1e-5, "cuda sigmoid_mul q8out parity");
            }
            for (si::DType qdt : {si::DType::Q5_K, si::DType::Q6_K}) {
                auto qw = make_valid_ggml_matrix(qdt, N, K);
                auto dw = *cuda->allocate(qw.size());
                check(cuda->copy_to_device(*dw, 0, qw.data(), qw.size()).is_ok(), "q56 dw");
                check(cuda->copy_to_device(*dy, 0, hy.data(), K * 4).is_ok(), "q56 dy");
                check(cuda->op_gemm(cs, *dy, *dw, *do1, {.M = 1u, .N = N, .K = K, .trans_b = true, .b_dtype = qdt}).is_ok(), "cuda 1r q56 gemm");
                std::vector<float> got(N);
                check(cuda->copy_from_device(got.data(), *do1, 0, N * 4).is_ok(), "q56 read");
                const std::size_t rb = si::dtype_nbytes(qdt, K);
                double d2 = 0.0, r2 = 0.0;
                for (uint32_t n = 0; n < N; ++n) {
                    const float ref = si::vec_dot_quant_f32(qdt, hy.data(), qw.data() + static_cast<std::size_t>(n) * rb, K);
                    const double df = got[n] - ref;
                    d2 += df * df; r2 += static_cast<double>(ref) * ref;
                }
                const double rel = std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
                std::printf("  [cuda:0 1r-GEMV %s N=%u K=%u] rel_l2=%.6f\n", si::dtype_name(qdt), N, K, rel);
                check(rel < 0.015, "cuda 1r Q5_K/Q6_K parity");
            }
        }
    }

    // CPU 4x4 IQ3_XXS / IQ4_XS micro-kernels + unified CpuDevice::op_moe_fused_ffn M=6 prefill parity
    {
        const uint32_t K = 512u, nb = K >> 5u;
        std::vector<float> ax(4u * K);
        for (std::size_t i = 0; i < ax.size(); ++i) ax[i] = 0.4f * std::sin(static_cast<float>(i) * 0.029f + 0.3f);
        std::vector<si::BlockQ8_1> aq(4u * nb);
        const si::BlockQ8_1* arows[4];
        for (uint32_t m = 0; m < 4u; ++m) {
            si::quantize_row_q8_1(ax.data() + static_cast<std::size_t>(m) * K, aq.data() + static_cast<std::size_t>(m) * nb, K);
            arows[m] = aq.data() + static_cast<std::size_t>(m) * nb;
        }
        for (si::DType dt : {si::DType::IQ2_XXS, si::DType::IQ2_XS, si::DType::IQ2_S, si::DType::IQ3_XXS, si::DType::IQ4_XS}) {
            auto w = make_valid_ggml_matrix(dt, 4u, K);
            const std::size_t rb = si::dtype_nbytes(dt, K);
            check(si::dtype_supports_q8_1_4x4(dt, K), "dtype_supports_q8_1_4x4");
            for (uint32_t mc : {1u, 2u, 3u, 4u}) {
                float got[4][4]{};
                check(si::vec_dot_q8_1_quant_4x4_simd(dt, arows, mc, w.data(), w.data() + rb,
                                                      w.data() + 2u * rb, w.data() + 3u * rb, K, got),
                      "vec_dot_q8_1_quant_4x4_simd");
                float max_d = 0.0f;
                for (uint32_t m = 0; m < mc; ++m) {
                    float ref[4]{};
                    check(si::vec_dot_q8_1_quant_x4_simd(dt, arows[m], w.data(), w.data() + rb,
                                                         w.data() + 2u * rb, w.data() + 3u * rb, K, ref),
                          "vec_dot_q8_1_quant_x4_simd ref");
                    for (int r = 0; r < 4; ++r) max_d = std::max(max_d, std::fabs(got[m][r] - ref[r]));
                }
                check(max_d < 1e-4f, "cpu 4x4 IQ3_XXS/IQ4_XS vs x4 exact parity");
            }
            std::printf("  [cpu 4x4 %s mc=1..4] parity OK\n", si::dtype_name(dt));
        }

        // CpuDevice::op_moe_fused_ffn M=6 prefill (IQ3_XXS gate + IQ4_XS up/down)
        if (cpu) {
            const uint32_t M = 6u, H = 256u, FF = 256u, E = 8u, TK = 2u;
            std::vector<float> hx(M * H), hrl(M * E);
            for (std::size_t i = 0; i < hx.size(); ++i) hx[i] = 0.35f * std::sin(static_cast<float>(i) * 0.041f);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t e = 0; e < E; ++e) hrl[m * E + e] = (e == (m % 3u) || e == ((m % 3u) + 1u)) ? 3.0f : -2.0f;
            }
            auto wg = make_valid_ggml_matrix(si::DType::IQ3_XXS, E * FF, H);
            auto wu = make_valid_ggml_matrix(si::DType::IQ4_XS,  E * FF, H);
            auto wd = make_valid_ggml_matrix(si::DType::IQ4_XS,  E * H,  FF);
            auto bx = *cpu->allocate(hx.size() * 4), brl = *cpu->allocate(hrl.size() * 4);
            auto bg = *cpu->allocate(wg.size()), bu = *cpu->allocate(wu.size()), bd = *cpu->allocate(wd.size());
            auto bo = *cpu->allocate(M * H * 4);
            check(cpu->copy_to_device(*bx, 0, hx.data(), hx.size() * 4).is_ok(), "cpu moe x");
            check(cpu->copy_to_device(*brl, 0, hrl.data(), hrl.size() * 4).is_ok(), "cpu moe rl");
            check(cpu->copy_to_device(*bg, 0, wg.data(), wg.size()).is_ok(), "cpu moe g");
            check(cpu->copy_to_device(*bu, 0, wu.data(), wu.size()).is_ok(), "cpu moe u");
            check(cpu->copy_to_device(*bd, 0, wd.data(), wd.size()).is_ok(), "cpu moe d");
            si::MoeFusedParams mp{};
            mp.M = M; mp.H = H; mp.FF = FF; mp.num_experts = E; mp.top_k = TK;
            mp.gate_dtype = si::DType::IQ3_XXS; mp.up_dtype = si::DType::IQ4_XS; mp.down_dtype = si::DType::IQ4_XS;
            mp.norm_topk_prob = true;
            check(cpu->op_moe_fused_ffn(cpu->default_stream(), *bx, *brl, *bg, *bu, *bd, *bo, mp).is_ok(), "cpu moe M=6");
            std::vector<float> got(M * H);
            check(cpu->copy_from_device(got.data(), *bo, 0, got.size() * 4).is_ok(), "cpu moe read");

            // Reference using M=1 single-token calls (which use the M<=4 x4 path)
            std::vector<float> ref(M * H, 0.0f);
            auto bx1 = *cpu->allocate(H * 4), brl1 = *cpu->allocate(E * 4), bo1 = *cpu->allocate(H * 4);
            si::MoeFusedParams mp1 = mp; mp1.M = 1u;
            for (uint32_t m = 0; m < M; ++m) {
                check(cpu->copy_to_device(*bx1, 0, hx.data() + m * H, H * 4).is_ok(), "cpu moe1 x");
                check(cpu->copy_to_device(*brl1, 0, hrl.data() + m * E, E * 4).is_ok(), "cpu moe1 rl");
                check(cpu->op_moe_fused_ffn(cpu->default_stream(), *bx1, *brl1, *bg, *bu, *bd, *bo1, mp1).is_ok(), "cpu moe1");
                check(cpu->copy_from_device(ref.data() + m * H, *bo1, 0, H * 4).is_ok(), "cpu moe1 read");
            }
            double d2 = 0.0, r2 = 0.0;
            float max_d = 0.0f, max_r = 0.0f;
            for (std::size_t i = 0; i < got.size(); ++i) {
                const double df = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
                d2 += df * df;
                r2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
                max_d = std::max(max_d, std::fabs(got[i] - ref[i]));
                max_r = std::max(max_r, std::fabs(ref[i]));
            }
            const double rel = std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
            std::printf("  [cpu op_moe_fused_ffn M=6 4x4 IQ3_XXS/IQ4_XS vs M=1] rel_l2=%.2e max_diff=%.2e max_ref=%.2e\n",
                        rel, max_d, max_r);
            check(rel < 1e-5, "cpu op_moe_fused_ffn M=6 4x4 parity");

            // Block-major MB=32 Q8_0 VNNI micro-kernel (vec_dot_q8_0_q8_1_mx4) & M=37 odd-N op_gemm parity (incl. zero row)
            {
                const uint32_t Mq = 37u, Nq = 37u, Kq = 512u, nbq = Kq >> 5;
                std::vector<float> ha(Mq * Kq), hc_init(Mq * Nq);
                for (std::size_t i = 0; i < ha.size(); ++i) ha[i] = 0.4f * std::sin(static_cast<float>(i) * 0.037f);
                std::fill(ha.begin() + 3u * Kq, ha.begin() + 4u * Kq, 0.0f); // exercises branchless aq.d == 0.0f
                for (std::size_t i = 0; i < hc_init.size(); ++i) hc_init[i] = 0.25f * std::cos(static_cast<float>(i) * 0.053f);
                auto wb = make_valid_ggml_matrix(si::DType::Q8_0, Nq, Kq);
                const std::size_t rb = si::dtype_nbytes(si::DType::Q8_0, Kq);

                // Direct vec_dot_q8_0_q8_1_mx4 vs vec_dot_q8_0_q8_1_4x4 for mc = 1, 2, 7, 16, 25, 32
                std::vector<si::BlockQ8_1> aq(Mq * nbq), abm(Mq * nbq);
                for (uint32_t m = 0u; m < Mq; ++m) {
                    si::quantize_row_q8_1(ha.data() + m * Kq, aq.data() + m * nbq, Kq);
                    for (uint32_t b = 0u; b < nbq; ++b) abm[b * Mq + m] = aq[m * nbq + b];
                }
                for (uint32_t mc : {1u, 2u, 7u, 16u, 25u, 32u}) {
                    float got_mx[32][4]{};
                    si::vec_dot_q8_0_q8_1_mx4(abm.data(), Mq, mc, wb.data(), wb.data() + rb, wb.data() + 2u * rb, wb.data() + 3u * rb, Kq, got_mx);
                    float max_md = 0.0f;
                    for (uint32_t m0 = 0u; m0 < mc; m0 += 4u) {
                        const uint32_t sub = std::min<uint32_t>(4u, mc - m0);
                        const si::BlockQ8_1* a4[4] = {
                            aq.data() + (m0 + 0u) * nbq,
                            aq.data() + (m0 + (sub > 1u ? 1u : 0u)) * nbq,
                            aq.data() + (m0 + (sub > 2u ? 2u : 0u)) * nbq,
                            aq.data() + (m0 + (sub > 3u ? 3u : 0u)) * nbq,
                        };
                        float ref4[4][4]{};
                        si::vec_dot_q8_0_q8_1_4x4(a4, sub, wb.data(), wb.data() + rb, wb.data() + 2u * rb, wb.data() + 3u * rb, Kq, ref4);
                        for (uint32_t i = 0u; i < sub; ++i)
                            for (int j = 0; j < 4; ++j)
                                max_md = std::max(max_md, std::fabs(got_mx[m0 + i][j] - ref4[i][j]));
                    }
                    check(max_md < 1e-4f, "vec_dot_q8_0_q8_1_mx4 parity");
                }
                std::printf("  [cpu mx4 q8_0 mc=1,2,7,16,25,32] parity OK\n");

                // Direct vec_dot_q8_0_q8_1_mx4_packed vs vec_dot_q8_0_q8_1_mx4 (incl. zero row & nb=1 edge case)
                std::vector<int8_t> abm_qs(static_cast<std::size_t>(Mq) * nbq * 32u);
                std::vector<float>  abm_ds(static_cast<std::size_t>(Mq) * nbq * 2u);
                for (uint32_t b = 0u; b < nbq; ++b) {
                    for (uint32_t m = 0u; m < Mq; ++m) {
                        const auto& src = aq[m * nbq + b];
                        const std::size_t idx = static_cast<std::size_t>(b) * Mq + m;
                        std::memcpy(abm_qs.data() + idx * 32u, src.qs, 32u);
                        abm_ds[idx * 2u + 0u] = src.d;
                        abm_ds[idx * 2u + 1u] = -128.0f * src.s;
                    }
                }
                for (uint32_t k_sub : {32u, Kq}) {
                    for (uint32_t mc : {1u, 2u, 4u, 7u, 16u, 25u, 32u}) {
                        float got_pk[32][4]{}, ref_mx[32][4]{};
                        si::vec_dot_q8_0_q8_1_mx4_packed(abm_qs.data(), abm_ds.data(), Mq, mc,
                                                         wb.data(), wb.data() + rb, wb.data() + 2u * rb, wb.data() + 3u * rb,
                                                         k_sub, got_pk);
                        si::vec_dot_q8_0_q8_1_mx4(abm.data(), Mq, mc,
                                                  wb.data(), wb.data() + rb, wb.data() + 2u * rb, wb.data() + 3u * rb,
                                                  k_sub, ref_mx);
                        float max_pd = 0.0f;
                        for (uint32_t m = 0u; m < mc; ++m) {
                            for (int j = 0; j < 4; ++j) {
                                max_pd = std::max(max_pd, std::fabs(got_pk[m][j] - ref_mx[m][j]));
                                if (m == 3u) check(got_pk[m][j] == 0.0f, "vec_dot_q8_0_q8_1_mx4_packed zero row exact");
                            }
                        }
                        check(max_pd < 1e-5f, "vec_dot_q8_0_q8_1_mx4_packed parity");
                    }
                }
                std::printf("  [cpu mx4_packed q8_0 k=32/512 mc=1..32] parity OK\n");

                // End-to-end CpuDevice::op_gemm(Q8_0, M=19, N=37, beta=0/0.35) vs M=1 reference
                auto ba = *cpu->allocate(ha.size() * 4), bb = *cpu->allocate(wb.size()), bc = *cpu->allocate(hc_init.size() * 4);
                auto ba1 = *cpu->allocate(Kq * 4), bc1 = *cpu->allocate(Nq * 4);
                check(cpu->copy_to_device(*ba, 0, ha.data(), ha.size() * 4).is_ok(), "cpu mx4 a");
                check(cpu->copy_to_device(*bb, 0, wb.data(), wb.size()).is_ok(), "cpu mx4 b");
                for (float beta : {0.0f, 0.35f}) {
                    check(cpu->copy_to_device(*bc, 0, hc_init.data(), hc_init.size() * 4).is_ok(), "cpu mx4 c");
                    check(cpu->op_gemm(cpu->default_stream(), *ba, *bb, *bc,
                                       {.M = Mq, .N = Nq, .K = Kq, .trans_b = true, .alpha = 0.8f, .beta = beta, .b_dtype = si::DType::Q8_0}).is_ok(),
                          "cpu mx4 op_gemm");
                    std::vector<float> got_c(Mq * Nq), ref_c(Mq * Nq);
                    check(cpu->copy_from_device(got_c.data(), *bc, 0, got_c.size() * 4).is_ok(), "cpu mx4 read");
                    for (uint32_t m = 0u; m < Mq; ++m) {
                        check(cpu->copy_to_device(*ba1, 0, ha.data() + m * Kq, Kq * 4).is_ok(), "cpu mx4 a1");
                        check(cpu->copy_to_device(*bc1, 0, hc_init.data() + m * Nq, Nq * 4).is_ok(), "cpu mx4 c1");
                        check(cpu->op_gemm(cpu->default_stream(), *ba1, *bb, *bc1,
                                           {.M = 1u, .N = Nq, .K = Kq, .trans_b = true, .alpha = 0.8f, .beta = beta, .b_dtype = si::DType::Q8_0}).is_ok(),
                              "cpu mx4 op_gemm1");
                        check(cpu->copy_from_device(ref_c.data() + m * Nq, *bc1, 0, Nq * 4).is_ok(), "cpu mx4 r1");
                    }
                    double d2c = 0.0, r2c = 0.0;
                    for (std::size_t i = 0; i < got_c.size(); ++i) {
                        const double df = static_cast<double>(got_c[i]) - static_cast<double>(ref_c[i]);
                        d2c += df * df; r2c += static_cast<double>(ref_c[i]) * static_cast<double>(ref_c[i]);
                    }
                    const double rel_c = std::sqrt(d2c) / std::max(1e-6, std::sqrt(r2c));
                    check(rel_c < 1.5e-2, "cpu op_gemm Q8_0 M=19 mx4 parity");
                }
                std::printf("  [cpu op_gemm Q8_0 M=37 N=37 beta=0/0.35] parity OK\n");

                // Regression: vec_dot_q8_1_quant_4x4_simd parity across m_cnt=1,2,3,4 for all GGML 4x4 dtypes
                {
                    const uint32_t K4 = 512u, nb4 = K4 >> 5;
                    std::mt19937 rng4(4049u);
                    std::uniform_real_distribution<float> dist4(-1.0f, 1.0f);
                    std::vector<float> a4f(4u * K4);
                    std::vector<si::BlockQ8_1> a4q(4u * nb4);
                    for (float& v : a4f) v = dist4(rng4);
                    for (uint32_t m = 0u; m < 4u; ++m) si::quantize_row_q8_1(a4f.data() + m * K4, a4q.data() + m * nb4, K4);
                    const si::BlockQ8_1* a4_ptrs[4] = {
                        a4q.data(), a4q.data() + nb4, a4q.data() + 2u * nb4, a4q.data() + 3u * nb4
                    };
                    const si::DType dts4[] = {
                        si::DType::Q8_0, si::DType::Q4_K, si::DType::Q5_K, si::DType::Q6_K,
                        si::DType::IQ3_XXS, si::DType::IQ4_XS
                    };
                    for (si::DType dt4 : dts4) {
                        const std::size_t rb4 = si::dtype_nbytes(dt4, K4);
                        const std::vector<uint8_t> rows4 = make_valid_ggml_matrix(dt4, 4u, K4);
                        const uint8_t* r0 = rows4.data();
                        const uint8_t* r1 = r0 + rb4;
                        const uint8_t* r2 = r0 + 2u * rb4;
                        const uint8_t* r3 = r0 + 3u * rb4;
                        for (uint32_t mc : {1u, 2u, 3u, 4u}) {
                            float got[4][4]{};
                            check(si::vec_dot_q8_1_quant_4x4_simd(dt4, a4_ptrs, mc, r0, r1, r2, r3, K4, got),
                                  "4x4 dispatch succeeded");
                            float max_d = 0.0f;
                            for (uint32_t m = 0u; m < mc; ++m) {
                                float ref[4]{};
                                check(si::vec_dot_q8_1_quant_x4_simd(dt4, a4_ptrs[m], r0, r1, r2, r3, K4, ref),
                                      "x4 reference succeeded");
                                for (int j = 0; j < 4; ++j) {
                                    max_d = std::max(max_d, std::fabs(got[m][j] - ref[j]));
                                }
                            }
                            check(max_d < 1e-3f, "4x4 vs x4 exact parity across mc=1..4");
                        }
                    }
                    std::printf("  [cpu 4x4 mc=1,2,3,4 Q8_0/Q4_K/Q5_K/Q6_K/IQ3_XXS/IQ4_XS] parity OK\n");
                }
                // Regression: skewed multi-expert CPU MoE CSR + dynamic 1-expert LPT work-stealing (M=17, E=16, K=4 vs M=1)
                {
                    auto& cs = cpu->default_stream();
                    constexpr uint32_t Mm = 17u, Hm = 256u, FFm = 256u, Em = 16u, Kt = 4u;
                    std::mt19937 rngm(7331u);
                    std::uniform_real_distribution<float> distm(-0.5f, 0.5f);
                    std::vector<float> hx(Mm * Hm), hrl(Mm * Em), ho0(Mm * Hm);
                    for (auto& v : hx) v = distm(rngm);
                    for (auto& v : ho0) v = distm(rngm);
                    for (uint32_t m = 0u; m < Mm; ++m) {
                        for (uint32_t e = 0u; e < Em; ++e) {
                            hrl[m * Em + e] = (e < 2u) ? (3.0f + distm(rngm) * 0.2f) : distm(rngm);
                        }
                    }
                    auto wg = make_valid_ggml_matrix(si::DType::IQ3_XXS, Em * FFm, Hm);
                    auto wu = make_valid_ggml_matrix(si::DType::IQ4_XS,  Em * FFm, Hm);
                    auto wd = make_valid_ggml_matrix(si::DType::IQ4_XS,  Em * Hm, FFm);
                    auto bx = *cpu->allocate(hx.size() * 4);
                    auto brl = *cpu->allocate(hrl.size() * 4);
                    auto bg = *cpu->allocate(wg.size());
                    auto bu = *cpu->allocate(wu.size());
                    auto bd = *cpu->allocate(wd.size());
                    auto bo = *cpu->allocate(ho0.size() * 4);
                    check(cpu->copy_to_device(*bx, 0, hx.data(), hx.size() * 4).is_ok(), "csr moe x");
                    check(cpu->copy_to_device(*brl, 0, hrl.data(), hrl.size() * 4).is_ok(), "csr moe rl");
                    check(cpu->copy_to_device(*bg, 0, wg.data(), wg.size()).is_ok(), "csr moe g");
                    check(cpu->copy_to_device(*bu, 0, wu.data(), wu.size()).is_ok(), "csr moe u");
                    check(cpu->copy_to_device(*bd, 0, wd.data(), wd.size()).is_ok(), "csr moe d");
                    check(cpu->copy_to_device(*bo, 0, ho0.data(), ho0.size() * 4).is_ok(), "csr moe o0");
                    auto bx1 = *cpu->allocate(Hm * 4);
                    auto brl1 = *cpu->allocate(Em * 4);
                    auto bo1 = *cpu->allocate(Hm * 4);
                    for (bool acc : {false, true}) {
                        check(cpu->copy_to_device(*bo, 0, ho0.data(), ho0.size() * 4).is_ok(), "csr moe o0");
                        si::MoeFusedParams mp{.M = Mm, .H = Hm, .FF = FFm, .num_experts = Em, .top_k = Kt,
                                              .norm_topk_prob = true, .gelu = false,
                                              .gate_dtype = si::DType::IQ3_XXS, .up_dtype = si::DType::IQ4_XS,
                                              .down_dtype = si::DType::IQ4_XS, .accumulate_out = acc};
                        check(cpu->op_moe_fused_ffn(cs, *bx, *brl, *bg, *bu, *bd, *bo, mp).is_ok(), "csr moe run");
                        std::vector<float> got(Mm * Hm);
                        check(cpu->copy_from_device(got.data(), *bo, 0, got.size() * 4).is_ok(), "csr moe read");

                        si::MoeFusedParams mp1 = mp;
                        mp1.M = 1u;
                        double d2 = 0.0, r2 = 0.0;
                        std::vector<float> ref1(Hm);
                        for (uint32_t m = 0u; m < Mm; ++m) {
                            check(cpu->copy_to_device(*bx1, 0, hx.data() + m * Hm, Hm * 4).is_ok(), "csr ref x");
                            check(cpu->copy_to_device(*brl1, 0, hrl.data() + m * Em, Em * 4).is_ok(), "csr ref rl");
                            check(cpu->copy_to_device(*bo1, 0, ho0.data() + m * Hm, Hm * 4).is_ok(), "csr ref o0");
                            check(cpu->op_moe_fused_ffn(cs, *bx1, *brl1, *bg, *bu, *bd, *bo1, mp1).is_ok(), "csr ref run");
                            check(cpu->copy_from_device(ref1.data(), *bo1, 0, Hm * 4).is_ok(), "csr ref read");
                            for (uint32_t d = 0u; d < Hm; ++d) {
                                const double df = static_cast<double>(got[m * Hm + d]) - static_cast<double>(ref1[d]);
                                d2 += df * df; r2 += static_cast<double>(ref1[d]) * static_cast<double>(ref1[d]);
                            }
                        }
                        const double rel = std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
                        std::printf("  [cpu op_moe_fused_ffn CSR+LPT+LockFree M=17 E=16 K=4 acc=%d] rel_l2=%.2e\n", acc ? 1 : 0, rel);
                        check(rel < 1e-5, "cpu op_moe_fused_ffn CSR+LPT+LockFree parity");
                    }
                }
                // Persistent CPU fused op_hc_read_fused parity test (M=1..3, HC=4 fast path & HC=2 general path, prev=0/1, add_one=0/1)
                if (cpu) {
                    auto& cs = cpu->default_stream();
                    auto hc_rel = [](const std::vector<float>& a, const std::vector<float>& b) {
                        double d2 = 0.0, r2 = 0.0;
                        for (std::size_t i = 0; i < a.size(); ++i) {
                            const double df = static_cast<double>(b[i]) - static_cast<double>(a[i]);
                            d2 += df * df; r2 += static_cast<double>(a[i]) * static_cast<double>(a[i]);
                        }
                        return std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
                    };
                    struct CpuHcCase { uint32_t M, H, HC, LR; bool with_prev, add_one; };
                    for (const auto& hc : std::vector<CpuHcCase>{
                            {1u, 256u, 4u, 256u, false, false},
                            {1u, 256u, 4u, 256u, true,  true},
                            {3u, 128u, 4u, 256u, true,  false},
                            {2u, 128u, 2u, 256u, true,  true}}) {
                        const uint32_t HN = hc.HC * hc.H;
                        std::mt19937 rngh(9100u + hc.M * 17u + hc.HC * 3u + (hc.with_prev ? 1u : 0u));
                        std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
                        std::vector<float> hh(hc.M * HN), hw(HN), hpy(hc.M * hc.H), hpi(hc.M * hc.HC);
                        for (auto& v : hh) v = dist(rngh);
                        for (auto& v : hw) v = 0.8f + dist(rngh) * 0.2f;
                        for (auto& v : hpy) v = dist(rngh);
                        for (auto& v : hpi) v = 0.5f + dist(rngh) * 0.3f;
                        auto pack_q8 = [&](uint32_t rows, uint32_t cols) {
                            std::vector<float> wf(static_cast<std::size_t>(rows) * cols);
                            for (auto& v : wf) v = dist(rngh);
                            const std::size_t rb = si::dtype_nbytes(si::DType::Q8_0, cols);
                            std::vector<uint8_t> out(static_cast<std::size_t>(rows) * rb);
                            for (uint32_t r = 0u; r < rows; ++r) {
                                si::quantize_row_q8_0(wf.data() + static_cast<std::size_t>(r) * cols,
                                                      out.data() + static_cast<std::size_t>(r) * rb, cols);
                            }
                            return out;
                        };
                        auto wdi = pack_q8(hc.LR + hc.HC, HN);
                        auto wup = pack_q8(HN, hc.LR);
                        auto ch_u = *cpu->allocate(hh.size() * 4), ch_f = *cpu->allocate(hh.size() * 4);
                        auto cw = *cpu->allocate(hw.size() * 4), cpy = *cpu->allocate(hpy.size() * 4), cpi = *cpu->allocate(hpi.size() * 4);
                        auto cwdi = *cpu->allocate(wdi.size()), cwup = *cpu->allocate(wup.size());
                        auto cn = *cpu->allocate(hh.size() * 4), cli = *cpu->allocate(static_cast<std::size_t>(hc.M) * (hc.LR + hc.HC) * 4);
                        auto clo = *cpu->allocate(static_cast<std::size_t>(hc.M) * hc.LR * 4), cgate = *cpu->allocate(hh.size() * 4);
                        auto cinj_u = *cpu->allocate(static_cast<std::size_t>(hc.M) * hc.HC * 4), cx_u = *cpu->allocate(static_cast<std::size_t>(hc.M) * hc.H * 4);
                        auto cinj_f = *cpu->allocate(static_cast<std::size_t>(hc.M) * hc.HC * 4), cx_f = *cpu->allocate(static_cast<std::size_t>(hc.M) * hc.H * 4);
                        check(cpu->copy_to_device(*ch_u, 0, hh.data(), hh.size() * 4).is_ok(), "cpu hc ch_u");
                        check(cpu->copy_to_device(*ch_f, 0, hh.data(), hh.size() * 4).is_ok(), "cpu hc ch_f");
                        check(cpu->copy_to_device(*cw, 0, hw.data(), hw.size() * 4).is_ok(), "cpu hc cw");
                        check(cpu->copy_to_device(*cpy, 0, hpy.data(), hpy.size() * 4).is_ok(), "cpu hc cpy");
                        check(cpu->copy_to_device(*cpi, 0, hpi.data(), hpi.size() * 4).is_ok(), "cpu hc cpi");
                        check(cpu->copy_to_device(*cwdi, 0, wdi.data(), wdi.size()).is_ok(), "cpu hc cwdi");
                        check(cpu->copy_to_device(*cwup, 0, wup.data(), wup.size()).is_ok(), "cpu hc cwup");
                        const si::HcParams hp{.tokens = hc.M, .hidden_dim = hc.H, .hc_count = hc.HC, .low_rank = hc.LR,
                                              .eps = 1e-6f, .add_one = hc.add_one,
                                              .down_inj_dtype = si::DType::Q8_0, .up_dtype = si::DType::Q8_0};
                        if (hc.with_prev) check(cpu->op_hc_write(cs, *cpy, *cpi, *ch_u, hp).is_ok(), "cpu hc unfused write");
                        check(cpu->op_hc_norm(cs, *ch_u, *cw, *cn, hp).is_ok(), "cpu hc unfused norm");
                        check(cpu->op_gemm(cs, *cn, *cwdi, *cli, {.M = hc.M, .N = hc.LR + hc.HC, .K = HN, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok(), "cpu hc unfused dn");
                        check(cpu->op_hc_split_gate(cs, *cli, *clo, cinj_u.get(), hp).is_ok(), "cpu hc unfused split");
                        check(cpu->op_gemm(cs, *clo, *cwup, *cgate, {.M = hc.M, .N = HN, .K = hc.LR, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok(), "cpu hc unfused up");
                        check(cpu->op_hc_mix(cs, *cn, *cgate, *cx_u, hp).is_ok(), "cpu hc unfused mix");
                        check(cpu->op_hc_read_fused(cs, *ch_f, hc.with_prev ? cpy.get() : nullptr,
                                                    hc.with_prev ? cpi.get() : nullptr, *cw, *cwdi, *cwup, *cx_f, *cinj_f, hp).is_ok(),
                              "cpu op_hc_read_fused ok");
                        std::vector<float> xu(hc.M * hc.H), xf(hc.M * hc.H), iu(hc.M * hc.HC), inf(hc.M * hc.HC), hu(hh.size()), hf(hh.size());
                        check(cpu->copy_from_device(xu.data(), *cx_u, 0, xu.size() * 4).is_ok(), "cpu hc rxu");
                        check(cpu->copy_from_device(xf.data(), *cx_f, 0, xf.size() * 4).is_ok(), "cpu hc rxf");
                        check(cpu->copy_from_device(iu.data(), *cinj_u, 0, iu.size() * 4).is_ok(), "cpu hc riu");
                        check(cpu->copy_from_device(inf.data(), *cinj_f, 0, inf.size() * 4).is_ok(), "cpu hc rif");
                        check(cpu->copy_from_device(hu.data(), *ch_u, 0, hu.size() * 4).is_ok(), "cpu hc rhu");
                        check(cpu->copy_from_device(hf.data(), *ch_f, 0, hf.size() * 4).is_ok(), "cpu hc rhf");
                        const double rx = hc_rel(xu, xf), ri = hc_rel(iu, inf), rh = hc_rel(hu, hf);
                        std::printf("  [cpu op_hc_read_fused HC=%u M=%u prev=%d] x_rel=%.2e inj_rel=%.2e h_rel=%.2e\n",
                                    hc.HC, hc.M, hc.with_prev ? 1 : 0, rx, ri, rh);
                        check(rx < 1e-5 && ri < 1e-5 && rh < 1e-6, "cpu op_hc_read_fused parity");
                    }
                }
                // Persistent CUDA Hopper/Blackwell PDL dependent M=1 decode chain parity test:
                // Chains op_hc_read_fused -> op_gemm(Q8_0,F32) -> op_moe_fused_ffn(IQ3_XXS/IQ4_XS+ShExp) ->
                // op_hc_read_fused(prev) -> op_gemm(Q5_K) -> op_sigmoid_mul -> op_gemm(Q6_K) back-to-back!
                if (cuda) {
                    auto& ds = cuda->default_stream();
                    const uint32_t Hp = 256u, HCp = 4u, LRp = 256u, HNp = Hp * HCp;
                    const uint32_t FFp = 256u, Ep = 8u, Ktp = 2u;
                    std::mt19937 rngp(2026097u);
                    std::uniform_real_distribution<float> dp(-0.4f, 0.4f);
                    std::vector<float> h_init(HNp), w_norm(HNp), w_rtr(Ep * Hp), gate_v(Hp);
                    for (auto& v : h_init) v = dp(rngp);
                    for (auto& v : w_norm) v = 0.8f + dp(rngp) * 0.2f;
                    for (auto& v : w_rtr) v = dp(rngp);
                    for (auto& v : gate_v) v = dp(rngp);
                    auto w_dn = make_valid_ggml_matrix(si::DType::Q8_0, LRp + HCp, HNp);
                    auto w_up = make_valid_ggml_matrix(si::DType::Q8_0, HNp, LRp);
                    auto w_q8 = make_valid_ggml_matrix(si::DType::Q8_0, Hp, Hp);
                    auto w_q5 = make_valid_ggml_matrix(si::DType::Q5_K, Hp, Hp);
                    auto w_q6 = make_valid_ggml_matrix(si::DType::Q6_K, Hp, Hp);
                    auto eg   = make_valid_ggml_matrix(si::DType::IQ3_XXS, Ep * FFp, Hp);
                    auto eu   = make_valid_ggml_matrix(si::DType::IQ4_XS,  Ep * FFp, Hp);
                    auto ed   = make_valid_ggml_matrix(si::DType::IQ4_XS,  Ep * Hp, FFp);
                    auto shg  = make_valid_ggml_matrix(si::DType::Q8_0, FFp, Hp);
                    auto shu  = make_valid_ggml_matrix(si::DType::Q8_0, FFp, Hp);
                    auto shd  = make_valid_ggml_matrix(si::DType::Q8_0, Hp, FFp);

                    auto run_pdl_chain = [&](si::Device& dev, std::vector<float>& out_final, std::vector<float>& out_h) {
                        auto& st = dev.default_stream();
                        auto bh = *dev.allocate(HNp * 4), bwn = *dev.allocate(HNp * 4);
                        auto bwdn = *dev.allocate(w_dn.size()), bwup = *dev.allocate(w_up.size());
                        auto bwq8 = *dev.allocate(w_q8.size()), bwq5 = *dev.allocate(w_q5.size()), bwq6 = *dev.allocate(w_q6.size());
                        auto bwr = *dev.allocate(w_rtr.size() * 4), bgv = *dev.allocate(Hp * 4);
                        auto beg = *dev.allocate(eg.size()), beu = *dev.allocate(eu.size()), bed = *dev.allocate(ed.size());
                        auto bshg = *dev.allocate(shg.size()), bshu = *dev.allocate(shu.size()), bshd = *dev.allocate(shd.size());
                        auto bx = *dev.allocate(Hp * 4), binj = *dev.allocate(HCp * 4);
                        auto by1 = *dev.allocate(Hp * 4), brl = *dev.allocate(Ep * 4), bmoe = *dev.allocate(Hp * 4);
                        auto by5 = *dev.allocate(Hp * 4), by6 = *dev.allocate(Hp * 4);
                        check(dev.copy_to_device(*bh, 0, h_init.data(), HNp * 4).is_ok(), "pdl h");
                        check(dev.copy_to_device(*bwn, 0, w_norm.data(), HNp * 4).is_ok(), "pdl wn");
                        check(dev.copy_to_device(*bwdn, 0, w_dn.data(), w_dn.size()).is_ok(), "pdl wdn");
                        check(dev.copy_to_device(*bwup, 0, w_up.data(), w_up.size()).is_ok(), "pdl wup");
                        check(dev.copy_to_device(*bwq8, 0, w_q8.data(), w_q8.size()).is_ok(), "pdl wq8");
                        check(dev.copy_to_device(*bwq5, 0, w_q5.data(), w_q5.size()).is_ok(), "pdl wq5");
                        check(dev.copy_to_device(*bwq6, 0, w_q6.data(), w_q6.size()).is_ok(), "pdl wq6");
                        check(dev.copy_to_device(*bwr, 0, w_rtr.data(), w_rtr.size() * 4).is_ok(), "pdl wr");
                        check(dev.copy_to_device(*bgv, 0, gate_v.data(), Hp * 4).is_ok(), "pdl gv");
                        check(dev.copy_to_device(*beg, 0, eg.data(), eg.size()).is_ok(), "pdl eg");
                        check(dev.copy_to_device(*beu, 0, eu.data(), eu.size()).is_ok(), "pdl eu");
                        check(dev.copy_to_device(*bed, 0, ed.data(), ed.size()).is_ok(), "pdl ed");
                        check(dev.copy_to_device(*bshg, 0, shg.data(), shg.size()).is_ok(), "pdl shg");
                        check(dev.copy_to_device(*bshu, 0, shu.data(), shu.size()).is_ok(), "pdl shu");
                        check(dev.copy_to_device(*bshd, 0, shd.data(), shd.size()).is_ok(), "pdl shd");

                        si::HcParams hp{.tokens = 1u, .hidden_dim = Hp, .hc_count = HCp, .low_rank = LRp,
                                        .eps = 1e-6f, .add_one = false,
                                        .down_inj_dtype = si::DType::Q8_0, .up_dtype = si::DType::Q8_0};
                        si::MoeFusedParams mp{.M = 1u, .H = Hp, .FF = FFp, .num_experts = Ep, .top_k = Ktp,
                                              .norm_topk_prob = true, .gelu = false,
                                              .gate_dtype = si::DType::IQ3_XXS, .up_dtype = si::DType::IQ4_XS,
                                              .down_dtype = si::DType::IQ4_XS,
                                              .shexp_ff = FFp, .shexp_dtype = si::DType::Q8_0,
                                              .accumulate_out = false};
                        auto bsh_g = *dev.allocate(FFp * 4), bsh_u = *dev.allocate(FFp * 4);
                        auto bn_tmp = *dev.allocate(HNp * 4), bli_tmp = *dev.allocate((LRp + HCp) * 4);
                        auto blo_tmp = *dev.allocate(LRp * 4), bgate_tmp = *dev.allocate(HNp * 4);
                        auto run_hc = [&](const si::Buffer* py, const si::Buffer* pi, const char* tag) {
                            if (dev.info().kind == si::DeviceKind::Cpu) {
                                if (py && pi) check(dev.op_hc_write(st, *py, *pi, *bh, hp).is_ok(), tag);
                                check(dev.op_hc_norm(st, *bh, *bwn, *bn_tmp, hp).is_ok(), tag);
                                check(dev.op_gemm(st, *bn_tmp, *bwdn, *bli_tmp, {.M = 1u, .N = LRp + HCp, .K = HNp, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok(), tag);
                                check(dev.op_hc_split_gate(st, *bli_tmp, *blo_tmp, binj.get(), hp).is_ok(), tag);
                                check(dev.op_gemm(st, *blo_tmp, *bwup, *bgate_tmp, {.M = 1u, .N = HNp, .K = LRp, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok(), tag);
                                check(dev.op_hc_mix(st, *bn_tmp, *bgate_tmp, *bx, hp).is_ok(), tag);
                            } else {
                                check(dev.op_hc_read_fused(st, *bh, py, pi, *bwn, *bwdn, *bwup, *bx, *binj, hp).is_ok(), tag);
                            }
                        };
                        for (int rep = 0; rep < 3; ++rep) {
                            const si::Buffer* py = (rep == 0) ? nullptr : by6.get();
                            const si::Buffer* pi = (rep == 0) ? nullptr : binj.get();
                            run_hc(py, pi, "pdl hc1");
                            check(dev.op_gemm(st, *bx, *bwq8, *by1, {.M = 1u, .N = Hp, .K = Hp, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok(), "pdl q8");
                            check(dev.op_gemm(st, *by1, *bwr, *brl, {.M = 1u, .N = Ep, .K = Hp, .trans_b = true, .b_dtype = si::DType::F32}).is_ok(), "pdl f32");
                            if (dev.info().kind == si::DeviceKind::Cpu) {
                                si::MoeFusedParams mp_cpu = mp;
                                mp_cpu.shexp_ff = 0u;
                                check(dev.op_moe_fused_ffn(st, *by1, *brl, *beg, *beu, *bed, *bmoe, mp_cpu).is_ok(), "pdl moe cpu");
                                check(dev.op_gemm(st, *by1, *bshg, *bsh_g, {.M = 1u, .N = FFp, .K = Hp, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok(), "pdl shg");
                                check(dev.op_gemm(st, *by1, *bshu, *bsh_u, {.M = 1u, .N = FFp, .K = Hp, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok(), "pdl shu");
                                check(dev.op_silu_mul(st, *bsh_g, *bsh_u, *bsh_g, {.count = FFp, .gelu = false}).is_ok(), "pdl sha");
                                check(dev.op_gemm(st, *bsh_g, *bshd, *bmoe, {.M = 1u, .N = Hp, .K = FFp, .trans_b = true, .alpha = 1.0f, .beta = 1.0f, .b_dtype = si::DType::Q8_0}).is_ok(), "pdl shd");
                            } else {
                                check(dev.op_moe_fused_ffn(st, *by1, *brl, *beg, *beu, *bed, *bmoe, mp, bshg.get(), bshu.get(), bshd.get()).is_ok(), "pdl moe gpu");
                            }
                            run_hc(bmoe.get(), binj.get(), "pdl hc2");
                            check(dev.op_gemm(st, *bx, *bwq5, *by5, {.M = 1u, .N = Hp, .K = Hp, .trans_b = true, .b_dtype = si::DType::Q5_K}).is_ok(), "pdl q5");
                            check(dev.op_sigmoid_mul(st, *bgv, *by5, {.rows = 1u, .cols = Hp, .scalar_gate = false}).is_ok(), "pdl sig");
                            check(dev.op_gemm(st, *by5, *bwq6, *by6, {.M = 1u, .N = Hp, .K = Hp, .trans_b = true, .b_dtype = si::DType::Q6_K}).is_ok(), "pdl q6");
                        }
                        out_final.resize(Hp);
                        out_h.resize(HNp);
                        check(dev.copy_from_device(out_final.data(), *by6, 0, Hp * 4).is_ok(), "pdl read y6");
                        check(dev.copy_from_device(out_h.data(), *bh, 0, HNp * 4).is_ok(), "pdl read h");
                    };
                    (void)ds;
                    std::vector<float> cy6, ch, gy6, gh;
                    run_pdl_chain(*cpu, cy6, ch);
                    run_pdl_chain(*cuda, gy6, gh);
                    auto rel_err = [](const std::vector<float>& a, const std::vector<float>& b) {
                        double d2 = 0.0, r2 = 0.0;
                        for (std::size_t i = 0u; i < a.size(); ++i) {
                            const double df = static_cast<double>(b[i]) - static_cast<double>(a[i]);
                            d2 += df * df; r2 += static_cast<double>(a[i]) * static_cast<double>(a[i]);
                        }
                        return std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
                    };
                    const double ry = rel_err(cy6, gy6), rh = rel_err(ch, gh);
                    std::printf("  [cuda PDL M=1 dependent chain (3x HC+Q8+F32+MoE+Q5+Sig+Q6)] y_rel=%.2e h_rel=%.2e\n", ry, rh);
                    check(ry < 3e-2 && rh < 3e-2, "cuda PDL dependent chain parity");

                    // Persistent CUDA PDL M=1 dense FP8 + BF16 + norms + silu_mul dependent chain parity test:
                    // Chains op_rmsnorm -> op_gemm(FP8_E4M3) gate/up -> op_silu_mul -> op_gemm(FP8_E4M3) down ->
                    // op_postnorm_add_rmsnorm -> op_gemm(BF16) -> op_add_rmsnorm across 3 iterations!
                    {
                        const uint32_t Hf = 512u, FFf = 1024u;
                        std::vector<float> h0(Hf), wp(Hf), wn(Hf);
                        for (auto& v : h0) v = dp(rngp);
                        for (auto& v : wp) v = 0.8f + dp(rngp) * 0.2f;
                        for (auto& v : wn) v = 0.8f + dp(rngp) * 0.2f;
                        std::vector<uint8_t> wg_fp8(static_cast<std::size_t>(FFf) * Hf);
                        std::vector<uint8_t> wu_fp8(static_cast<std::size_t>(FFf) * Hf);
                        std::vector<uint8_t> wd_fp8(static_cast<std::size_t>(Hf) * FFf);
                        std::vector<uint16_t> wo_bf16(static_cast<std::size_t>(Hf) * Hf);
                        for (std::size_t i = 0; i < wg_fp8.size(); ++i) {
                            wg_fp8[i] = static_cast<uint8_t>((i * 29u + 7u) & 0x5Fu);
                            wu_fp8[i] = static_cast<uint8_t>((i * 43u + 13u) & 0x5Fu);
                        }
                        for (std::size_t i = 0; i < wd_fp8.size(); ++i) wd_fp8[i] = static_cast<uint8_t>((i * 19u + 3u) & 0x5Fu);
                        for (std::size_t i = 0; i < wo_bf16.size(); ++i) {
                            float v = dp(rngp) * 0.25f;
                            uint32_t u; std::memcpy(&u, &v, 4);
                            wo_bf16[i] = static_cast<uint16_t>(u >> 16);
                        }
                        auto run_fp8_chain = [&](si::Device& dev, std::vector<float>& out_h, std::vector<float>& out_y) {
                            auto& st = dev.default_stream();
                            auto bh = *dev.allocate(Hf * 4), bhn = *dev.allocate(Hf * 4), by = *dev.allocate(Hf * 4);
                            auto bwp = *dev.allocate(Hf * 4), bwn = *dev.allocate(Hf * 4);
                            auto bg = *dev.allocate(FFf * 4), bu = *dev.allocate(FFf * 4), ba = *dev.allocate(FFf * 4);
                            auto bd = *dev.allocate(Hf * 4), bo = *dev.allocate(Hf * 4);
                            auto bwg = *dev.allocate(wg_fp8.size()), bwu = *dev.allocate(wu_fp8.size());
                            auto bwd = *dev.allocate(wd_fp8.size()), bwo = *dev.allocate(wo_bf16.size() * 2);
                            check(dev.copy_to_device(*bh, 0, h0.data(), Hf * 4).is_ok(), "pdl fp8 h0");
                            check(dev.copy_to_device(*bwp, 0, wp.data(), Hf * 4).is_ok(), "pdl fp8 wp");
                            check(dev.copy_to_device(*bwn, 0, wn.data(), Hf * 4).is_ok(), "pdl fp8 wn");
                            check(dev.copy_to_device(*bwg, 0, wg_fp8.data(), wg_fp8.size()).is_ok(), "pdl fp8 wg");
                            check(dev.copy_to_device(*bwu, 0, wu_fp8.data(), wu_fp8.size()).is_ok(), "pdl fp8 wu");
                            check(dev.copy_to_device(*bwd, 0, wd_fp8.data(), wd_fp8.size()).is_ok(), "pdl fp8 wd");
                            check(dev.copy_to_device(*bwo, 0, wo_bf16.data(), wo_bf16.size() * 2).is_ok(), "pdl fp8 wo");
                            check(dev.op_rmsnorm(st, *bh, *bwn, *by, {.rows = 1u, .cols = Hf, .eps = 1e-6f, .add_one = true}).is_ok(), "pdl fp8 rms0");
                            for (int rep = 0; rep < 3; ++rep) {
                                check(dev.op_gemm(st, *by, *bwg, *bg, {.M = 1u, .N = FFf, .K = Hf, .trans_b = true, .alpha = 0.05f, .b_dtype = si::DType::FP8_E4M3}).is_ok(), "pdl fp8 g");
                                check(dev.op_gemm(st, *by, *bwu, *bu, {.M = 1u, .N = FFf, .K = Hf, .trans_b = true, .alpha = 0.05f, .b_dtype = si::DType::FP8_E4M3}).is_ok(), "pdl fp8 u");
                                check(dev.op_silu_mul(st, *bg, *bu, *ba, {.count = FFf, .gelu = (rep == 1)}).is_ok(), "pdl fp8 act");
                                check(dev.op_gemm(st, *ba, *bwd, *bd, {.M = 1u, .N = Hf, .K = FFf, .trans_b = true, .alpha = 0.05f, .b_dtype = si::DType::FP8_E4M3}).is_ok(), "pdl fp8 d");
                                check(dev.op_postnorm_add_rmsnorm(st, *bh, *bd, *bwp, *bwn, *bhn, *by, 1u, Hf, 1e-6f, true, 1e-6f, true).is_ok(), "pdl fp8 postnorm");
                                check(dev.op_gemm(st, *by, *bwo, *bo, {.M = 1u, .N = Hf, .K = Hf, .trans_b = true, .b_dtype = si::DType::BF16}).is_ok(), "pdl fp8 bf16");
                                check(dev.op_add_rmsnorm(st, *bhn, *bo, *bwn, *bh, *by, {.rows = 1u, .cols = Hf, .eps = 1e-6f, .add_one = false}).is_ok(), "pdl fp8 addrms");
                            }
                            out_h.resize(Hf); out_y.resize(Hf);
                            check(dev.copy_from_device(out_h.data(), *bh, 0, Hf * 4).is_ok(), "pdl fp8 rh");
                            check(dev.copy_from_device(out_y.data(), *by, 0, Hf * 4).is_ok(), "pdl fp8 ry");
                        };
                        std::vector<float> chf, cyf, ghf, gyf;
                        run_fp8_chain(*cpu, chf, cyf);
                        run_fp8_chain(*cuda, ghf, gyf);
                        const double rhf = rel_err(chf, ghf), ryf = rel_err(cyf, gyf);
                        std::printf("  [cuda PDL M=1 dense FP8+BF16+norms chain] h_rel=%.2e y_rel=%.2e\n", rhf, ryf);
                        check(rhf < 1e-4 && ryf < 1e-4, "cuda PDL FP8+BF16+norms chain parity");
                    }
                    // Persistent CUDA PDL M=1 Gated-Attention + GDN cooperative chain parity test:
                    // Exercises op_q_gate_split -> op_qk_norm_rope_kv_store -> op_attention(GQA) -> op_sigmoid_mul -> op_gemm(Q8_0)
                    // and op_gemm(Q8_0/F32) -> op_gdn_step(M=1 coop PDL) -> op_gemm(Q8_0) back-to-back!
                    {
                        const uint32_t NH = 4u, NKV = 2u, HD = 128u, Qdim = NH * HD, KVdim = NKV * HD, KVmax = 16u;
                        const uint32_t nkh = 2u, nvh = 4u, hkd = 128u, hvd = 128u, cdim = nkh * hkd * 2u + nvh * hvd;
                        const uint32_t vdim = nvh * hvd, qkvz_c = cdim + vdim, ba_c = 2u * nvh, ck = 4u;
                        std::mt19937 rnga(2026100u);
                        std::uniform_real_distribution<float> da(-0.35f, 0.35f);
                        std::vector<float> qg0(2u * Qdim), k0(KVdim), v0(KVdim), qw(HD), kw(HD);
                        std::vector<float> x_gdn(vdim), cw(cdim * ck), alog(nvh), dtb(nvh), nw(hvd);
                        for (auto& v : qg0) v = da(rnga);
                        for (auto& v : k0)  v = da(rnga);
                        for (auto& v : v0)  v = da(rnga);
                        for (auto& v : qw)  v = 0.8f + da(rnga) * 0.2f;
                        for (auto& v : kw)  v = 0.8f + da(rnga) * 0.2f;
                        for (auto& v : x_gdn) v = da(rnga);
                        for (auto& v : cw)    v = da(rnga) * 0.5f;
                        for (auto& v : alog)  v = -1.5f + da(rnga);
                        for (auto& v : dtb)   v = da(rnga);
                        for (auto& v : nw)    v = 0.8f + da(rnga) * 0.2f;
                        auto pack_q8m = [&](uint32_t R, uint32_t C) {
                            std::vector<float> wf(static_cast<std::size_t>(R) * C);
                            for (auto& v : wf) v = da(rnga);
                            const std::size_t rb = si::dtype_nbytes(si::DType::Q8_0, C);
                            std::vector<uint8_t> out(static_cast<std::size_t>(R) * rb);
                            for (uint32_t r = 0u; r < R; ++r) {
                                si::quantize_row_q8_0(wf.data() + static_cast<std::size_t>(r) * C,
                                                      out.data() + static_cast<std::size_t>(r) * rb, C);
                            }
                            return out;
                        };
                        auto wo_q8   = pack_q8m(Qdim, Qdim);
                        auto qkvz_q8 = pack_q8m(qkvz_c, vdim);
                        auto gdn_o_q8 = pack_q8m(vdim, vdim);
                        std::vector<float> ba_f32(static_cast<std::size_t>(ba_c) * vdim);
                        for (auto& v : ba_f32) v = da(rnga);

                        auto run_ag_chain = [&](si::Device& dev, std::vector<float>& out_a, std::vector<float>& out_g) {
                            auto& st = dev.default_stream();
                            auto bqg = *dev.allocate(qg0.size() * 4), bq = *dev.allocate(Qdim * 4), bg = *dev.allocate(Qdim * 4);
                            auto bk = *dev.allocate(KVdim * 4), bv = *dev.allocate(KVdim * 4);
                            auto bqw = *dev.allocate(HD * 4), bkw = *dev.allocate(HD * 4);
                            auto bkc = *dev.allocate(static_cast<std::size_t>(KVmax) * KVdim * 4);
                            auto bvc = *dev.allocate(static_cast<std::size_t>(KVmax) * KVdim * 4);
                            auto bao = *dev.allocate(Qdim * 4), bwo = *dev.allocate(wo_q8.size()), bya = *dev.allocate(Qdim * 4);
                            auto bxg = *dev.allocate(vdim * 4), bqkvz = *dev.allocate(qkvz_c * 4), bba = *dev.allocate(ba_c * 4);
                            auto bwqkvz = *dev.allocate(qkvz_q8.size()), bwba = *dev.allocate(ba_f32.size() * 4);
                            auto bcw = *dev.allocate(cw.size() * 4), balog = *dev.allocate(alog.size() * 4);
                            auto bdtb = *dev.allocate(dtb.size() * 4), bnw = *dev.allocate(nw.size() * 4);
                            std::vector<float> z_conv(static_cast<std::size_t>(cdim) * (ck - 1u), 0.0f);
                            std::vector<float> z_ssm(static_cast<std::size_t>(nvh) * hvd * hkd, 0.0f);
                            auto bcs = *dev.allocate(z_conv.size() * 4), bss = *dev.allocate(z_ssm.size() * 4);
                            auto bgo = *dev.allocate(vdim * 4), bwgo = *dev.allocate(gdn_o_q8.size()), byg = *dev.allocate(vdim * 4);
                            check(dev.copy_to_device(*bqg, 0, qg0.data(), qg0.size() * 4).is_ok(), "pdl ag qg");
                            check(dev.copy_to_device(*bk, 0, k0.data(), bk->size_bytes()).is_ok(), "pdl ag k");
                            check(dev.copy_to_device(*bv, 0, v0.data(), bv->size_bytes()).is_ok(), "pdl ag v");
                            check(dev.copy_to_device(*bqw, 0, qw.data(), bqw->size_bytes()).is_ok(), "pdl ag qw");
                            check(dev.copy_to_device(*bkw, 0, kw.data(), bkw->size_bytes()).is_ok(), "pdl ag kw");
                            check(dev.copy_to_device(*bwo, 0, wo_q8.data(), wo_q8.size()).is_ok(), "pdl ag wo");
                            check(dev.copy_to_device(*bxg, 0, x_gdn.data(), bxg->size_bytes()).is_ok(), "pdl ag xg");
                            check(dev.copy_to_device(*bwqkvz, 0, qkvz_q8.data(), qkvz_q8.size()).is_ok(), "pdl ag wqkvz");
                            check(dev.copy_to_device(*bwba, 0, ba_f32.data(), ba_f32.size() * 4).is_ok(), "pdl ag wba");
                            check(dev.copy_to_device(*bcw, 0, cw.data(), bcw->size_bytes()).is_ok(), "pdl ag cw");
                            check(dev.copy_to_device(*balog, 0, alog.data(), balog->size_bytes()).is_ok(), "pdl ag alog");
                            check(dev.copy_to_device(*bdtb, 0, dtb.data(), bdtb->size_bytes()).is_ok(), "pdl ag dtb");
                            check(dev.copy_to_device(*bnw, 0, nw.data(), bnw->size_bytes()).is_ok(), "pdl ag nw");
                            check(dev.copy_to_device(*bcs, 0, z_conv.data(), bcs->size_bytes()).is_ok(), "pdl ag cs");
                            check(dev.copy_to_device(*bss, 0, z_ssm.data(), bss->size_bytes()).is_ok(), "pdl ag ss");
                            check(dev.copy_to_device(*bwgo, 0, gdn_o_q8.data(), gdn_o_q8.size()).is_ok(), "pdl ag wgo");
                            for (uint32_t pos = 0u; pos < 3u; ++pos) {
                                check(dev.op_q_gate_split(st, *bqg, *bq, *bg, {.tokens = 1u, .n_heads = NH, .head_dim = HD}).is_ok(), "pdl ag split");
                                si::QkNormRopeParams qrp{.tokens = 1u, .n_q_heads = NH, .n_kv_heads = NKV, .head_dim = HD,
                                                         .pos_offset = pos, .theta = 10000.0f, .eps = 1e-6f, .neox_style = true};
                                if (!dev.op_qk_norm_rope_kv_store(st, *bq, *bk, *bv, bqw.get(), bkw.get(), *bkc, *bvc, qrp, si::KVDType::F32).is_ok()) {
                                    auto bkt = *dev.allocate(KVdim * 4);
                                    check(dev.copy_buffer(st, *bk, 0, *bkt, 0, KVdim * 4).is_ok(), "pdl ag kt");
                                    check(dev.op_qk_norm_rope(st, *bq, *bkt, bqw.get(), bkw.get(), qrp).is_ok(), "pdl ag qkr");
                                    check(dev.op_kv_store(st, *bkt, *bv, *bkc, *bvc,
                                                          {.seq_q = 1u, .n_kv_heads = NKV, .head_dim = HD, .dst_pos_offset = pos, .kv_dtype = si::KVDType::F32}).is_ok(), "pdl ag kvs");
                                }
                                check(dev.op_attention(st, *bq, *bkc, *bvc, *bao,
                                                       {.seq_q = 1u, .seq_kv = pos + 1u, .n_heads = NH, .n_kv_heads = NKV,
                                                        .head_dim = HD, .pos_offset = pos, .causal = true, .kv_dtype = si::KVDType::F32}).is_ok(), "pdl ag attn");
                                check(dev.op_sigmoid_mul(st, *bg, *bao, {.rows = 1u, .cols = Qdim}).is_ok(), "pdl ag sig");
                                check(dev.op_gemm(st, *bao, *bwo, *bya, {.M = 1u, .N = Qdim, .K = Qdim, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok(), "pdl ag wo");
                                check(dev.op_gemm(st, *bxg, *bwqkvz, *bqkvz, {.M = 1u, .N = qkvz_c, .K = vdim, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok(), "pdl ag qkvz");
                                check(dev.op_gemm(st, *bxg, *bwba, *bba, {.M = 1u, .N = ba_c, .K = vdim, .trans_b = true, .b_dtype = si::DType::F32}).is_ok(), "pdl ag ba");
                                si::GdnGpuParams gp{.seq_len = 1u, .conv_dim = cdim, .conv_kernel = ck,
                                                    .n_k_heads = nkh, .n_v_heads = nvh, .head_k_dim = hkd, .head_v_dim = hvd,
                                                    .qkvz_stride = qkvz_c, .ba_stride = ba_c, .norm_eps = 1e-6f};
                                check(dev.op_gdn_step(st, *bqkvz, nullptr, *bba, nullptr, *bcw, balog.get(), bdtb.get(),
                                                      bnw.get(), *bcs, *bss, *bgo, gp).is_ok(), "pdl ag gdn");
                                check(dev.op_gemm(st, *bgo, *bwgo, *byg, {.M = 1u, .N = vdim, .K = vdim, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok(), "pdl ag gdn_out");
                                check(dev.copy_buffer(st, *byg, 0, *bxg, 0, vdim * 4).is_ok(), "pdl ag fb");
                            }
                            out_a.resize(Qdim); out_g.resize(vdim);
                            check(dev.copy_from_device(out_a.data(), *bya, 0, Qdim * 4).is_ok(), "pdl ag ra");
                            check(dev.copy_from_device(out_g.data(), *byg, 0, vdim * 4).is_ok(), "pdl ag rg");
                        };
                        std::vector<float> ca, cg, ga, gg;
                        run_ag_chain(*cpu, ca, cg);
                        run_ag_chain(*cuda, ga, gg);
                        const double ra = rel_err(ca, ga), rg = rel_err(cg, gg);
                        std::printf("  [cuda PDL M=1 Gated-Attn+GDN-coop chain] attn_rel=%.2e gdn_rel=%.2e\n", ra, rg);
                        check(ra < 1e-3 && rg < 1e-3, "cuda PDL Gated-Attn+GDN-coop chain parity");
                    }
                }
            }
        }
    }

    // Verify branchless x4 (including zero-scale activation blocks) + 256-bit vpshufb MXFP4/IQ4_XS/IQ3_XXS parity.
    {
        const uint32_t K = 512u;
        const uint32_t nb = K / 32u;
        std::mt19937 rng_z(11301u);
        std::uniform_real_distribution<float> dist_z(-0.8f, 0.8f);
        std::vector<float> a_f32(K), a_zero(K, 0.0f);
        for (uint32_t i = 0; i < K; ++i) a_f32[i] = (i >= 64u && i < 128u) ? 0.0f : dist_z(rng_z);
        std::vector<si::BlockQ8_1> aq(nb), aq_zero(nb);
        si::quantize_row_q8_1(a_f32.data(), aq.data(), K);
        si::quantize_row_q8_1(a_zero.data(), aq_zero.data(), K);

        std::vector<float> wf(4u * K);
        for (float& v : wf) v = dist_z(rng_z);

        for (si::DType dt : {si::DType::IQ3_XXS, si::DType::IQ4_XS, si::DType::MXFP4}) {
            const std::size_t rb = si::dtype_nbytes(dt, K);
            std::vector<uint8_t> wb;
            if (dt == si::DType::MXFP4) {
                wb.resize(4u * rb);
                for (uint32_t r = 0; r < 4u; ++r) si::quantize_row_mxfp4(wf.data() + r * K, wb.data() + r * rb, K);
            } else {
                wb = make_valid_ggml_matrix(dt, 4u, K);
            }
            const void* r0 = wb.data();
            const void* r1 = wb.data() + rb;
            const void* r2 = wb.data() + 2u * rb;
            const void* r3 = wb.data() + 3u * rb;

            // x4 vs 1r with partial-zero activation + all-zero activation
            float o4[4]{}, oz[4]{};
            check(si::vec_dot_q8_1_quant_x4_simd(dt, aq.data(), r0, r1, r2, r3, K, o4), "x4 simd");
            check(si::vec_dot_q8_1_quant_x4_simd(dt, aq_zero.data(), r0, r1, r2, r3, K, oz), "x4 simd zero");
            for (uint32_t r = 0; r < 4u; ++r) {
                float ref = 0.0f;
                check(si::vec_dot_q8_1_quant_simd(dt, aq.data(), wb.data() + r * rb, K, ref), "1r simd");
                check(std::fabs(o4[r] - ref) <= 1e-4f * std::max(1.0f, std::fabs(ref)), "x4 vs 1r parity");
                check(oz[r] == 0.0f, "x4 zero activation exact zero");
            }
            // 4x4 (mc=1..4) with mixed normal + zero token rows
            const si::BlockQ8_1* a_rows[4] = {aq.data(), aq_zero.data(), aq.data(), aq_zero.data()};
            for (uint32_t mc = 1u; mc <= 4u; ++mc) {
                float o44[4][4]{};
                check(si::vec_dot_q8_1_quant_4x4_simd(dt, a_rows, mc, r0, r1, r2, r3, K, o44), "4x4 simd");
                for (uint32_t m = 0; m < mc; ++m) {
                    const float* exp_row = (m & 1u) ? oz : o4;
                    for (uint32_t r = 0; r < 4u; ++r) {
                        check(std::fabs(o44[m][r] - exp_row[r]) <= 1e-4f * std::max(1.0f, std::fabs(exp_row[r])),
                              "4x4 vs x4 parity with zero row");
                    }
                }
            }
        }
        std::printf("  [cpu x4+4x4 zero-block IQ3_XXS/IQ4_XS/MXFP4] parity OK\n");
    }

    // Regression: BlockQ8_1 float-bias cancellation, extreme scales, and odd-nb tails
    // across Q8_0 (x4/4x4/mx4), Q4_0 (x4), MXFP4 (x4/4x4), and IQ4_XS (x4/4x4) vs 1-row int32-bias reference.
    {
        auto check_fb_dtype = [&](si::DType dt, uint32_t K, bool has_4x4, bool has_mx4) {
            const uint32_t nb = K >> 5;
            std::vector<float> a_rows_f(4u * K, 0.0f);
            // Row 0: all +1.0 (max positive sum_q0+sum_q1 = +4064 per block -> max bias cancellation)
            std::fill(a_rows_f.begin(), a_rows_f.begin() + K, 1.0f);
            // Row 1: all -1.0 (max negative sum_q0+sum_q1 = -4064 per block)
            std::fill(a_rows_f.begin() + K, a_rows_f.begin() + 2u * K, -1.0f);
            // Row 2: extreme per-block scales (1e-4, 0.0, 1e3)
            for (uint32_t b = 0u; b < nb; ++b) {
                const float sc = (b % 3u == 1u) ? 0.0f : ((b & 1u) ? 1e-4f : 1e3f);
                for (uint32_t i = 0u; i < 32u; ++i) {
                    a_rows_f[2u * K + b * 32u + i] = sc * ((i & 1u) ? 0.75f : 1.0f);
                }
            }
            // Row 3: varied signed activations
            for (uint32_t i = 0u; i < K; ++i) {
                a_rows_f[3u * K + i] = std::sin(static_cast<float>(i) * 0.137f) * 3.5f;
            }
            std::vector<si::BlockQ8_1> aq(4u * nb);
            for (uint32_t m = 0u; m < 4u; ++m) {
                si::quantize_row_q8_1(a_rows_f.data() + m * K, aq.data() + m * nb, K);
            }
            std::vector<uint8_t> wb = make_valid_ggml_matrix(dt, 4u, K);
            const std::size_t rb = si::dtype_nbytes(dt, K);
            if (dt == si::DType::Q8_0) {
                // Zero out qs of row 0 while keeping non-zero fp16 scale: exact cancellation test
                auto* b0 = reinterpret_cast<si::BlockQ8_0*>(wb.data());
                for (uint32_t b = 0u; b < nb; ++b) {
                    b0[b].d = 0x3C00u; // 1.0 in fp16
                    std::memset(b0[b].qs, 0, sizeof(b0[b].qs));
                }
            }
            const void* r0 = wb.data();
            const void* r1 = wb.data() + rb;
            const void* r2 = wb.data() + 2u * rb;
            const void* r3 = wb.data() + 3u * rb;

            // Float-bias cancellation rounds at ~0.5 ULP of the per-block bias term (bias * |aq.s|).
            const float bias_mag = (dt == si::DType::Q4_0) ? 8.0f : (dt == si::DType::MXFP4 ? 12.0f : 128.0f);
            float row_bias_scale[4]{};
            for (uint32_t m = 0u; m < 4u; ++m) {
                float sum_s = 0.0f;
                for (uint32_t b = 0u; b < nb; ++b) sum_s += std::fabs(aq[m * nb + b].s);
                row_bias_scale[m] = bias_mag * sum_s;
            }
            auto row_tol = [&](uint32_t m, float ref) {
                // 2e-6 * bias_scale covers ~16 ULPs of float32 bias cancellation across K blocks
                return std::max(1e-4f * std::max(1.0f, std::fabs(ref)), 2e-6f * row_bias_scale[m]);
            };

            float ref_all[4][4]{};
            float x4_all[4][4]{};
            for (uint32_t m = 0u; m < 4u; ++m) {
                float o4[4]{};
                check(si::vec_dot_q8_1_quant_x4_simd(dt, aq.data() + m * nb, r0, r1, r2, r3, K, o4), "fb x4");
                for (uint32_t r = 0u; r < 4u; ++r) {
                    float ref = 0.0f;
                    check(si::vec_dot_q8_1_quant_simd(dt, aq.data() + m * nb, wb.data() + r * rb, K, ref), "fb 1r");
                    ref_all[m][r] = ref;
                    x4_all[m][r] = o4[r];
                    check(std::fabs(o4[r] - ref) <= row_tol(m, ref), "fb x4 vs 1r parity");
                }
                if (dt == si::DType::Q8_0) {
                    // Zero-weight row: residual must stay within float32 bias-cancellation ULP bound
                    check(std::fabs(o4[0]) <= 2e-6f * row_bias_scale[m], "fb Q8_0 zero-weight cancellation");
                }
            }
            if (has_4x4) {
                const si::BlockQ8_1* a_ptrs[4] = {
                    aq.data(), aq.data() + nb, aq.data() + 2u * nb, aq.data() + 3u * nb
                };
                for (uint32_t mc : {1u, 2u, 3u, 4u}) {
                    float o44[4][4]{};
                    check(si::vec_dot_q8_1_quant_4x4_simd(dt, a_ptrs, mc, r0, r1, r2, r3, K, o44), "fb 4x4");
                    for (uint32_t m = 0u; m < mc; ++m) {
                        for (uint32_t r = 0u; r < 4u; ++r) {
                            check(std::fabs(o44[m][r] - ref_all[m][r]) <= row_tol(m, ref_all[m][r]), "fb 4x4 vs 1r parity");
                            // 4x4 and x4 share identical float-bias cancellation and must agree tightly
                            check(std::fabs(o44[m][r] - x4_all[m][r]) <= 1e-5f * std::max(1.0f, std::fabs(x4_all[m][r])),
                                  "fb 4x4 vs x4 tight parity");
                        }
                    }
                }
            }
            if (has_mx4) {
                std::vector<si::BlockQ8_1> abm(4u * nb);
                for (uint32_t m = 0u; m < 4u; ++m)
                    for (uint32_t b = 0u; b < nb; ++b)
                        abm[b * 4u + m] = aq[m * nb + b];
                float omx[4][4]{};
                si::vec_dot_q8_0_q8_1_mx4(abm.data(), 4u, 4u, r0, r1, r2, r3, K, omx);
                for (uint32_t m = 0u; m < 4u; ++m) {
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        check(std::fabs(omx[m][r] - ref_all[m][r]) <= row_tol(m, ref_all[m][r]), "fb mx4 vs 1r parity");
                        check(std::fabs(omx[m][r] - x4_all[m][r]) <= 1e-5f * std::max(1.0f, std::fabs(x4_all[m][r])),
                              "fb mx4 vs x4 tight parity");
                    }
                }
            }
        };
        // Odd nb=5 (K=160) exercises 2-block unrolled AVX-512-VNNI tail paths too
        check_fb_dtype(si::DType::Q8_0,   160u, true,  true);
        check_fb_dtype(si::DType::Q4_0,   160u, false, false);
        check_fb_dtype(si::DType::MXFP4,  160u, true,  false);
        check_fb_dtype(si::DType::IQ4_XS, 512u, true,  false);
        std::printf("  [cpu float-bias Q8_0/Q4_0/MXFP4/IQ4_XS edge+tail] parity OK\n");
    }

    // Regression: unified 16-token mx4 Q8_1 x quant micro-kernels (IQ3_XXS, IQ4_XS, MXFP4, plus 4x4 fallback Q8_0)
    // across mc = 1, 2, 3, 4, 5, 7, 8, 12, 16 (incl. zero token row) vs exact x4 reference.
    {
        const uint32_t K = 512u, nb = K >> 5;
        std::mt19937 rng_m(11801u);
        std::uniform_real_distribution<float> dist_m(-1.2f, 1.2f);
        std::vector<float> af(16u * K);
        for (float& v : af) v = dist_m(rng_m);
        std::fill(af.begin() + 5u * K, af.begin() + 6u * K, 0.0f); // zero token row inside mx4 tile
        // Token 1: block 0 (first 256 elems) zero, block 1 non-zero -> exercises blk==0/b==0 direct-init edge case
        std::fill(af.begin() + 1u * K, af.begin() + 1u * K + 256u, 0.0f);
        // Token 2: first 32-elem sub-block (u==0) zero, remaining sub-blocks non-zero -> exercises u==0 direct-init
        std::fill(af.begin() + 2u * K, af.begin() + 2u * K + 32u, 0.0f);
        std::vector<si::BlockQ8_1> aq(16u * nb);
        const si::BlockQ8_1* ptrs[16];
        for (uint32_t m = 0u; m < 16u; ++m) {
            si::quantize_row_q8_1(af.data() + m * K, aq.data() + m * nb, K);
            ptrs[m] = aq.data() + m * nb;
        }
        check(si::q8_1_mx4_max_m(si::DType::IQ3_XXS, K) == 16u, "q8_1_mx4_max_m IQ3_XXS == 16");
        check(si::q8_1_mx4_max_m(si::DType::IQ4_XS,  K) == 16u, "q8_1_mx4_max_m IQ4_XS == 16");
        check(si::q8_1_mx4_max_m(si::DType::MXFP4,   K) == 16u, "q8_1_mx4_max_m MXFP4 == 16");
        check(si::q8_1_mx4_max_m(si::DType::Q8_0,    K) == 4u,  "q8_1_mx4_max_m Q8_0 == 4");
        for (si::DType dt : {si::DType::IQ3_XXS, si::DType::IQ4_XS, si::DType::MXFP4, si::DType::Q8_0}) {
            const std::size_t rb = si::dtype_nbytes(dt, K);
            std::vector<uint8_t> wb;
            if (dt == si::DType::MXFP4) {
                std::vector<float> wf(4u * K);
                for (float& v : wf) v = dist_m(rng_m);
                wb.resize(4u * rb);
                for (uint32_t r = 0u; r < 4u; ++r) si::quantize_row_mxfp4(wf.data() + r * K, wb.data() + r * rb, K);
            } else {
                wb = make_valid_ggml_matrix(dt, 4u, K);
            }
            const void* r0 = wb.data();
            const void* r1 = wb.data() + rb;
            const void* r2 = wb.data() + 2u * rb;
            const void* r3 = wb.data() + 3u * rb;
            float ref[16][4]{};
            for (uint32_t m = 0u; m < 16u; ++m) {
                if (dt == si::DType::MXFP4) {
                    si::vec_dot_mxfp4_q8_1_x4(ptrs[m], r0, r1, r2, r3, K, ref[m]);
                } else {
                    check(si::vec_dot_q8_1_quant_x4_simd(dt, ptrs[m], r0, r1, r2, r3, K, ref[m]), "mx4 ref x4");
                }
            }
            for (uint32_t mc : {1u, 2u, 3u, 4u, 5u, 7u, 8u, 12u, 16u}) {
                float got[16][4]{};
                check(si::vec_dot_q8_1_quant_mx4_simd(dt, ptrs, mc, r0, r1, r2, r3, K, got), "mx4 simd");
                for (uint32_t m = 0u; m < mc; ++m) {
                    for (int r = 0; r < 4; ++r) {
                        const float tol = 1e-4f * std::max(1.0f, std::fabs(ref[m][r]));
                        check(std::fabs(got[m][r] - ref[m][r]) <= tol, "mx4 vs x4 parity across mc=1..16");
                    }
                    if (m == 5u) {
                        for (int r = 0; r < 4; ++r) check(got[m][r] == 0.0f, "mx4 zero token exact zero");
                    }
                }
            }
        }
        // Also exercise block-major vec_dot_q8_0_q8_1_mx4 across mc = 1..32 with zero block-0 token rows.
        {
            const std::size_t rb = si::dtype_nbytes(si::DType::Q8_0, K);
            std::vector<uint8_t> wb = make_valid_ggml_matrix(si::DType::Q8_0, 4u, K);
            std::vector<float> af32(32u * K);
            for (float& v : af32) v = dist_m(rng_m);
            std::fill(af32.begin() + 0u * K, af32.begin() + 0u * K + 32u, 0.0f); // b==0 zero on token 0
            std::fill(af32.begin() + 7u * K, af32.begin() + 8u * K, 0.0f);       // full zero row
            std::vector<si::BlockQ8_1> aq32(32u * nb), abm(32u * nb);
            for (uint32_t m = 0u; m < 32u; ++m) {
                si::quantize_row_q8_1(af32.data() + m * K, aq32.data() + m * nb, K);
                for (uint32_t b = 0u; b < nb; ++b) abm[b * 32u + m] = aq32[m * nb + b];
            }
            float ref32[32][4]{};
            for (uint32_t m = 0u; m < 32u; ++m) {
                check(si::vec_dot_q8_1_quant_x4_simd(si::DType::Q8_0, aq32.data() + m * nb,
                                                     wb.data(), wb.data() + rb, wb.data() + 2u * rb, wb.data() + 3u * rb,
                                                     K, ref32[m]), "q8 mx4 ref");
            }
            for (uint32_t mc : {1u, 2u, 3u, 4u, 8u, 15u, 16u, 32u}) {
                float got32[32][4]{};
                si::vec_dot_q8_0_q8_1_mx4(abm.data(), 32u, mc,
                                          wb.data(), wb.data() + rb, wb.data() + 2u * rb, wb.data() + 3u * rb,
                                          K, got32);
                for (uint32_t m = 0u; m < mc; ++m) {
                    for (int r = 0; r < 4; ++r) {
                        const float tol = 1e-4f * std::max(1.0f, std::fabs(ref32[m][r]));
                        check(std::fabs(got32[m][r] - ref32[m][r]) <= tol, "q8_0 mx4 mc=1..32 parity");
                    }
                    if (m == 7u) {
                        for (int r = 0; r < 4; ++r) check(got32[m][r] == 0.0f, "q8_0 mx4 zero row exact zero");
                    }
                }
            }
        }
        std::printf("  [cpu mx4 mc=1..32 IQ3_XXS/IQ4_XS/MXFP4/Q8_0] parity OK\n");
    }

    // Verify Vulkan grouped & M=1 DP4A MoE for IQ2_XXS / IQ2_XS / IQ2_S vs CPU op_moe_fused_ffn
    if (cpu && vk) {
        struct VkIq2Case { si::DType gdt, udt, ddt; const char* tag; };
        const VkIq2Case kCases[] = {
            { si::DType::IQ2_XXS, si::DType::IQ2_XXS, si::DType::IQ2_XXS, "iq2_xxs" },
            { si::DType::IQ2_XS,  si::DType::IQ2_XS,  si::DType::IQ2_S,   "iq2_xs/iq2_s" },
        };
        const uint32_t E = 8u, H = 256u, FF = 256u, TK = 2u;
        for (const auto& c : kCases) {
            auto wg = make_valid_ggml_matrix(c.gdt, E * FF, H);
            auto wu = make_valid_ggml_matrix(c.udt, E * FF, H);
            auto wd = make_valid_ggml_matrix(c.ddt, E * H, FF);
            for (uint32_t M : {1u, 6u}) {
                std::vector<float> hx(M * H), hrl(M * E), href(M * H, 0.0f), hgot(M * H, 0.0f);
                for (uint32_t i = 0u; i < M * H; ++i) hx[i] = std::sin(static_cast<float>(i) * 0.071f) * 0.8f;
                for (uint32_t i = 0u; i < M * E; ++i) hrl[i] = std::cos(static_cast<float>(i) * 0.37f);
                auto cx = *cpu->allocate(hx.size() * sizeof(float));
                auto crl = *cpu->allocate(hrl.size() * sizeof(float));
                auto cg = *cpu->allocate(wg.size()); auto cu = *cpu->allocate(wu.size()); auto cd = *cpu->allocate(wd.size());
                auto co = *cpu->allocate(href.size() * sizeof(float));
                check(cpu->copy_to_device(*cx, 0, hx.data(), hx.size() * sizeof(float)).is_ok(), "vk iq2 cpu cx");
                check(cpu->copy_to_device(*crl, 0, hrl.data(), hrl.size() * sizeof(float)).is_ok(), "vk iq2 cpu crl");
                check(cpu->copy_to_device(*cg, 0, wg.data(), wg.size()).is_ok(), "vk iq2 cpu cg");
                check(cpu->copy_to_device(*cu, 0, wu.data(), wu.size()).is_ok(), "vk iq2 cpu cu");
                check(cpu->copy_to_device(*cd, 0, wd.data(), wd.size()).is_ok(), "vk iq2 cpu cd");
                si::MoeFusedParams mp{};
                mp.M = M; mp.H = H; mp.FF = FF; mp.num_experts = E; mp.top_k = TK;
                mp.gate_dtype = c.gdt; mp.up_dtype = c.udt; mp.down_dtype = c.ddt;
                mp.norm_topk_prob = true;
                check(cpu->op_moe_fused_ffn(cpu->default_stream(), *cx, *crl, *cg, *cu, *cd, *co, mp).is_ok(), "vk iq2 cpu ref");
                check(cpu->copy_from_device(href.data(), *co, 0, href.size() * sizeof(float)).is_ok(), "vk iq2 cpu d2h");

                auto vx = *vk->allocate(hx.size() * sizeof(float));
                auto vrl = *vk->allocate(hrl.size() * sizeof(float));
                auto vg = *vk->allocate(wg.size()); auto vu = *vk->allocate(wu.size()); auto vd = *vk->allocate(wd.size());
                auto vo = *vk->allocate(hgot.size() * sizeof(float));
                check(vk->copy_to_device(*vx, 0, hx.data(), hx.size() * sizeof(float)).is_ok(), "vk iq2 vx");
                check(vk->copy_to_device(*vrl, 0, hrl.data(), hrl.size() * sizeof(float)).is_ok(), "vk iq2 vrl");
                check(vk->copy_to_device(*vg, 0, wg.data(), wg.size()).is_ok(), "vk iq2 vg");
                check(vk->copy_to_device(*vu, 0, wu.data(), wu.size()).is_ok(), "vk iq2 vu");
                check(vk->copy_to_device(*vd, 0, wd.data(), wd.size()).is_ok(), "vk iq2 vd");
                auto st = vk->op_moe_fused_ffn(vk->default_stream(), *vx, *vrl, *vg, *vu, *vd, *vo, mp);
                if (st.is_ok()) {
                    check(vk->synchronize().is_ok(), "vk iq2 sync");
                    check(vk->copy_from_device(hgot.data(), *vo, 0, hgot.size() * sizeof(float)).is_ok(), "vk iq2 d2h");
                    double err2 = 0.0, ref2 = 0.0;
                    for (std::size_t i = 0; i < href.size(); ++i) {
                        const double d = static_cast<double>(hgot[i]) - static_cast<double>(href[i]);
                        err2 += d * d;
                        ref2 += static_cast<double>(href[i]) * static_cast<double>(href[i]);
                    }
                    const double rel = std::sqrt(err2 / std::max(ref2, 1e-12));
                    std::printf("  [vulkan:0 op_moe_fused_ffn %s M=%u] rel_l2=%.3e\n", c.tag, M, rel);
                    check(rel < 2e-2, "vk iq2 op_moe_fused_ffn parity vs cpu");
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
