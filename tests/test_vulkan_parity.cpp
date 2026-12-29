#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "comm/transfer.h"
#include "hal/registry.h"
#include "smoothinfer/quant.h"

#define SI_CHECK(cond)                                                              \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::cerr << "FAIL at " << __FILE__ << ":" << __LINE__ << ": " #cond    \
                      << "\n";                                                      \
            return 1;                                                               \
        }                                                                           \
    } while (0)

namespace {

std::vector<float> make_random(std::size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

bool parity_ok(const std::vector<float>& vk_out, const std::vector<float>& cpu_out,
               float tol, const char* op_name) {
    if (vk_out.size() != cpu_out.size()) return false;
    float max_diff = 0.0f;
    std::size_t worst = 0;
    for (std::size_t i = 0; i < vk_out.size(); ++i) {
        const float d = std::fabs(vk_out[i] - cpu_out[i]);
        if (d > max_diff) {
            max_diff = d;
            worst = i;
        }
    }
    if (max_diff > tol || std::isnan(max_diff)) {
        std::cerr << "PARITY FAIL [" << op_name << "]: max_diff=" << max_diff
                  << " at idx=" << worst << " (vk=" << vk_out[worst]
                  << ", cpu=" << cpu_out[worst] << ")\n";
        return false;
    }
    std::cout << "  [parity OK] " << op_name << " (max_diff=" << max_diff << ")\n";
    return true;
}

} // namespace

int main() {
    si::DeviceRegistry reg;
    SI_CHECK(reg.discover().is_ok());

    si::Device* cpu = reg.find_device("cpu:0");
    si::Device* vk = reg.find_device("vulkan:0");
    SI_CHECK(cpu != nullptr);

    if (!vk) {
        std::cout << "SKIP test_vulkan_parity (no Vulkan GPU device present)\n";
        return 0;
    }

    std::cout << "Testing CPU (" << cpu->info().arch << ") vs Vulkan ("
              << vk->info().name << ", " << vk->info().arch << ")\n";

    auto& cs = cpu->default_stream();
    auto& vs = vk->default_stream();

    // 1. Cross-device transfer test (cpu:0 -> vulkan:0 -> cpu:0)
    {
        const std::size_t n = 4096;
        auto src_data = make_random(n, 100);
        auto c_src = *cpu->allocate(n * sizeof(float));
        auto v_mid = *vk->allocate(n * sizeof(float));
        auto c_dst = *cpu->allocate(n * sizeof(float));
        SI_CHECK(cpu->copy_to_device(*c_src, 0, src_data.data(), n * sizeof(float)).is_ok());
        SI_CHECK(si::TransferEngine::copy(*cpu, *c_src, 0, *vk, *v_mid, 0, n * sizeof(float)).is_ok());
        SI_CHECK(si::TransferEngine::copy(*vk, *v_mid, 0, *cpu, *c_dst, 0, n * sizeof(float)).is_ok());
        std::vector<float> roundtrip(n);
        SI_CHECK(cpu->copy_from_device(roundtrip.data(), *c_dst, 0, n * sizeof(float)).is_ok());
        SI_CHECK(parity_ok(roundtrip, src_data, 0.0f, "transfer cpu<->vulkan"));
    }

    // 2. Add
    {
        const uint32_t n = 4099;
        auto ha = make_random(n, 1);
        auto hb = make_random(n, 2);
        std::vector<float> oc(n), ov(n);
        auto ca = *cpu->allocate(n * 4), cb = *cpu->allocate(n * 4), cy = *cpu->allocate(n * 4);
        auto va = *vk->allocate(n * 4), vb = *vk->allocate(n * 4), vy = *vk->allocate(n * 4);
        SI_CHECK(cpu->copy_to_device(*ca, 0, ha.data(), n * 4).is_ok());
        SI_CHECK(cpu->copy_to_device(*cb, 0, hb.data(), n * 4).is_ok());
        SI_CHECK(vk->copy_to_device(*va, 0, ha.data(), n * 4).is_ok());
        SI_CHECK(vk->copy_to_device(*vb, 0, hb.data(), n * 4).is_ok());
        SI_CHECK(cpu->op_add(cs, *ca, *cb, *cy, {.count = n}).is_ok());
        SI_CHECK(vk->op_add(vs, *va, *vb, *vy, {.count = n}).is_ok());
        SI_CHECK(cpu->copy_from_device(oc.data(), *cy, 0, n * 4).is_ok());
        SI_CHECK(vk->copy_from_device(ov.data(), *vy, 0, n * 4).is_ok());
        SI_CHECK(parity_ok(ov, oc, 1e-5f, "op_add"));
    }

    // 3. GEMM (both trans_b=true and trans_b=false)
    for (bool trans_b : {true, false}) {
        const uint32_t M = 37, N = 53, K = 69;
        auto ha = make_random(M * K, 3);
        auto hb = make_random(N * K, 4);
        std::vector<float> oc(M * N), ov(M * N);
        auto ca = *cpu->allocate(ha.size() * 4), cb = *cpu->allocate(hb.size() * 4), cc = *cpu->allocate(oc.size() * 4);
        auto va = *vk->allocate(ha.size() * 4), vb = *vk->allocate(hb.size() * 4), vc = *vk->allocate(ov.size() * 4);
        SI_CHECK(cpu->copy_to_device(*ca, 0, ha.data(), ha.size() * 4).is_ok());
        SI_CHECK(cpu->copy_to_device(*cb, 0, hb.data(), hb.size() * 4).is_ok());
        SI_CHECK(vk->copy_to_device(*va, 0, ha.data(), ha.size() * 4).is_ok());
        SI_CHECK(vk->copy_to_device(*vb, 0, hb.data(), hb.size() * 4).is_ok());
        si::GemmParams gp{.M = M, .N = N, .K = K, .trans_b = trans_b, .alpha = 1.0f, .beta = 0.0f};
        SI_CHECK(cpu->op_gemm(cs, *ca, *cb, *cc, gp).is_ok());
        SI_CHECK(vk->op_gemm(vs, *va, *vb, *vc, gp).is_ok());
        SI_CHECK(cpu->copy_from_device(oc.data(), *cc, 0, oc.size() * 4).is_ok());
        SI_CHECK(vk->copy_from_device(ov.data(), *vc, 0, ov.size() * 4).is_ok());
        SI_CHECK(parity_ok(ov, oc, 1e-4f, trans_b ? "op_gemm(trans_b)" : "op_gemm(no_trans)"));
    }

    // 4. RMSNorm
    {
        const uint32_t rows = 13, cols = 311;
        auto hx = make_random(rows * cols, 5);
        auto hw = make_random(cols, 6);
        std::vector<float> oc(rows * cols), ov(rows * cols);
        auto cx = *cpu->allocate(hx.size() * 4), cw = *cpu->allocate(hw.size() * 4), cy = *cpu->allocate(oc.size() * 4);
        auto vx = *vk->allocate(hx.size() * 4), vw = *vk->allocate(hw.size() * 4), vy = *vk->allocate(ov.size() * 4);
        SI_CHECK(cpu->copy_to_device(*cx, 0, hx.data(), hx.size() * 4).is_ok());
        SI_CHECK(cpu->copy_to_device(*cw, 0, hw.data(), hw.size() * 4).is_ok());
        SI_CHECK(vk->copy_to_device(*vx, 0, hx.data(), hx.size() * 4).is_ok());
        SI_CHECK(vk->copy_to_device(*vw, 0, hw.data(), hw.size() * 4).is_ok());
        si::RmsNormParams rp{.rows = rows, .cols = cols, .eps = 1e-5f};
        SI_CHECK(cpu->op_rmsnorm(cs, *cx, *cw, *cy, rp).is_ok());
        SI_CHECK(vk->op_rmsnorm(vs, *vx, *vw, *vy, rp).is_ok());
        SI_CHECK(cpu->copy_from_device(oc.data(), *cy, 0, oc.size() * 4).is_ok());
        SI_CHECK(vk->copy_from_device(ov.data(), *vy, 0, ov.size() * 4).is_ok());
        SI_CHECK(parity_ok(ov, oc, 1e-4f, "op_rmsnorm"));
    }

    // 5. RoPE (both neox and interleaved)
    for (bool neox : {true, false}) {
        const uint32_t tokens = 7, heads = 8, hd = 64;
        auto hx = make_random(tokens * heads * hd, 7);
        std::vector<float> oc(hx.size()), ov(hx.size());
        auto cx = *cpu->allocate(hx.size() * 4), cy = *cpu->allocate(oc.size() * 4);
        auto vx = *vk->allocate(hx.size() * 4), vy = *vk->allocate(ov.size() * 4);
        SI_CHECK(cpu->copy_to_device(*cx, 0, hx.data(), hx.size() * 4).is_ok());
        SI_CHECK(vk->copy_to_device(*vx, 0, hx.data(), hx.size() * 4).is_ok());
        si::RopeParams rp{.tokens = tokens, .n_heads = heads, .head_dim = hd, .pos_offset = 5,
                          .theta = 500000.0f, .neox_style = neox};
        SI_CHECK(cpu->op_rope(cs, *cx, *cy, rp).is_ok());
        SI_CHECK(vk->op_rope(vs, *vx, *vy, rp).is_ok());
        SI_CHECK(cpu->copy_from_device(oc.data(), *cy, 0, oc.size() * 4).is_ok());
        SI_CHECK(vk->copy_from_device(ov.data(), *vy, 0, ov.size() * 4).is_ok());
        SI_CHECK(parity_ok(ov, oc, 1e-4f, neox ? "op_rope(neox)" : "op_rope(interleaved)"));
    }

    // 6. SiLU * Up
    {
        const uint32_t n = 2051;
        auto hg = make_random(n, 8);
        auto hu = make_random(n, 9);
        std::vector<float> oc(n), ov(n);
        auto cg = *cpu->allocate(n * 4), cu = *cpu->allocate(n * 4), cy = *cpu->allocate(n * 4);
        auto vg = *vk->allocate(n * 4), vu = *vk->allocate(n * 4), vy = *vk->allocate(n * 4);
        SI_CHECK(cpu->copy_to_device(*cg, 0, hg.data(), n * 4).is_ok());
        SI_CHECK(cpu->copy_to_device(*cu, 0, hu.data(), n * 4).is_ok());
        SI_CHECK(vk->copy_to_device(*vg, 0, hg.data(), n * 4).is_ok());
        SI_CHECK(vk->copy_to_device(*vu, 0, hu.data(), n * 4).is_ok());
        SI_CHECK(cpu->op_silu_mul(cs, *cg, *cu, *cy, {.count = n}).is_ok());
        SI_CHECK(vk->op_silu_mul(vs, *vg, *vu, *vy, {.count = n}).is_ok());
        SI_CHECK(cpu->copy_from_device(oc.data(), *cy, 0, n * 4).is_ok());
        SI_CHECK(vk->copy_from_device(ov.data(), *vy, 0, n * 4).is_ok());
        SI_CHECK(parity_ok(ov, oc, 1e-5f, "op_silu_mul"));
    }

    // 7. Softmax
    {
        const uint32_t rows = 9, cols = 300;
        auto hx = make_random(rows * cols, 10);
        std::vector<float> oc(rows * cols), ov(rows * cols);
        auto cx = *cpu->allocate(hx.size() * 4), cy = *cpu->allocate(oc.size() * 4);
        auto vx = *vk->allocate(hx.size() * 4), vy = *vk->allocate(ov.size() * 4);
        SI_CHECK(cpu->copy_to_device(*cx, 0, hx.data(), hx.size() * 4).is_ok());
        SI_CHECK(vk->copy_to_device(*vx, 0, hx.data(), hx.size() * 4).is_ok());
        SI_CHECK(cpu->op_softmax(cs, *cx, *cy, {.rows = rows, .cols = cols}).is_ok());
        SI_CHECK(vk->op_softmax(vs, *vx, *vy, {.rows = rows, .cols = cols}).is_ok());
        SI_CHECK(cpu->copy_from_device(oc.data(), *cy, 0, oc.size() * 4).is_ok());
        SI_CHECK(vk->copy_from_device(ov.data(), *vy, 0, ov.size() * 4).is_ok());
        SI_CHECK(parity_ok(ov, oc, 1e-5f, "op_softmax"));
    }

    // 8. GQA Causal Attention
    {
        const uint32_t seq_q = 8, seq_kv = 16, nh = 8, nkvh = 2, hd = 128;
        auto hq = make_random(seq_q * nh * hd, 11);
        auto hk = make_random(seq_kv * nkvh * hd, 12);
        auto hv = make_random(seq_kv * nkvh * hd, 13);
        std::vector<float> oc(hq.size()), ov(hq.size());
        auto cq = *cpu->allocate(hq.size() * 4), ck = *cpu->allocate(hk.size() * 4),
             cv = *cpu->allocate(hv.size() * 4), co = *cpu->allocate(oc.size() * 4);
        auto vq = *vk->allocate(hq.size() * 4), vk_b = *vk->allocate(hk.size() * 4),
             vv = *vk->allocate(hv.size() * 4), vo = *vk->allocate(ov.size() * 4);
        SI_CHECK(cpu->copy_to_device(*cq, 0, hq.data(), hq.size() * 4).is_ok());
        SI_CHECK(cpu->copy_to_device(*ck, 0, hk.data(), hk.size() * 4).is_ok());
        SI_CHECK(cpu->copy_to_device(*cv, 0, hv.data(), hv.size() * 4).is_ok());
        SI_CHECK(vk->copy_to_device(*vq, 0, hq.data(), hq.size() * 4).is_ok());
        SI_CHECK(vk->copy_to_device(*vk_b, 0, hk.data(), hk.size() * 4).is_ok());
        SI_CHECK(vk->copy_to_device(*vv, 0, hv.data(), hv.size() * 4).is_ok());
        si::AttentionParams ap{.seq_q = seq_q, .seq_kv = seq_kv, .n_heads = nh, .n_kv_heads = nkvh,
                               .head_dim = hd, .pos_offset = 8, .scale = 0.0f, .causal = true};
        SI_CHECK(cpu->op_attention(cs, *cq, *ck, *cv, *co, ap).is_ok());
        SI_CHECK(vk->op_attention(vs, *vq, *vk_b, *vv, *vo, ap).is_ok());
        SI_CHECK(cpu->copy_from_device(oc.data(), *co, 0, oc.size() * 4).is_ok());
        SI_CHECK(vk->copy_from_device(ov.data(), *vo, 0, ov.size() * 4).is_ok());
        SI_CHECK(parity_ok(ov, oc, 1e-4f, "op_attention(GQA,causal,hd=128)"));
    }

    // 9. Quantized GEMM multi-row / tiled M > 8 parity (Q8_0, Q4_K, Q6_K, NVFP4 at M=5, 13, 24)
    // Exercises both WMMA (when available) and tiled SPEC_M=8 mrow (when SI_VK_DISABLE_WMMA=1 / Intel UHD 770).
    {
        const uint32_t N = 41u, K = 512u; // odd N to exercise has1 tail column
        auto hb_f32 = make_random(N * K, 31);
        for (si::DType dt : {si::DType::Q8_0, si::DType::Q4_K, si::DType::Q5_K, si::DType::Q6_K, si::DType::NVFP4}) {
            const std::size_t rb = si::dtype_nbytes(dt, K);
            std::vector<uint8_t> wb(static_cast<std::size_t>(N) * rb);
            for (uint32_t n = 0; n < N; ++n) {
                const float* src = hb_f32.data() + n * K;
                uint8_t* dst = wb.data() + n * rb;
                if (dt == si::DType::Q8_0)       si::quantize_row_q8_0(src, dst, K);
                else if (dt == si::DType::Q4_K)  si::quantize_row_q4_k(src, dst, K);
                else if (dt == si::DType::Q5_K) {
                    const uint32_t nb = K / 256u;
                    const uint16_t d16 = si::f32_to_f16(0.02f), dm16 = si::f32_to_f16(0.01f);
                    for (uint32_t b = 0; b < nb; ++b) {
                        uint8_t* p = dst + b * 176u;
                        std::memcpy(p, &d16, 2); std::memcpy(p + 2, &dm16, 2);
                        for (uint32_t i = 4; i < 176u; ++i) p[i] = static_cast<uint8_t>((n * 31u + b * 17u + i * 7u) & 0xFFu);
                    }
                }
                else if (dt == si::DType::Q6_K)  si::quantize_row_q6_k(src, dst, K);
                else                             si::quantize_row_nvfp4(src, dst, K);
            }
            auto cb = *cpu->allocate(wb.size());
            auto vb = *vk->allocate(wb.size());
            SI_CHECK(cpu->copy_to_device(*cb, 0, wb.data(), wb.size()).is_ok());
            SI_CHECK(vk->copy_to_device(*vb, 0, wb.data(), wb.size()).is_ok());
            for (uint32_t M : {5u, 13u, 24u}) {
                auto ha = make_random(M * K, 40 + M);
                auto ca = *cpu->allocate(ha.size() * 4), cc = *cpu->allocate(static_cast<std::size_t>(M) * N * 4);
                auto va = *vk->allocate(ha.size() * 4), vc = *vk->allocate(static_cast<std::size_t>(M) * N * 4);
                SI_CHECK(cpu->copy_to_device(*ca, 0, ha.data(), ha.size() * 4).is_ok());
                SI_CHECK(vk->copy_to_device(*va, 0, ha.data(), ha.size() * 4).is_ok());
                const si::GemmParams gp{.M = M, .N = N, .K = K, .trans_b = true,
                                        .alpha = 1.0f, .beta = 0.0f, .b_dtype = dt};
                SI_CHECK(cpu->op_gemm(cs, *ca, *cb, *cc, gp).is_ok());
                SI_CHECK(vk->op_gemm(vs, *va, *vb, *vc, gp).is_ok());
                std::vector<float> oc(static_cast<std::size_t>(M) * N), ov(static_cast<std::size_t>(M) * N);
                SI_CHECK(cpu->copy_from_device(oc.data(), *cc, 0, oc.size() * 4).is_ok());
                SI_CHECK(vk->copy_from_device(ov.data(), *vc, 0, ov.size() * 4).is_ok());
                double d2 = 0.0, r2 = 0.0;
                for (std::size_t i = 0; i < oc.size(); ++i) {
                    const double diff = static_cast<double>(ov[i]) - static_cast<double>(oc[i]);
                    d2 += diff * diff;
                    r2 += static_cast<double>(oc[i]) * static_cast<double>(oc[i]);
                }
                const double rel = std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
                std::cout << "  [parity OK] op_gemm(" << si::dtype_name(dt) << ",M=" << M << ",N=" << N
                          << ") rel_l2=" << rel << "\n";
                SI_CHECK(rel < 1.5e-2);
            }
        }
    }

    // 10. Dense subgroup GEMV (M=1,3,5) + register-tiled GEMM (M=13) for F32/F16/BF16/FP8_E4M3 (odd N=77, beta!=0)
    {
        const uint32_t N = 77u, K = 132u;
        auto hb = make_random(N * K, 102);
        for (si::DType dt : {si::DType::F32, si::DType::F16, si::DType::BF16, si::DType::FP8_E4M3}) {
            const std::size_t rb = si::dtype_nbytes(dt, K);
            std::vector<uint8_t> wb(static_cast<std::size_t>(N) * rb);
            for (uint32_t n = 0; n < N; ++n) {
                const float* src = hb.data() + n * K;
                uint8_t* dst = wb.data() + n * rb;
                if (dt == si::DType::F32) {
                    std::memcpy(dst, src, K * sizeof(float));
                } else if (dt == si::DType::F16) {
                    auto* p16 = reinterpret_cast<uint16_t*>(dst);
                    for (uint32_t k = 0; k < K; ++k) p16[k] = si::f32_to_f16(src[k]);
                } else if (dt == si::DType::BF16) {
                    auto* p16 = reinterpret_cast<uint16_t*>(dst);
                    for (uint32_t k = 0; k < K; ++k) p16[k] = si::f32_to_bf16(src[k]);
                } else {
                    for (uint32_t k = 0; k < K; ++k) dst[k] = si::f32_to_fp8_e4m3(src[k]);
                }
            }
            auto cb = *cpu->allocate(wb.size());
            auto vb = *vk->allocate(wb.size());
            SI_CHECK(cpu->copy_to_device(*cb, 0, wb.data(), wb.size()).is_ok());
            SI_CHECK(vk->copy_to_device(*vb, 0, wb.data(), wb.size()).is_ok());
            for (uint32_t M : {1u, 3u, 5u, 13u}) {
                auto ha = make_random(M * K, 101u + M);
                auto hc_init = make_random(M * N, 103u + M);
                auto ca = *cpu->allocate(ha.size() * 4), cc = *cpu->allocate(hc_init.size() * 4);
                auto va = *vk->allocate(ha.size() * 4),  vc = *vk->allocate(hc_init.size() * 4);
                SI_CHECK(cpu->copy_to_device(*ca, 0, ha.data(), ha.size() * 4).is_ok());
                SI_CHECK(vk->copy_to_device(*va, 0, ha.data(), ha.size() * 4).is_ok());
                for (float beta : {0.0f, 0.35f}) {
                    SI_CHECK(cpu->copy_to_device(*cc, 0, hc_init.data(), hc_init.size() * 4).is_ok());
                    SI_CHECK(vk->copy_to_device(*vc, 0, hc_init.data(), hc_init.size() * 4).is_ok());
                    const si::GemmParams gp{.M = M, .N = N, .K = K, .trans_b = true, .alpha = 0.75f, .beta = beta, .b_dtype = dt};
                    SI_CHECK(cpu->op_gemm(cs, *ca, *cb, *cc, gp).is_ok());
                    SI_CHECK(vk->op_gemm(vs, *va, *vb, *vc, gp).is_ok());
                    std::vector<float> oc(M * N), ov(M * N);
                    SI_CHECK(cpu->copy_from_device(oc.data(), *cc, 0, oc.size() * 4).is_ok());
                    SI_CHECK(vk->copy_from_device(ov.data(), *vc, 0, ov.size() * 4).is_ok());
                    const std::string lbl = std::string("op_gemm(") + si::dtype_name(dt) + ",M=" + std::to_string(M) + ",beta=" + (beta == 0.0f ? "0" : "0.35") + ")";
                    SI_CHECK(parity_ok(ov, oc, 2e-3f, lbl.c_str()));
                }
            }
        }
    }

    // 11. Hyper-Connection + Gated Attention native ops parity (CPU vs Vulkan hc_ops.comp)
    {
        const uint32_t T = 5u, H = 260u, HC = 4u, LR = 32u, HN = HC * H;
        auto hx = make_random(T * H, 201);
        auto hw = make_random(HN, 202);
        auto hli = make_random(T * (LR + HC), 203);
        auto hgate = make_random(T * HN, 204);
        auto hy = make_random(T * H, 205);

        auto cx = *cpu->allocate(hx.size() * 4), ch = *cpu->allocate(T * HN * 4), cw = *cpu->allocate(hw.size() * 4);
        auto cn = *cpu->allocate(T * HN * 4), cli = *cpu->allocate(hli.size() * 4), clo = *cpu->allocate(T * LR * 4);
        auto cinj = *cpu->allocate(T * HC * 4), cg = *cpu->allocate(hgate.size() * 4), cy = *cpu->allocate(hy.size() * 4);
        auto vx = *vk->allocate(hx.size() * 4), vh = *vk->allocate(T * HN * 4), vw = *vk->allocate(hw.size() * 4);
        auto vn = *vk->allocate(T * HN * 4), vli = *vk->allocate(hli.size() * 4), vlo = *vk->allocate(T * LR * 4);
        auto vinj = *vk->allocate(T * HC * 4), vg = *vk->allocate(hgate.size() * 4), vy = *vk->allocate(hy.size() * 4);

        SI_CHECK(cpu->copy_to_device(*cx, 0, hx.data(), hx.size() * 4).is_ok());
        SI_CHECK(cpu->copy_to_device(*cw, 0, hw.data(), hw.size() * 4).is_ok());
        SI_CHECK(cpu->copy_to_device(*cli, 0, hli.data(), hli.size() * 4).is_ok());
        SI_CHECK(cpu->copy_to_device(*cg, 0, hgate.data(), hgate.size() * 4).is_ok());
        SI_CHECK(cpu->copy_to_device(*cy, 0, hy.data(), hy.size() * 4).is_ok());
        SI_CHECK(vk->copy_to_device(*vx, 0, hx.data(), hx.size() * 4).is_ok());
        SI_CHECK(vk->copy_to_device(*vw, 0, hw.data(), hw.size() * 4).is_ok());
        SI_CHECK(vk->copy_to_device(*vli, 0, hli.data(), hli.size() * 4).is_ok());
        SI_CHECK(vk->copy_to_device(*vg, 0, hgate.data(), hgate.size() * 4).is_ok());
        SI_CHECK(vk->copy_to_device(*vy, 0, hy.data(), hy.size() * 4).is_ok());

        const si::HcParams hp{.tokens = T, .hidden_dim = H, .hc_count = HC, .low_rank = LR, .eps = 1e-6f, .add_one = true};
        SI_CHECK(cpu->op_hc_enter(cs, *cx, *ch, hp).is_ok());
        SI_CHECK(vk->op_hc_enter(vs, *vx, *vh, hp).is_ok());
        SI_CHECK(cpu->op_hc_norm(cs, *ch, *cw, *cn, hp).is_ok());
        SI_CHECK(vk->op_hc_norm(vs, *vh, *vw, *vn, hp).is_ok());
        SI_CHECK(cpu->op_hc_split_gate(cs, *cli, *clo, cinj.get(), hp).is_ok());
        SI_CHECK(vk->op_hc_split_gate(vs, *vli, *vlo, vinj.get(), hp).is_ok());
        SI_CHECK(cpu->op_hc_mix(cs, *cn, *cg, *cx, hp).is_ok());
        SI_CHECK(vk->op_hc_mix(vs, *vn, *vg, *vx, hp).is_ok());
        SI_CHECK(cpu->op_hc_write(cs, *cy, *cinj, *ch, hp).is_ok());
        SI_CHECK(vk->op_hc_write(vs, *vy, *vinj, *vh, hp).is_ok());

        std::vector<float> oc_x(T * H), ov_x(T * H), oc_h(T * HN), ov_h(T * HN), oc_lo(T * LR), ov_lo(T * LR);
        SI_CHECK(cpu->copy_from_device(oc_x.data(), *cx, 0, oc_x.size() * 4).is_ok());
        SI_CHECK(vk->copy_from_device(ov_x.data(), *vx, 0, ov_x.size() * 4).is_ok());
        SI_CHECK(cpu->copy_from_device(oc_h.data(), *ch, 0, oc_h.size() * 4).is_ok());
        SI_CHECK(vk->copy_from_device(ov_h.data(), *vh, 0, ov_h.size() * 4).is_ok());
        SI_CHECK(cpu->copy_from_device(oc_lo.data(), *clo, 0, oc_lo.size() * 4).is_ok());
        SI_CHECK(vk->copy_from_device(ov_lo.data(), *vlo, 0, ov_lo.size() * 4).is_ok());
        SI_CHECK(parity_ok(ov_x, oc_x, 1e-5f, "op_hc_{enter,norm,mix}"));
        SI_CHECK(parity_ok(ov_lo, oc_lo, 1e-5f, "op_hc_split_gate"));
        SI_CHECK(parity_ok(ov_h, oc_h, 1e-5f, "op_hc_write"));

        const uint32_t nh = 4u, hd = 64u;
        auto hqg = make_random(T * nh * 2u * hd, 206);
        auto cqg = *cpu->allocate(hqg.size() * 4), cq = *cpu->allocate(T * nh * hd * 4), cgt = *cpu->allocate(T * nh * hd * 4);
        auto vqg = *vk->allocate(hqg.size() * 4),  vq = *vk->allocate(T * nh * hd * 4),  vgt = *vk->allocate(T * nh * hd * 4);
        SI_CHECK(cpu->copy_to_device(*cqg, 0, hqg.data(), hqg.size() * 4).is_ok());
        SI_CHECK(vk->copy_to_device(*vqg, 0, hqg.data(), hqg.size() * 4).is_ok());
        const si::QGateSplitParams qp{.tokens = T, .n_heads = nh, .head_dim = hd};
        SI_CHECK(cpu->op_q_gate_split(cs, *cqg, *cq, *cgt, qp).is_ok());
        SI_CHECK(vk->op_q_gate_split(vs, *vqg, *vq, *vgt, qp).is_ok());
        const si::SigmoidMulParams sp{.rows = T, .cols = nh * hd, .scalar_gate = false};
        SI_CHECK(cpu->op_sigmoid_mul(cs, *cgt, *cq, sp).is_ok());
        SI_CHECK(vk->op_sigmoid_mul(vs, *vgt, *vq, sp).is_ok());
        std::vector<float> oc_q(T * nh * hd), ov_q(T * nh * hd);
        SI_CHECK(cpu->copy_from_device(oc_q.data(), *cq, 0, oc_q.size() * 4).is_ok());
        SI_CHECK(vk->copy_from_device(ov_q.data(), *vq, 0, ov_q.size() * 4).is_ok());
        SI_CHECK(parity_ok(ov_q, oc_q, 1e-5f, "op_q_gate_split+op_sigmoid_mul"));
    }

    // 12. Vulkan fused quantized stacked-expert op_moe_fused_ffn parity vs CPU
    //     Covers mixed IQ3_XXS/IQ4_XS (Qwen4-35B-A3B), mixed Q4_K/Q5_K/Q6_K (GeGLU+preselected+accum), and Q8_0!
    {
        auto pack_stacked = [](si::DType dt, uint32_t E, uint32_t rows, uint32_t cols, uint32_t seed) {
            const std::size_t rb = si::dtype_nbytes(dt, cols);
            std::vector<uint8_t> out(static_cast<std::size_t>(E) * rows * rb);
            if (dt == si::DType::IQ3_XXS || dt == si::DType::IQ4_XS) {
                uint32_t s = seed * 2654435761u + 17u;
                for (auto& b : out) { s = s * 1664525u + 1013904223u; b = static_cast<uint8_t>((s >> 24) & 0xFFu); }
                const std::size_t nb = cols / 256u;
                const std::size_t bs = (dt == si::DType::IQ3_XXS) ? 98u : 136u;
                const uint16_t d16 = si::f32_to_f16(0.015f);
                for (std::size_t r = 0; r < static_cast<std::size_t>(E) * rows; ++r) {
                    for (std::size_t b = 0; b < nb; ++b) {
                        std::memcpy(out.data() + r * rb + b * bs, &d16, 2);
                    }
                }
                return out;
            }
            auto f = make_random(E * rows * cols, seed);
            for (std::size_t r = 0; r < static_cast<std::size_t>(E) * rows; ++r) {
                const float* src = f.data() + r * cols;
                uint8_t* dst = out.data() + r * rb;
                if (dt == si::DType::Q8_0)      si::quantize_row_q8_0(src, dst, cols);
                else if (dt == si::DType::Q4_K) si::quantize_row_q4_k(src, dst, cols);
                else if (dt == si::DType::Q5_K) {
                    const uint32_t nb = cols / 256u;
                    const uint16_t d16 = si::f32_to_f16(0.015f), dm16 = si::f32_to_f16(0.008f);
                    for (uint32_t b = 0; b < nb; ++b) {
                        uint8_t* p = dst + b * 176u;
                        std::memcpy(p, &d16, 2); std::memcpy(p + 2, &dm16, 2);
                        for (uint32_t i = 4; i < 176u; ++i) p[i] = static_cast<uint8_t>((r * 29u + b * 13u + i * 5u + seed) & 0xFFu);
                    }
                }
                else                            si::quantize_row_q6_k(src, dst, cols);
            }
            return out;
        };

        struct MoeCase {
            const char* name;
            uint32_t M, H, FF, E, K_top;
            si::DType gdt, udt, ddt;
            bool gelu, accum;
        };
        const MoeCase cases[] = {
            {"iq3_xxs+iq4_xs(M=1)", 1u, 256u, 256u, 8u, 3u, si::DType::IQ3_XXS, si::DType::IQ4_XS, si::DType::IQ4_XS, false, false},
            {"iq3_xxs+iq4_xs(E=256,M=9)", 9u, 256u, 256u, 256u, 8u, si::DType::IQ3_XXS, si::DType::IQ4_XS, si::DType::IQ4_XS, false, false},
            {"iq3_xxs+iq4_xs(M=5)", 5u, 256u, 256u, 8u, 3u, si::DType::IQ3_XXS, si::DType::IQ4_XS, si::DType::IQ4_XS, false, false},
            {"q4k+q5k+q6k(gelu,acc)", 3u, 256u, 256u, 6u, 2u, si::DType::Q4_K, si::DType::Q5_K, si::DType::Q6_K, true, true},
            {"q8_0(M=2)", 2u, 128u, 64u, 6u, 2u, si::DType::Q8_0, si::DType::Q8_0, si::DType::Q8_0, false, false},
        };
        uint32_t seed = 300u;
        for (const auto& tc : cases) {
            auto hx = make_random(tc.M * tc.H, seed++);
            auto hrl = make_random(tc.M * tc.E, seed++);
            auto hout_init = make_random(tc.M * tc.H, seed++);
            auto wg = pack_stacked(tc.gdt, tc.E, tc.FF, tc.H, seed++);
            auto wu = pack_stacked(tc.udt, tc.E, tc.FF, tc.H, seed++);
            auto wd = pack_stacked(tc.ddt, tc.E, tc.H, tc.FF, seed++);

            auto cx = *cpu->allocate(hx.size() * 4), crl = *cpu->allocate(hrl.size() * 4);
            auto cg = *cpu->allocate(wg.size()), cu = *cpu->allocate(wu.size()), cd = *cpu->allocate(wd.size()), co = *cpu->allocate(hout_init.size() * 4);
            auto vx = *vk->allocate(hx.size() * 4), vrl = *vk->allocate(hrl.size() * 4);
            auto vg = *vk->allocate(wg.size()), vu = *vk->allocate(wu.size()), vd = *vk->allocate(wd.size()), vo = *vk->allocate(hout_init.size() * 4);

            SI_CHECK(cpu->copy_to_device(*cx, 0, hx.data(), hx.size() * 4).is_ok());
            SI_CHECK(cpu->copy_to_device(*crl, 0, hrl.data(), hrl.size() * 4).is_ok());
            SI_CHECK(cpu->copy_to_device(*cg, 0, wg.data(), wg.size()).is_ok());
            SI_CHECK(cpu->copy_to_device(*cu, 0, wu.data(), wu.size()).is_ok());
            SI_CHECK(cpu->copy_to_device(*cd, 0, wd.data(), wd.size()).is_ok());
            SI_CHECK(cpu->copy_to_device(*co, 0, hout_init.data(), hout_init.size() * 4).is_ok());

            SI_CHECK(vk->copy_to_device(*vx, 0, hx.data(), hx.size() * 4).is_ok());
            SI_CHECK(vk->copy_to_device(*vrl, 0, hrl.data(), hrl.size() * 4).is_ok());
            SI_CHECK(vk->copy_to_device(*vg, 0, wg.data(), wg.size()).is_ok());
            SI_CHECK(vk->copy_to_device(*vu, 0, wu.data(), wu.size()).is_ok());
            SI_CHECK(vk->copy_to_device(*vd, 0, wd.data(), wd.size()).is_ok());
            SI_CHECK(vk->copy_to_device(*vo, 0, hout_init.data(), hout_init.size() * 4).is_ok());

            const si::MoeFusedParams mp{
                .M = tc.M, .H = tc.H, .FF = tc.FF, .num_experts = tc.E, .top_k = tc.K_top,
                .norm_topk_prob = true, .gelu = tc.gelu,
                .gate_dtype = tc.gdt, .up_dtype = tc.udt, .down_dtype = tc.ddt,
                .accumulate_out = tc.accum,
            };
            SI_CHECK(cpu->op_moe_fused_ffn(cs, *cx, *crl, *cg, *cu, *cd, *co, mp).is_ok());
            SI_CHECK(vk->op_moe_fused_ffn(vs, *vx, *vrl, *vg, *vu, *vd, *vo, mp).is_ok());
            std::vector<float> oc(tc.M * tc.H), ov(tc.M * tc.H);
            SI_CHECK(cpu->copy_from_device(oc.data(), *co, 0, oc.size() * 4).is_ok());
            SI_CHECK(vk->copy_from_device(ov.data(), *vo, 0, ov.size() * 4).is_ok());
            double d2 = 0.0, r2 = 0.0;
            for (std::size_t i = 0; i < oc.size(); ++i) {
                const double diff = static_cast<double>(ov[i]) - static_cast<double>(oc[i]);
                d2 += diff * diff;
                r2 += static_cast<double>(oc[i]) * static_cast<double>(oc[i]);
            }
            const double rel = std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
            std::cout << "  [parity OK] op_moe_fused_ffn(" << tc.name << ") rel_l2=" << rel << "\n";
            SI_CHECK(rel < 2.5e-2);
        }

        // 13. Short-K Q8_0 (SPEC_SHORT_K=1, K=256) and deduplicated IQ3_XXS / IQ4_XS subgroup GEMV (odd N=41, beta!=0)
        struct SqCase { si::DType dt; uint32_t K; };
        for (const auto& sc : std::vector<SqCase>{{si::DType::Q8_0, 256u}, {si::DType::IQ3_XXS, 512u}, {si::DType::IQ4_XS, 512u}}) {
            const uint32_t N = 41u, K = sc.K;
            auto wb = pack_stacked(sc.dt, 1u, N, K, 401u + static_cast<uint32_t>(sc.dt));
            auto cb = *cpu->allocate(wb.size());
            auto vb = *vk->allocate(wb.size());
            SI_CHECK(cpu->copy_to_device(*cb, 0, wb.data(), wb.size()).is_ok());
            SI_CHECK(vk->copy_to_device(*vb, 0, wb.data(), wb.size()).is_ok());
            for (uint32_t M : {1u, 3u}) {
                auto ha = make_random(M * K, 420u + M);
                auto hc_init = make_random(M * N, 430u + M);
                auto ca = *cpu->allocate(ha.size() * 4), cc = *cpu->allocate(hc_init.size() * 4);
                auto va = *vk->allocate(ha.size() * 4),  vc = *vk->allocate(hc_init.size() * 4);
                SI_CHECK(cpu->copy_to_device(*ca, 0, ha.data(), ha.size() * 4).is_ok());
                SI_CHECK(vk->copy_to_device(*va, 0, ha.data(), ha.size() * 4).is_ok());
                for (float beta : {0.0f, 0.35f}) {
                    SI_CHECK(cpu->copy_to_device(*cc, 0, hc_init.data(), hc_init.size() * 4).is_ok());
                    SI_CHECK(vk->copy_to_device(*vc, 0, hc_init.data(), hc_init.size() * 4).is_ok());
                    const si::GemmParams gp{.M = M, .N = N, .K = K, .trans_b = true,
                                            .alpha = 0.75f, .beta = beta, .b_dtype = sc.dt};
                    SI_CHECK(cpu->op_gemm(cs, *ca, *cb, *cc, gp).is_ok());
                    SI_CHECK(vk->op_gemm(vs, *va, *vb, *vc, gp).is_ok());
                    std::vector<float> oc(static_cast<std::size_t>(M) * N), ov(static_cast<std::size_t>(M) * N);
                    SI_CHECK(cpu->copy_from_device(oc.data(), *cc, 0, oc.size() * 4).is_ok());
                    SI_CHECK(vk->copy_from_device(ov.data(), *vc, 0, ov.size() * 4).is_ok());
                    double d2 = 0.0, r2 = 0.0;
                    for (std::size_t i = 0; i < oc.size(); ++i) {
                        const double diff = static_cast<double>(ov[i]) - static_cast<double>(oc[i]);
                        d2 += diff * diff;
                        r2 += static_cast<double>(oc[i]) * static_cast<double>(oc[i]);
                    }
                    const double rel = std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
                    std::cout << "  [parity OK] op_gemm(" << si::dtype_name(sc.dt) << ",M=" << M
                              << ",K=" << K << ",beta=" << (beta == 0.0f ? "0" : "0.35")
                              << ") rel_l2=" << rel << "\n";
                    SI_CHECK(rel < 1.5e-2);
                }
            }
        }
        // 14. Fused op_hc_read_fused (HC=4 fast path & HC=2 general path, with/without prev_y/prev_inj, M=1 & M=3)
        //     and fused shared-expert op_moe_fused_ffn (M=1 with shexp_gate_inp & M=3 without, gelu + accumulate)
        struct HcFusedCase { uint32_t M, H, HC, LR; bool with_prev, add_one; };
        for (const auto& hc : std::vector<HcFusedCase>{
                {1u, 128u, 4u, 256u, false, false},
                {1u, 128u, 4u, 256u, true,  true},
                {3u,  96u, 2u, 128u, true,  false},
                {11u, 128u, 4u, 256u, true, true},
                {19u, 128u, 4u, 256u, true, true},
                {5u,  128u, 2u, 512u, true, false}}) {
            const uint32_t HN = hc.HC * hc.H;
            auto hh = make_random(hc.M * HN, 501u + hc.M);
            auto hw = make_random(HN, 502u + hc.HC);
            auto hpy = make_random(hc.M * hc.H, 503u);
            auto hpi = make_random(hc.M * hc.HC, 504u);
            auto wdi = pack_stacked(si::DType::Q8_0, 1u, hc.LR + hc.HC, HN, 505u + hc.HC);
            auto wup = pack_stacked(si::DType::Q8_0, 1u, HN, hc.LR, 506u + hc.HC);

            auto ch = *cpu->allocate(hh.size() * 4), cw = *cpu->allocate(hw.size() * 4);
            auto cpy = *cpu->allocate(hpy.size() * 4), cpi = *cpu->allocate(hpi.size() * 4);
            auto cwdi = *cpu->allocate(wdi.size()), cwup = *cpu->allocate(wup.size());
            auto cn = *cpu->allocate(hh.size() * 4), cli = *cpu->allocate(static_cast<std::size_t>(hc.M) * (hc.LR + hc.HC) * 4);
            auto clo = *cpu->allocate(static_cast<std::size_t>(hc.M) * hc.LR * 4);
            auto cinj = *cpu->allocate(static_cast<std::size_t>(hc.M) * hc.HC * 4);
            auto cgate = *cpu->allocate(hh.size() * 4), cx = *cpu->allocate(static_cast<std::size_t>(hc.M) * hc.H * 4);

            SI_CHECK(cpu->copy_to_device(*ch, 0, hh.data(), hh.size() * 4).is_ok());
            SI_CHECK(cpu->copy_to_device(*cw, 0, hw.data(), hw.size() * 4).is_ok());
            SI_CHECK(cpu->copy_to_device(*cpy, 0, hpy.data(), hpy.size() * 4).is_ok());
            SI_CHECK(cpu->copy_to_device(*cpi, 0, hpi.data(), hpi.size() * 4).is_ok());
            SI_CHECK(cpu->copy_to_device(*cwdi, 0, wdi.data(), wdi.size()).is_ok());
            SI_CHECK(cpu->copy_to_device(*cwup, 0, wup.data(), wup.size()).is_ok());

            const si::HcParams hp{.tokens = hc.M, .hidden_dim = hc.H, .hc_count = hc.HC, .low_rank = hc.LR,
                                  .eps = 1e-6f, .add_one = hc.add_one,
                                  .down_inj_dtype = si::DType::Q8_0, .up_dtype = si::DType::Q8_0};
            if (hc.with_prev) SI_CHECK(cpu->op_hc_write(cs, *cpy, *cpi, *ch, hp).is_ok());
            SI_CHECK(cpu->op_hc_norm(cs, *ch, *cw, *cn, hp).is_ok());
            SI_CHECK(cpu->op_gemm(cs, *cn, *cwdi, *cli, {.M = hc.M, .N = hc.LR + hc.HC, .K = HN, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok());
            SI_CHECK(cpu->op_hc_split_gate(cs, *cli, *clo, cinj.get(), hp).is_ok());
            SI_CHECK(cpu->op_gemm(cs, *clo, *cwup, *cgate, {.M = hc.M, .N = HN, .K = hc.LR, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok());
            SI_CHECK(cpu->op_hc_mix(cs, *cn, *cgate, *cx, hp).is_ok());

            auto vh = *vk->allocate(hh.size() * 4), vh_u = *vk->allocate(hh.size() * 4), vw = *vk->allocate(hw.size() * 4);
            auto vpy = *vk->allocate(hpy.size() * 4), vpi = *vk->allocate(hpi.size() * 4);
            auto vwdi = *vk->allocate(wdi.size()), vwup = *vk->allocate(wup.size());
            auto vx = *vk->allocate(static_cast<std::size_t>(hc.M) * hc.H * 4);
            auto vinj = *vk->allocate(static_cast<std::size_t>(hc.M) * hc.HC * 4);
            auto vn = *vk->allocate(hh.size() * 4), vli = *vk->allocate(static_cast<std::size_t>(hc.M) * (hc.LR + hc.HC) * 4);
            auto vlo = *vk->allocate(static_cast<std::size_t>(hc.M) * hc.LR * 4);
            auto vinj_u = *vk->allocate(static_cast<std::size_t>(hc.M) * hc.HC * 4);
            auto vgate = *vk->allocate(hh.size() * 4), vx_u = *vk->allocate(static_cast<std::size_t>(hc.M) * hc.H * 4);
            SI_CHECK(vk->copy_to_device(*vh, 0, hh.data(), hh.size() * 4).is_ok());
            SI_CHECK(vk->copy_to_device(*vh_u, 0, hh.data(), hh.size() * 4).is_ok());
            SI_CHECK(vk->copy_to_device(*vw, 0, hw.data(), hw.size() * 4).is_ok());
            SI_CHECK(vk->copy_to_device(*vpy, 0, hpy.data(), hpy.size() * 4).is_ok());
            SI_CHECK(vk->copy_to_device(*vpi, 0, hpi.data(), hpi.size() * 4).is_ok());
            SI_CHECK(vk->copy_to_device(*vwdi, 0, wdi.data(), wdi.size()).is_ok());
            SI_CHECK(vk->copy_to_device(*vwup, 0, wup.data(), wup.size()).is_ok());

            // Unfused Vulkan reference (FP32 activations + Q8_0 weights -> exact fusion check)
            if (hc.with_prev) SI_CHECK(vk->op_hc_write(vs, *vpy, *vpi, *vh_u, hp).is_ok());
            SI_CHECK(vk->op_hc_norm(vs, *vh_u, *vw, *vn, hp).is_ok());
            SI_CHECK(vk->op_gemm(vs, *vn, *vwdi, *vli, {.M = hc.M, .N = hc.LR + hc.HC, .K = HN, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok());
            SI_CHECK(vk->op_hc_split_gate(vs, *vli, *vlo, vinj_u.get(), hp).is_ok());
            SI_CHECK(vk->op_gemm(vs, *vlo, *vwup, *vgate, {.M = hc.M, .N = HN, .K = hc.LR, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok());
            SI_CHECK(vk->op_hc_mix(vs, *vn, *vgate, *vx_u, hp).is_ok());

            const si::Status hfst = vk->op_hc_read_fused(vs, *vh, hc.with_prev ? vpy.get() : nullptr,
                                                         hc.with_prev ? vpi.get() : nullptr,
                                                         *vw, *vwdi, *vwup, *vx, *vinj, hp);
            if (!hfst.is_ok()) {
                // When SI_VK_DISABLE_DP4A=1 (M > 3) or on WMMA GPUs (M > 12), HC falls back cleanly to unfused WMMA/FP16.
                const char* no_dp4a = std::getenv("SI_VK_DISABLE_DP4A");
                const bool wmma_gpu = vk->info().extra_info.find("wmma=f16") != std::string::npos;
                SI_CHECK(hc.M > 3u && ((no_dp4a && no_dp4a[0] == '1') || (hc.M > 12u && wmma_gpu)));
                continue;
            }
            std::vector<float> xc(hc.M * hc.H), xu(hc.M * hc.H), xv(hc.M * hc.H);
            std::vector<float> ic(hc.M * hc.HC), iu(hc.M * hc.HC), iv(hc.M * hc.HC);
            std::vector<float> hc_c(hh.size()), hc_v(hh.size());
            SI_CHECK(cpu->copy_from_device(xc.data(), *cx, 0, xc.size() * 4).is_ok());
            SI_CHECK(vk->copy_from_device(xu.data(), *vx_u, 0, xu.size() * 4).is_ok());
            SI_CHECK(vk->copy_from_device(xv.data(), *vx, 0, xv.size() * 4).is_ok());
            SI_CHECK(cpu->copy_from_device(ic.data(), *cinj, 0, ic.size() * 4).is_ok());
            SI_CHECK(vk->copy_from_device(iu.data(), *vinj_u, 0, iu.size() * 4).is_ok());
            SI_CHECK(vk->copy_from_device(iv.data(), *vinj, 0, iv.size() * 4).is_ok());
            SI_CHECK(cpu->copy_from_device(hc_c.data(), *ch, 0, hc_c.size() * 4).is_ok());
            SI_CHECK(vk->copy_from_device(hc_v.data(), *vh, 0, hc_v.size() * 4).is_ok());
            auto vec_mad = [](const std::vector<float>& a, const std::vector<float>& b) {
                float m = 0.0f;
                for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
                return m;
            };
            auto vec_rel = [](const std::vector<float>& a, const std::vector<float>& b) {
                double d2 = 0.0, r2 = 0.0;
                for (std::size_t i = 0; i < a.size(); ++i) {
                    const double df = static_cast<double>(b[i]) - static_cast<double>(a[i]);
                    d2 += df * df; r2 += static_cast<double>(a[i]) * static_cast<double>(a[i]);
                }
                return std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
            };
            const float dx_vk = vec_mad(xu, xv), di_vk = vec_mad(iu, iv), dh = vec_mad(hc_c, hc_v);
            const double rel_vk_x = vec_rel(xu, xv), rel_vk_i = vec_rel(iu, iv);
            const double rel_cpu = vec_rel(xc, xv), rel_cpu_i = vec_rel(ic, iv);
            const char* no_dp4a = std::getenv("SI_VK_DISABLE_DP4A");
            const bool dp4a_off = (no_dp4a && no_dp4a[0] == '1');
            std::cout << "  [parity OK] op_hc_read_fused(HC=" << hc.HC << ",M=" << hc.M
                      << ",prev=" << (hc.with_prev ? 1 : 0) << ") vk_rel x=" << rel_vk_x
                      << " inj=" << rel_vk_i << " h=" << dh << " cpu_rel=" << rel_cpu << "\n";
            if (dp4a_off) {
                SI_CHECK(dx_vk < 1e-5f && di_vk < 1e-5f && dh < 1e-5f && rel_cpu < 3.5e-2);
            } else {
                SI_CHECK(rel_vk_x < 3.5e-2 && rel_vk_i < 3.5e-2 && dh < 1e-5f &&
                         rel_cpu < 3.5e-2 && rel_cpu_i < 3.5e-2);
            }
        }

        // Fused MoE + Shared Expert parity (M=1 with shexp_gate_inp & M=3 without, gelu + accumulate)
        struct ShMoeCase { uint32_t M; bool with_gate_inp, gelu, accum; };
        for (const auto& sc : std::vector<ShMoeCase>{{1u, true, false, false}, {3u, false, true, true}}) {
            const uint32_t M = sc.M, H = 256u, FF = 256u, SFF = 128u, E = 6u, K_top = 2u;
            auto hx = make_random(M * H, 601u + M);
            auto hrl = make_random(M * E, 602u + M);
            auto hout_init = make_random(M * H, 603u + M);
            auto hsgi = make_random(H, 604u + M);
            auto wg = pack_stacked(si::DType::IQ3_XXS, E, FF, H, 605u);
            auto wu = pack_stacked(si::DType::IQ4_XS, E, FF, H, 606u);
            auto wd = pack_stacked(si::DType::IQ4_XS, E, H, FF, 607u);
            auto shg = pack_stacked(si::DType::Q8_0, 1u, SFF, H, 608u);
            auto shu = pack_stacked(si::DType::Q8_0, 1u, SFF, H, 609u);
            auto shd = pack_stacked(si::DType::Q8_0, 1u, H, SFF, 610u);

            auto cx = *cpu->allocate(hx.size() * 4), crl = *cpu->allocate(hrl.size() * 4);
            auto cg = *cpu->allocate(wg.size()), cu = *cpu->allocate(wu.size()), cd = *cpu->allocate(wd.size());
            auto cshg = *cpu->allocate(shg.size()), cshu = *cpu->allocate(shu.size()), cshd = *cpu->allocate(shd.size());
            auto csgi = *cpu->allocate(hsgi.size() * 4), co = *cpu->allocate(hout_init.size() * 4);
            auto csg = *cpu->allocate(static_cast<std::size_t>(M) * SFF * 4), csu = *cpu->allocate(static_cast<std::size_t>(M) * SFF * 4);
            auto cso = *cpu->allocate(static_cast<std::size_t>(M) * H * 4), csc = *cpu->allocate(static_cast<std::size_t>(M) * 4);

            SI_CHECK(cpu->copy_to_device(*cx, 0, hx.data(), hx.size() * 4).is_ok());
            SI_CHECK(cpu->copy_to_device(*crl, 0, hrl.data(), hrl.size() * 4).is_ok());
            SI_CHECK(cpu->copy_to_device(*cg, 0, wg.data(), wg.size()).is_ok());
            SI_CHECK(cpu->copy_to_device(*cu, 0, wu.data(), wu.size()).is_ok());
            SI_CHECK(cpu->copy_to_device(*cd, 0, wd.data(), wd.size()).is_ok());
            SI_CHECK(cpu->copy_to_device(*cshg, 0, shg.data(), shg.size()).is_ok());
            SI_CHECK(cpu->copy_to_device(*cshu, 0, shu.data(), shu.size()).is_ok());
            SI_CHECK(cpu->copy_to_device(*cshd, 0, shd.data(), shd.size()).is_ok());
            SI_CHECK(cpu->copy_to_device(*csgi, 0, hsgi.data(), hsgi.size() * 4).is_ok());
            SI_CHECK(cpu->copy_to_device(*co, 0, hout_init.data(), hout_init.size() * 4).is_ok());

            const si::MoeFusedParams mp_ref{
                .M = M, .H = H, .FF = FF, .num_experts = E, .top_k = K_top,
                .norm_topk_prob = true, .gelu = sc.gelu,
                .gate_dtype = si::DType::IQ3_XXS, .up_dtype = si::DType::IQ4_XS, .down_dtype = si::DType::IQ4_XS,
                .accumulate_out = sc.accum,
            };
            SI_CHECK(cpu->op_moe_fused_ffn(cs, *cx, *crl, *cg, *cu, *cd, *co, mp_ref).is_ok());
            SI_CHECK(cpu->op_gemm(cs, *cx, *cshg, *csg, {.M = M, .N = SFF, .K = H, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok());
            SI_CHECK(cpu->op_gemm(cs, *cx, *cshu, *csu, {.M = M, .N = SFF, .K = H, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok());
            SI_CHECK(cpu->op_silu_mul(cs, *csg, *csu, *csg, {.count = M * SFF, .gelu = sc.gelu}).is_ok());
            SI_CHECK(cpu->op_gemm(cs, *csg, *cshd, *cso, {.M = M, .N = H, .K = SFF, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok());
            if (sc.with_gate_inp) {
                SI_CHECK(cpu->op_gemm(cs, *cx, *csgi, *csc, {.M = M, .N = 1u, .K = H, .trans_b = true, .b_dtype = si::DType::F32}).is_ok());
                SI_CHECK(cpu->op_sigmoid_mul(cs, *csc, *cso, {.rows = M, .cols = H, .scalar_gate = true}).is_ok());
            }
            SI_CHECK(cpu->op_add(cs, *co, *cso, *co, {.count = M * H}).is_ok());

            auto vx = *vk->allocate(hx.size() * 4), vrl = *vk->allocate(hrl.size() * 4);
            auto vg = *vk->allocate(wg.size()), vu = *vk->allocate(wu.size()), vd = *vk->allocate(wd.size());
            auto vshg = *vk->allocate(shg.size()), vshu = *vk->allocate(shu.size()), vshd = *vk->allocate(shd.size());
            auto vsgi = *vk->allocate(hsgi.size() * 4), vo = *vk->allocate(hout_init.size() * 4);
            SI_CHECK(vk->copy_to_device(*vx, 0, hx.data(), hx.size() * 4).is_ok());
            SI_CHECK(vk->copy_to_device(*vrl, 0, hrl.data(), hrl.size() * 4).is_ok());
            SI_CHECK(vk->copy_to_device(*vg, 0, wg.data(), wg.size()).is_ok());
            SI_CHECK(vk->copy_to_device(*vu, 0, wu.data(), wu.size()).is_ok());
            SI_CHECK(vk->copy_to_device(*vd, 0, wd.data(), wd.size()).is_ok());
            SI_CHECK(vk->copy_to_device(*vshg, 0, shg.data(), shg.size()).is_ok());
            SI_CHECK(vk->copy_to_device(*vshu, 0, shu.data(), shu.size()).is_ok());
            SI_CHECK(vk->copy_to_device(*vshd, 0, shd.data(), shd.size()).is_ok());
            SI_CHECK(vk->copy_to_device(*vsgi, 0, hsgi.data(), hsgi.size() * 4).is_ok());
            SI_CHECK(vk->copy_to_device(*vo, 0, hout_init.data(), hout_init.size() * 4).is_ok());

            si::MoeFusedParams mp_vk = mp_ref;
            mp_vk.shexp_ff = SFF;
            mp_vk.shexp_dtype = si::DType::Q8_0;
            SI_CHECK(vk->op_moe_fused_ffn(vs, *vx, *vrl, *vg, *vu, *vd, *vo, mp_vk,
                                          vshg.get(), vshu.get(), vshd.get(),
                                          sc.with_gate_inp ? vsgi.get() : nullptr).is_ok());
            std::vector<float> oc(M * H), ov(M * H);
            SI_CHECK(cpu->copy_from_device(oc.data(), *co, 0, oc.size() * 4).is_ok());
            SI_CHECK(vk->copy_from_device(ov.data(), *vo, 0, ov.size() * 4).is_ok());
            double d2 = 0.0, r2 = 0.0;
            for (std::size_t i = 0; i < oc.size(); ++i) {
                const double diff = static_cast<double>(ov[i]) - static_cast<double>(oc[i]);
                d2 += diff * diff;
                r2 += static_cast<double>(oc[i]) * static_cast<double>(oc[i]);
            }
            const double rel = std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
            std::cout << "  [parity OK] op_moe_fused_ffn+shexp(M=" << M
                      << ",gate_inp=" << (sc.with_gate_inp ? 1 : 0)
                      << ",gelu=" << (sc.gelu ? 1 : 0) << ") rel_l2=" << rel << "\n";
            SI_CHECK(rel < 2.5e-2);
        }
        // Non-multiple-of-16 FF/H MoE tail parity (exercises specialized moe_wg_y=8 on Intel Xe & wg_y=4 on AMD/NV)
        {
            const uint32_t M = 5u, H = 256u, FF = 256u, E = 4u, Ktop = 2u;
            auto hx  = make_random(M * H, 731u);
            auto hrl = make_random(M * E, 732u);
            auto hgf = make_random(E * FF * H, 733u);
            auto huf = make_random(E * FF * H, 734u);
            auto hdf = make_random(E * H * FF, 735u);
            auto pack_q8 = [](const std::vector<float>& src, uint32_t rows, uint32_t cols) {
                const std::size_t rb = si::dtype_nbytes(si::DType::Q8_0, cols);
                std::vector<uint8_t> dst(static_cast<std::size_t>(rows) * rb);
                for (uint32_t r = 0u; r < rows; ++r) {
                    si::quantize_row_q8_0(src.data() + static_cast<std::size_t>(r) * cols, dst.data() + static_cast<std::size_t>(r) * rb, cols);
                }
                return dst;
            };
            auto hgq = pack_q8(hgf, E * FF, H);
            auto huq = pack_q8(huf, E * FF, H);
            auto hdq = pack_q8(hdf, E * H, FF);
            auto cx = *cpu->allocate(hx.size() * 4), crl = *cpu->allocate(hrl.size() * 4);
            auto cg = *cpu->allocate(hgq.size()), cu = *cpu->allocate(huq.size()), cd = *cpu->allocate(hdq.size()), co = *cpu->allocate(M * H * 4);
            auto vx = *vk->allocate(hx.size() * 4), vrl = *vk->allocate(hrl.size() * 4);
            auto vg = *vk->allocate(hgq.size()), vu = *vk->allocate(huq.size()), vd = *vk->allocate(hdq.size()), vo = *vk->allocate(M * H * 4);
            SI_CHECK(cpu->copy_to_device(*cx, 0, hx.data(), hx.size() * 4).is_ok());
            SI_CHECK(cpu->copy_to_device(*crl, 0, hrl.data(), hrl.size() * 4).is_ok());
            SI_CHECK(cpu->copy_to_device(*cg, 0, hgq.data(), hgq.size()).is_ok());
            SI_CHECK(cpu->copy_to_device(*cu, 0, huq.data(), huq.size()).is_ok());
            SI_CHECK(cpu->copy_to_device(*cd, 0, hdq.data(), hdq.size()).is_ok());
            SI_CHECK(vk->copy_to_device(*vx, 0, hx.data(), hx.size() * 4).is_ok());
            SI_CHECK(vk->copy_to_device(*vrl, 0, hrl.data(), hrl.size() * 4).is_ok());
            SI_CHECK(vk->copy_to_device(*vg, 0, hgq.data(), hgq.size()).is_ok());
            SI_CHECK(vk->copy_to_device(*vu, 0, huq.data(), huq.size()).is_ok());
            SI_CHECK(vk->copy_to_device(*vd, 0, hdq.data(), hdq.size()).is_ok());
            const si::MoeFusedParams mp{.M = M, .H = H, .FF = FF, .num_experts = E, .top_k = Ktop,
                                        .norm_topk_prob = true, .gelu = false,
                                        .gate_dtype = si::DType::Q8_0, .up_dtype = si::DType::Q8_0, .down_dtype = si::DType::Q8_0};
            SI_CHECK(cpu->op_moe_fused_ffn(cs, *cx, *crl, *cg, *cu, *cd, *co, mp).is_ok());
            SI_CHECK(vk->op_moe_fused_ffn(vs, *vx, *vrl, *vg, *vu, *vd, *vo, mp).is_ok());
            std::vector<float> oc(M * H), ov(M * H);
            SI_CHECK(cpu->copy_from_device(oc.data(), *co, 0, oc.size() * 4).is_ok());
            SI_CHECK(vk->copy_from_device(ov.data(), *vo, 0, ov.size() * 4).is_ok());
            double d2 = 0.0, r2 = 0.0;
            for (std::size_t i = 0; i < oc.size(); ++i) {
                const double df = static_cast<double>(ov[i]) - static_cast<double>(oc[i]);
                d2 += df * df; r2 += static_cast<double>(oc[i]) * static_cast<double>(oc[i]);
            }
            const double rel = std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
            std::cout << "  [parity OK] op_moe_fused_ffn(Q8_0,M=5,H=256,FF=256,E=4,K=2) rel_l2=" << rel << "\n";
            SI_CHECK(rel < 2.5e-2);
        }
        // DP4A Q8_0 M=11 (SPEC_M=12 tail) & M=13 (gy=2 multi-tile) with odd N=41 & beta=0/0.35
        for (uint32_t Md : {11u, 13u}) {
            const uint32_t Nd = 41u, Kd = 256u;
            auto ha = make_random(Md * Kd, 811u + Md);
            auto hbf = make_random(Nd * Kd, 812u + Md);
            auto hc0 = make_random(Md * Nd, 813u + Md);
            const std::size_t rb = si::dtype_nbytes(si::DType::Q8_0, Kd);
            std::vector<uint8_t> hbq(static_cast<std::size_t>(Nd) * rb);
            for (uint32_t r = 0u; r < Nd; ++r) {
                si::quantize_row_q8_0(hbf.data() + static_cast<std::size_t>(r) * Kd, hbq.data() + static_cast<std::size_t>(r) * rb, Kd);
            }
            auto ca = *cpu->allocate(ha.size() * 4), cb = *cpu->allocate(hbq.size()), cc = *cpu->allocate(hc0.size() * 4);
            auto va = *vk->allocate(ha.size() * 4),  vb = *vk->allocate(hbq.size()),  vc = *vk->allocate(hc0.size() * 4);
            SI_CHECK(cpu->copy_to_device(*ca, 0, ha.data(), ha.size() * 4).is_ok());
            SI_CHECK(cpu->copy_to_device(*cb, 0, hbq.data(), hbq.size()).is_ok());
            SI_CHECK(vk->copy_to_device(*va, 0, ha.data(), ha.size() * 4).is_ok());
            SI_CHECK(vk->copy_to_device(*vb, 0, hbq.data(), hbq.size()).is_ok());
            for (float beta : {0.0f, 0.35f}) {
                SI_CHECK(cpu->copy_to_device(*cc, 0, hc0.data(), hc0.size() * 4).is_ok());
                SI_CHECK(vk->copy_to_device(*vc, 0, hc0.data(), hc0.size() * 4).is_ok());
                const si::GemmParams gp{.M = Md, .N = Nd, .K = Kd, .trans_b = true, .alpha = 0.85f, .beta = beta, .b_dtype = si::DType::Q8_0};
                SI_CHECK(cpu->op_gemm(cs, *ca, *cb, *cc, gp).is_ok());
                SI_CHECK(vk->op_gemm(vs, *va, *vb, *vc, gp).is_ok());
                std::vector<float> oc(Md * Nd), ov(Md * Nd);
                SI_CHECK(cpu->copy_from_device(oc.data(), *cc, 0, oc.size() * 4).is_ok());
                SI_CHECK(vk->copy_from_device(ov.data(), *vc, 0, ov.size() * 4).is_ok());
                double d2 = 0.0, r2 = 0.0;
                for (std::size_t i = 0; i < oc.size(); ++i) {
                    const double df = static_cast<double>(ov[i]) - static_cast<double>(oc[i]);
                    d2 += df * df; r2 += static_cast<double>(oc[i]) * static_cast<double>(oc[i]);
                }
                const double rel = std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
                std::cout << "  [parity OK] op_gemm(q8_0,M=" << Md << ",N=41,beta=" << (beta == 0.0f ? "0" : "0.35") << ") rel_l2=" << rel << "\n";
                SI_CHECK(rel < 1.5e-2);
            }
        }
        // Small-N F32 GEMV routing (N=1, 5, M=8, trans_b -> gemm_dense_gemv instead of 64x64 tiled gemm.comp)
        for (uint32_t Ns : {1u, 5u}) {
            const uint32_t Ms = 8u, Ks = 256u;
            auto ha = make_random(Ms * Ks, 701u + Ns);
            auto hb = make_random(Ns * Ks, 702u + Ns);
            auto hc0 = make_random(Ms * Ns, 703u + Ns);
            auto ca = *cpu->allocate(ha.size() * 4), cb = *cpu->allocate(hb.size() * 4), cc = *cpu->allocate(hc0.size() * 4);
            auto va = *vk->allocate(ha.size() * 4),  vb = *vk->allocate(hb.size() * 4),  vc = *vk->allocate(hc0.size() * 4);
            SI_CHECK(cpu->copy_to_device(*ca, 0, ha.data(), ha.size() * 4).is_ok());
            SI_CHECK(cpu->copy_to_device(*cb, 0, hb.data(), hb.size() * 4).is_ok());
            SI_CHECK(vk->copy_to_device(*va, 0, ha.data(), ha.size() * 4).is_ok());
            SI_CHECK(vk->copy_to_device(*vb, 0, hb.data(), hb.size() * 4).is_ok());
            for (float beta : {0.0f, 0.35f}) {
                SI_CHECK(cpu->copy_to_device(*cc, 0, hc0.data(), hc0.size() * 4).is_ok());
                SI_CHECK(vk->copy_to_device(*vc, 0, hc0.data(), hc0.size() * 4).is_ok());
                const si::GemmParams gp{.M = Ms, .N = Ns, .K = Ks, .trans_b = true, .alpha = 0.75f, .beta = beta, .b_dtype = si::DType::F32};
                SI_CHECK(cpu->op_gemm(cs, *ca, *cb, *cc, gp).is_ok());
                SI_CHECK(vk->op_gemm(vs, *va, *vb, *vc, gp).is_ok());
                std::vector<float> oc(Ms * Ns), ov(Ms * Ns);
                SI_CHECK(cpu->copy_from_device(oc.data(), *cc, 0, oc.size() * 4).is_ok());
                SI_CHECK(vk->copy_from_device(ov.data(), *vc, 0, ov.size() * 4).is_ok());
                float md = 0.0f;
                for (std::size_t i = 0; i < oc.size(); ++i) md = std::max(md, std::fabs(oc[i] - ov[i]));
                std::cout << "  [parity OK] op_gemm(f32,M=8,N=" << Ns << ",beta=" << (beta == 0.0f ? "0" : "0.35") << ") max_diff=" << md << "\n";
                SI_CHECK(md < 1e-4f);
            }
        }
        // DP4A MoE regression: all-IQ4_XS (M=7, gelu, acc=1) and IQ3_XXS+IQ4_XS (M=3, acc=1)
        for (uint32_t Mm : {3u, 7u}) {
            const uint32_t Hm = 256u, FFm = 256u, Em = 4u, Km = 2u;
            auto hx = make_random(Mm * Hm, 911u + Mm);
            auto hrl = make_random(Mm * Em, 912u + Mm);
            auto ho0 = make_random(Mm * Hm, 916u + Mm);
            auto pack_iq = [](si::DType dt, uint32_t rows, uint32_t cols, uint32_t seed) {
                const std::size_t rb = si::dtype_nbytes(dt, cols);
                std::vector<uint8_t> out(static_cast<std::size_t>(rows) * rb);
                uint32_t s = seed * 2654435761u + 17u;
                for (auto& b : out) { s = s * 1664525u + 1013904223u; b = static_cast<uint8_t>((s >> 24) & 0xFFu); }
                const std::size_t nb = cols / 256u;
                const std::size_t bs = (dt == si::DType::IQ3_XXS) ? 98u : 136u;
                const uint16_t d16 = si::f32_to_f16(0.015f);
                for (std::size_t r = 0; r < rows; ++r)
                    for (std::size_t b = 0; b < nb; ++b)
                        std::memcpy(out.data() + r * rb + b * bs, &d16, 2);
                return out;
            };
            const si::DType gdt = (Mm == 7u) ? si::DType::IQ4_XS : si::DType::IQ3_XXS;
            auto hgq = pack_iq(gdt, Em * FFm, Hm, 913u + Mm);
            auto huq = pack_iq(si::DType::IQ4_XS, Em * FFm, Hm, 914u + Mm);
            auto hdq = pack_iq(si::DType::IQ4_XS, Em * Hm, FFm, 915u + Mm);

            auto cx = *cpu->allocate(hx.size() * 4), crl = *cpu->allocate(hrl.size() * 4);
            auto cg = *cpu->allocate(hgq.size()), cu = *cpu->allocate(huq.size()), cd = *cpu->allocate(hdq.size()), co = *cpu->allocate(ho0.size() * 4);
            auto vx = *vk->allocate(hx.size() * 4), vrl = *vk->allocate(hrl.size() * 4);
            auto vg = *vk->allocate(hgq.size()), vu = *vk->allocate(huq.size()), vd = *vk->allocate(hdq.size()), vo = *vk->allocate(ho0.size() * 4);
            SI_CHECK(cpu->copy_to_device(*cx, 0, hx.data(), hx.size() * 4).is_ok());
            SI_CHECK(cpu->copy_to_device(*crl, 0, hrl.data(), hrl.size() * 4).is_ok());
            SI_CHECK(cpu->copy_to_device(*cg, 0, hgq.data(), hgq.size()).is_ok());
            SI_CHECK(cpu->copy_to_device(*cu, 0, huq.data(), huq.size()).is_ok());
            SI_CHECK(cpu->copy_to_device(*cd, 0, hdq.data(), hdq.size()).is_ok());
            SI_CHECK(cpu->copy_to_device(*co, 0, ho0.data(), ho0.size() * 4).is_ok());
            SI_CHECK(vk->copy_to_device(*vx, 0, hx.data(), hx.size() * 4).is_ok());
            SI_CHECK(vk->copy_to_device(*vrl, 0, hrl.data(), hrl.size() * 4).is_ok());
            SI_CHECK(vk->copy_to_device(*vg, 0, hgq.data(), hgq.size()).is_ok());
            SI_CHECK(vk->copy_to_device(*vu, 0, huq.data(), huq.size()).is_ok());
            SI_CHECK(vk->copy_to_device(*vd, 0, hdq.data(), hdq.size()).is_ok());
            SI_CHECK(vk->copy_to_device(*vo, 0, ho0.data(), ho0.size() * 4).is_ok());

            const si::MoeFusedParams mp{
                .M = Mm, .H = Hm, .FF = FFm, .num_experts = Em, .top_k = Km,
                .norm_topk_prob = true, .gelu = (Mm == 7u),
                .gate_dtype = gdt, .up_dtype = si::DType::IQ4_XS, .down_dtype = si::DType::IQ4_XS,
                .accumulate_out = true
            };
            SI_CHECK(cpu->op_moe_fused_ffn(cs, *cx, *crl, *cg, *cu, *cd, *co, mp).is_ok());
            SI_CHECK(vk->op_moe_fused_ffn(vs, *vx, *vrl, *vg, *vu, *vd, *vo, mp).is_ok());
            std::vector<float> oc(Mm * Hm), ov(Mm * Hm);
            SI_CHECK(cpu->copy_from_device(oc.data(), *co, 0, oc.size() * 4).is_ok());
            SI_CHECK(vk->copy_from_device(ov.data(), *vo, 0, ov.size() * 4).is_ok());
            double d2 = 0.0, r2 = 0.0;
            for (std::size_t i = 0; i < oc.size(); ++i) {
                const double df = static_cast<double>(ov[i]) - static_cast<double>(oc[i]);
                d2 += df * df; r2 += static_cast<double>(oc[i]) * static_cast<double>(oc[i]);
            }
            const double rel = std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
            std::cout << "  [parity OK] op_moe_fused_ffn(dp4a,M=" << Mm << ",gelu=" << (Mm == 7u ? 1 : 0) << ",acc=1) rel_l2=" << rel << "\n";
            SI_CHECK(rel < 2.0e-2);
        }
        // DP4A Q4_K / Q5_K / Q6_K GEMV (M=1,3) & prefill (M=11 SPEC_M=12 tail, M=13 gy=2) with odd N=41, K=768 (3 blocks) & beta=0/0.35
        for (si::DType kdt : {si::DType::Q4_K, si::DType::Q5_K, si::DType::Q6_K}) {
            for (uint32_t Mk : {1u, 3u, 11u, 13u}) {
                const uint32_t Nk = 41u, Kk = 768u;
                auto ha = make_random(Mk * Kk, 961u + Mk + static_cast<uint32_t>(kdt));
                auto hbf = make_random(Nk * Kk, 962u + Mk + static_cast<uint32_t>(kdt));
                auto hc0 = make_random(Mk * Nk, 963u + Mk + static_cast<uint32_t>(kdt));
                const std::size_t rb = si::dtype_nbytes(kdt, Kk);
                std::vector<uint8_t> hbq(static_cast<std::size_t>(Nk) * rb);
                for (uint32_t r = 0u; r < Nk; ++r) {
                    const float* row = hbf.data() + static_cast<std::size_t>(r) * Kk;
                    uint8_t* dst = hbq.data() + static_cast<std::size_t>(r) * rb;
                    if (kdt == si::DType::Q4_K) {
                        si::quantize_row_q4_k(row, dst, Kk);
                    } else if (kdt == si::DType::Q6_K) {
                        si::quantize_row_q6_k(row, dst, Kk);
                    } else {
                        const uint16_t d16 = si::f32_to_f16(0.02f), dm16 = si::f32_to_f16(0.01f);
                        for (uint32_t b = 0u; b < Kk / 256u; ++b) {
                            uint8_t* p = dst + b * 176u;
                            std::memcpy(p, &d16, 2); std::memcpy(p + 2, &dm16, 2);
                            for (uint32_t i = 4u; i < 176u; ++i) p[i] = static_cast<uint8_t>((r * 31u + b * 17u + i * 7u + Mk) & 0xFFu);
                        }
                    }
                }
                auto ca = *cpu->allocate(ha.size() * 4), cb = *cpu->allocate(hbq.size()), cc = *cpu->allocate(hc0.size() * 4);
                auto va = *vk->allocate(ha.size() * 4),  vb = *vk->allocate(hbq.size()),  vc = *vk->allocate(hc0.size() * 4);
                SI_CHECK(cpu->copy_to_device(*ca, 0, ha.data(), ha.size() * 4).is_ok());
                SI_CHECK(cpu->copy_to_device(*cb, 0, hbq.data(), hbq.size()).is_ok());
                SI_CHECK(vk->copy_to_device(*va, 0, ha.data(), ha.size() * 4).is_ok());
                SI_CHECK(vk->copy_to_device(*vb, 0, hbq.data(), hbq.size()).is_ok());
                for (float beta : {0.0f, 0.35f}) {
                    SI_CHECK(cpu->copy_to_device(*cc, 0, hc0.data(), hc0.size() * 4).is_ok());
                    SI_CHECK(vk->copy_to_device(*vc, 0, hc0.data(), hc0.size() * 4).is_ok());
                    const si::GemmParams gp{.M = Mk, .N = Nk, .K = Kk, .trans_b = true, .alpha = 0.85f, .beta = beta, .b_dtype = kdt};
                    SI_CHECK(cpu->op_gemm(cs, *ca, *cb, *cc, gp).is_ok());
                    SI_CHECK(vk->op_gemm(vs, *va, *vb, *vc, gp).is_ok());
                    std::vector<float> oc(Mk * Nk), ov(Mk * Nk);
                    SI_CHECK(cpu->copy_from_device(oc.data(), *cc, 0, oc.size() * 4).is_ok());
                    SI_CHECK(vk->copy_from_device(ov.data(), *vc, 0, ov.size() * 4).is_ok());
                    double d2 = 0.0, r2 = 0.0;
                    for (std::size_t i = 0; i < oc.size(); ++i) {
                        const double df = static_cast<double>(ov[i]) - static_cast<double>(oc[i]);
                        d2 += df * df; r2 += static_cast<double>(oc[i]) * static_cast<double>(oc[i]);
                    }
                    const double rel = std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
                    std::cout << "  [parity OK] op_gemm(" << si::dtype_name(kdt) << ",M=" << Mk << ",N=41,beta=" << (beta == 0.0f ? "0" : "0.35") << ") rel_l2=" << rel << "\n";
                    SI_CHECK(rel < 1.5e-2);
                }
            }
        }
    }

        // Grouped-by-expert DP4A MoE prefill parity (batch-8 tasks: cnt=1..8 & >8 multi-task splits,
        // preselected_topk with masked eid=-1, mixed IQ3_XXS gate + IQ4_XS up/down, and non-mult-32 Q8_0 rows).
        auto fill_moe_mat = [](si::DType dt, uint32_t rows, uint32_t cols, uint32_t seed,
                               const std::vector<float>& src_f, uint8_t* dst) {
            const std::size_t rb = si::dtype_nbytes(dt, cols);
            if (dt == si::DType::Q8_0) {
                for (uint32_t r = 0u; r < rows; ++r) si::quantize_row_q8_0(src_f.data() + r * cols, dst + r * rb, cols);
            } else if (dt == si::DType::Q6_K) {
                for (uint32_t r = 0u; r < rows; ++r) si::quantize_row_q6_k(src_f.data() + r * cols, dst + r * rb, cols);
            } else if (dt == si::DType::Q4_K || dt == si::DType::Q5_K) {
                const uint32_t bsz = (dt == si::DType::Q5_K) ? 176u : 144u;
                const uint32_t nb = cols / 256u;
                const uint16_t d16 = si::f32_to_f16(0.015f), dm16 = si::f32_to_f16(0.008f);
                for (uint32_t r = 0u; r < rows; ++r) {
                    for (uint32_t b = 0u; b < nb; ++b) {
                        uint8_t* qp = dst + static_cast<std::size_t>(r) * rb + b * bsz;
                        std::memcpy(qp, &d16, 2);
                        std::memcpy(qp + 2, &dm16, 2);
                        for (uint32_t i = 4u; i < bsz; ++i) {
                            qp[i] = static_cast<uint8_t>((seed * 37u + r * 31u + b * 17u + i * 7u) & 0xFFu);
                        }
                    }
                }
            } else {
                const std::size_t eb = static_cast<std::size_t>(rows) * rb;
                for (std::size_t i = 0; i < eb; ++i) {
                    dst[i] = static_cast<uint8_t>((seed * 53u + i * 17u + 11u) & 0xFFu);
                }
                const uint32_t nb = cols / 256u;
                const uint32_t bsz = static_cast<uint32_t>(rb / nb);
                const uint16_t d16 = si::f32_to_f16(0.015f);
                for (uint32_t r = 0u; r < rows; ++r) {
                    for (uint32_t b = 0u; b < nb; ++b) {
                        std::memcpy(dst + static_cast<std::size_t>(r) * rb + b * bsz, &d16, 2);
                    }
                }
            }
        };
        for (int tc = 0; tc < 8; ++tc) {
            const uint32_t Mg  = (tc == 0) ? 17u : ((tc == 7) ? 2u : ((tc == 4) ? 11u : ((tc == 2) ? 9u : 13u)));
            const uint32_t Hg  = (tc == 4) ? 352u : ((tc >= 5) ? 512u : 256u);
            const uint32_t FFg = (tc == 4) ? 288u : 256u;
            const uint32_t Eg = 6u, Kg = 3u;
            const bool is_masked = (tc == 2 || tc == 3);
            const bool use_gelu = (tc == 1 || tc == 3 || tc == 5);
            const bool acc_out = (tc != 0 && tc != 4 && tc != 6);
            const si::DType gdt = (tc == 1 || tc == 4) ? si::DType::Q8_0
                                : ((tc == 5 || tc == 7) ? si::DType::Q4_K : si::DType::IQ3_XXS);
            const si::DType udt = (tc == 1 || tc == 4) ? si::DType::Q8_0
                                : ((tc == 5 || tc == 7) ? si::DType::Q5_K
                                : ((tc == 6) ? si::DType::Q4_K : ((tc == 3) ? si::DType::IQ4_XS : si::DType::IQ3_XXS)));
            const si::DType ddt = (tc == 1 || tc == 4) ? si::DType::Q8_0
                                : ((tc == 5 || tc == 7) ? si::DType::Q6_K
                                : ((tc == 6) ? si::DType::Q5_K : si::DType::IQ4_XS));
            auto hx = make_random(Mg * Hg, 1101u + static_cast<uint32_t>(tc));
            auto ho0 = make_random(Mg * Hg, 1102u + static_cast<uint32_t>(tc));
            const std::size_t g_eb = static_cast<std::size_t>(FFg) * si::dtype_nbytes(gdt, Hg);
            const std::size_t u_eb = static_cast<std::size_t>(FFg) * si::dtype_nbytes(udt, Hg);
            const std::size_t d_eb = static_cast<std::size_t>(Hg) * si::dtype_nbytes(ddt, FFg);
            std::vector<uint8_t> hg(Eg * g_eb), hu(Eg * u_eb), hd(Eg * d_eb);
            for (uint32_t e = 0u; e < Eg; ++e) {
                auto fg = make_random(FFg * Hg, 1200u + e * 3u + static_cast<uint32_t>(tc));
                auto fu = make_random(FFg * Hg, 1201u + e * 3u + static_cast<uint32_t>(tc));
                auto fd = make_random(Hg * FFg, 1202u + e * 3u + static_cast<uint32_t>(tc));
                fill_moe_mat(gdt, FFg, Hg, e * 3u + 1u + static_cast<uint32_t>(tc), fg, hg.data() + e * g_eb);
                fill_moe_mat(udt, FFg, Hg, e * 3u + 2u + static_cast<uint32_t>(tc), fu, hu.data() + e * u_eb);
                fill_moe_mat(ddt, Hg, FFg, e * 3u + 3u + static_cast<uint32_t>(tc), fd, hd.data() + e * d_eb);
            }
            auto cx = *cpu->allocate(hx.size() * 4), cg = *cpu->allocate(hg.size()), cu = *cpu->allocate(hu.size()), cd = *cpu->allocate(hd.size()), co = *cpu->allocate(ho0.size() * 4);
            auto vx = *vk->allocate(hx.size() * 4),  vg = *vk->allocate(hg.size()),  vu = *vk->allocate(hu.size()),  vd = *vk->allocate(hd.size()),  vo = *vk->allocate(ho0.size() * 4);
            SI_CHECK(cpu->copy_to_device(*cx, 0, hx.data(), hx.size() * 4).is_ok());
            SI_CHECK(cpu->copy_to_device(*cg, 0, hg.data(), hg.size()).is_ok());
            SI_CHECK(cpu->copy_to_device(*cu, 0, hu.data(), hu.size()).is_ok());
            SI_CHECK(cpu->copy_to_device(*cd, 0, hd.data(), hd.size()).is_ok());
            SI_CHECK(cpu->copy_to_device(*co, 0, ho0.data(), ho0.size() * 4).is_ok());
            SI_CHECK(vk->copy_to_device(*vx, 0, hx.data(), hx.size() * 4).is_ok());
            SI_CHECK(vk->copy_to_device(*vg, 0, hg.data(), hg.size()).is_ok());
            SI_CHECK(vk->copy_to_device(*vu, 0, hu.data(), hu.size()).is_ok());
            SI_CHECK(vk->copy_to_device(*vd, 0, hd.data(), hd.size()).is_ok());
            SI_CHECK(vk->copy_to_device(*vo, 0, ho0.data(), ho0.size() * 4).is_ok());

            si::MoeFusedParams mp{
                .M = Mg, .H = Hg, .FF = FFg, .num_experts = Eg, .top_k = Kg,
                .norm_topk_prob = !is_masked, .gelu = use_gelu,
                .gate_dtype = gdt, .up_dtype = udt, .down_dtype = ddt,
                .preselected_topk = is_masked, .accumulate_out = acc_out
            };
            if (is_masked) {
                // Force a mix of masked (-1), single-token, multi-token, and >4-token (expert 0) assignments.
                std::vector<int32_t> tids(Mg * Kg);
                std::vector<float> tw(Mg * Kg);
                for (uint32_t m = 0u; m < Mg; ++m) {
                    if (tc == 3) {
                        // Batch-8 boundary stress: exp 0 = 11 tokens (8+3), exp 1 = 7 tokens, exp 2 = 5 tokens, exp 5 = 1 token.
                        tids[m * Kg + 0u] = (m == 4u || m == 9u) ? -1 : 0;
                        tids[m * Kg + 1u] = (m < 7u) ? 1 : ((m < 12u) ? 2 : -1);
                        tids[m * Kg + 2u] = (m == 0u) ? 5 : ((m == 3u || m == 8u) ? 3 : -1);
                    } else {
                        tids[m * Kg + 0u] = (m == 4u) ? -1 : 0;              // expert 0 gets 8 tokens (exact batch-8)
                        tids[m * Kg + 1u] = (m % 3u == 0u) ? -1 : int32_t((m % 4u) + 1u);
                        tids[m * Kg + 2u] = (m == 0u) ? 5 : -1;              // expert 5 gets 1 token
                    }
                    tw[m * Kg + 0u] = 0.5f; tw[m * Kg + 1u] = 0.35f; tw[m * Kg + 2u] = 0.15f;
                }
                auto ci = *cpu->allocate(tids.size() * 4), cw = *cpu->allocate(tw.size() * 4);
                auto vi = *vk->allocate(tids.size() * 4),  vw = *vk->allocate(tw.size() * 4);
                SI_CHECK(cpu->copy_to_device(*ci, 0, tids.data(), tids.size() * 4).is_ok());
                SI_CHECK(cpu->copy_to_device(*cw, 0, tw.data(), tw.size() * 4).is_ok());
                SI_CHECK(vk->copy_to_device(*vi, 0, tids.data(), tids.size() * 4).is_ok());
                SI_CHECK(vk->copy_to_device(*vw, 0, tw.data(), tw.size() * 4).is_ok());
                SI_CHECK(cpu->op_moe_fused_ffn(cs, *cx, *ci, *cg, *cu, *cd, *co, mp, nullptr, nullptr, nullptr, nullptr, cw.get()).is_ok());
                SI_CHECK(vk->op_moe_fused_ffn(vs, *vx, *vi, *vg, *vu, *vd, *vo, mp, nullptr, nullptr, nullptr, nullptr, vw.get()).is_ok());
            } else {
                // Skewed router logits so expert 0/1 exceed 4 tokens (multiple tasks) while others hit 1..3 tokens.
                auto hr = make_random(Mg * Eg, 1103u + static_cast<uint32_t>(tc));
                for (uint32_t m = 0u; m < Mg; ++m) {
                    hr[m * Eg + 0u] += 3.0f;
                    if (m < 9u) hr[m * Eg + 1u] += 2.2f;
                }
                auto cr = *cpu->allocate(hr.size() * 4), vr = *vk->allocate(hr.size() * 4);
                SI_CHECK(cpu->copy_to_device(*cr, 0, hr.data(), hr.size() * 4).is_ok());
                SI_CHECK(vk->copy_to_device(*vr, 0, hr.data(), hr.size() * 4).is_ok());
                SI_CHECK(cpu->op_moe_fused_ffn(cs, *cx, *cr, *cg, *cu, *cd, *co, mp).is_ok());
                SI_CHECK(vk->op_moe_fused_ffn(vs, *vx, *vr, *vg, *vu, *vd, *vo, mp).is_ok());
            }
            std::vector<float> oc(Mg * Hg), ov(Mg * Hg);
            SI_CHECK(cpu->copy_from_device(oc.data(), *co, 0, oc.size() * 4).is_ok());
            SI_CHECK(vk->copy_from_device(ov.data(), *vo, 0, ov.size() * 4).is_ok());
            double d2 = 0.0, r2 = 0.0;
            for (std::size_t i = 0; i < oc.size(); ++i) {
                const double df = static_cast<double>(ov[i]) - static_cast<double>(oc[i]);
                d2 += df * df; r2 += static_cast<double>(oc[i]) * static_cast<double>(oc[i]);
            }
            const double rel = std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
            std::cout << "  [parity OK] op_moe_fused_ffn(grouped_dp4a,tc=" << tc << ",M=" << Mg
                      << ",dt=" << si::dtype_name(gdt) << ",masked=" << (is_masked ? 1 : 0) << ") rel_l2=" << rel << "\n";
            SI_CHECK(rel < 2.0e-2);
        }

        // 18. Multi-row dense subgroup GEMV prefill (SPEC_M=8, gy>1, small-N router/GDN shapes M=23, N=64/256)
        for (const uint32_t N_d : {64u, 256u}) {
            const uint32_t M_d = 23u, K_d = 256u;
            for (const si::DType dt_d : {si::DType::F32, si::DType::F16, si::DType::BF16, si::DType::FP8_E4M3}) {
                for (const float beta_d : {0.0f, 0.35f}) {
                    auto ha = make_random(M_d * K_d, 1201u + N_d + static_cast<uint32_t>(dt_d));
                    auto hc0 = make_random(M_d * N_d, 1202u + N_d);
                    auto hb_f32 = make_random(N_d * K_d, 1203u + N_d + static_cast<uint32_t>(dt_d));
                    std::vector<uint8_t> hb_bytes(si::dtype_nbytes(dt_d, static_cast<std::size_t>(N_d) * K_d));
                    if (dt_d == si::DType::F32) {
                        std::memcpy(hb_bytes.data(), hb_f32.data(), hb_bytes.size());
                    } else if (dt_d == si::DType::F16) {
                        auto* dst = reinterpret_cast<uint16_t*>(hb_bytes.data());
                        for (std::size_t i = 0; i < hb_f32.size(); ++i) dst[i] = si::f32_to_f16(hb_f32[i]);
                    } else if (dt_d == si::DType::BF16) {
                        auto* dst = reinterpret_cast<uint16_t*>(hb_bytes.data());
                        for (std::size_t i = 0; i < hb_f32.size(); ++i) {
                            uint32_t u; std::memcpy(&u, &hb_f32[i], 4);
                            dst[i] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
                        }
                    } else {
                        for (std::size_t i = 0; i < hb_f32.size(); ++i) hb_bytes[i] = si::f32_to_fp8_e4m3(hb_f32[i]);
                    }
                    auto ca = *cpu->allocate(ha.size() * 4), cb = *cpu->allocate(hb_bytes.size()), cc = *cpu->allocate(hc0.size() * 4);
                    auto va = *vk->allocate(ha.size() * 4),  vb = *vk->allocate(hb_bytes.size()),  vc = *vk->allocate(hc0.size() * 4);
                    SI_CHECK(cpu->copy_to_device(*ca, 0, ha.data(), ha.size() * 4).is_ok());
                    SI_CHECK(cpu->copy_to_device(*cb, 0, hb_bytes.data(), hb_bytes.size()).is_ok());
                    SI_CHECK(cpu->copy_to_device(*cc, 0, hc0.data(), hc0.size() * 4).is_ok());
                    SI_CHECK(vk->copy_to_device(*va, 0, ha.data(), ha.size() * 4).is_ok());
                    SI_CHECK(vk->copy_to_device(*vb, 0, hb_bytes.data(), hb_bytes.size()).is_ok());
                    SI_CHECK(vk->copy_to_device(*vc, 0, hc0.data(), hc0.size() * 4).is_ok());
                    si::GemmParams gp{.M = M_d, .N = N_d, .K = K_d, .trans_b = true, .alpha = 0.75f, .beta = beta_d, .b_dtype = dt_d};
                    SI_CHECK(vk->op_gemm(vs, *va, *vb, *vc, gp).is_ok());
                    std::vector<float> ov(M_d * N_d), b_deq(K_d);
                    SI_CHECK(vk->copy_from_device(ov.data(), *vc, 0, ov.size() * 4).is_ok());
                    const std::size_t rb_d = si::dtype_nbytes(dt_d, K_d);
                    double d2 = 0.0, r2 = 0.0;
                    float md = 0.0f;
                    for (uint32_t n = 0u; n < N_d; ++n) {
                        si::dequantize_row(dt_d, hb_bytes.data() + static_cast<std::size_t>(n) * rb_d, b_deq.data(), K_d);
                        for (uint32_t m = 0u; m < M_d; ++m) {
                            double acc = 0.0;
                            for (uint32_t k = 0u; k < K_d; ++k) acc += static_cast<double>(ha[m * K_d + k]) * b_deq[k];
                            const float ref = 0.75f * static_cast<float>(acc) + beta_d * hc0[m * N_d + n];
                            const float got = ov[m * N_d + n];
                            const double df = static_cast<double>(got) - static_cast<double>(ref);
                            d2 += df * df; r2 += static_cast<double>(ref) * static_cast<double>(ref);
                            md = std::max(md, std::fabs(got - ref));
                        }
                    }
                    const double rel = std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
                    const char* no_wmma = std::getenv("SI_VK_DISABLE_WMMA");
                    const bool wmma_off = (no_wmma && no_wmma[0] == '1');
                    if (wmma_off) SI_CHECK(md < 1e-4f);
                    else          SI_CHECK(rel < 5e-3);
                }
            }
            std::cout << "  [parity OK] op_gemm(dense_mrow,M=23,N=" << N_d << ",f32/f16/bf16/fp8,beta=0/0.35)\n";
        }

        // 19. Vulkan native op_gdn_step parity vs CPU (Qwen4 GDN M=1/13 + snap + NemoChonk GDP R=3 M=7)
        {
            struct VkGdnCase {
                const char* name;
                uint32_t seq, nk, nv, hk, hv, R;
                bool sep_za, gate_before_norm, sigmoid_gate, with_snap;
                float decay_min;
            };
            for (const auto& gc : std::vector<VkGdnCase>{
                    {"gdn_m1_hk128",  1u,  2u, 4u, 128u, 128u, 1u, false, false, false, false, 0.0f},
                    {"gdn_m13_snap", 13u,  2u, 4u, 128u, 128u, 1u, false, false, true,  true,  0.0f},
                    {"gdn_m5_oddh",   5u,  3u, 6u, 128u, 128u, 1u, false, false, false, false, 0.0f},
                    {"gdp_r3_m7_64",  7u,  2u, 4u,  64u,  64u, 3u, true,  true,  false, true, -2.0f}}) {
                const uint32_t ck = 4u;
                const uint32_t qdim = gc.nk * gc.hk;
                const uint32_t vdim = gc.nv * gc.hv;
                const uint32_t cdim = (1u + gc.R) * qdim + gc.R * vdim;
                const uint32_t qkvz_stride = gc.sep_za ? cdim : (cdim + vdim);
                const uint32_t ba_stride   = gc.sep_za ? (gc.R * gc.nv) : ((gc.R + 1u) * gc.nv);
                std::mt19937 rngg(2026101u + gc.seq * 31u + gc.R * 7u);
                std::uniform_real_distribution<float> gd(-0.4f, 0.4f);
                auto mk = [&](std::size_t n, float bias = 0.0f, float sc = 1.0f) {
                    std::vector<float> v(n);
                    for (auto& x : v) x = bias + gd(rngg) * sc;
                    return v;
                };
                auto h_qkvz = mk(static_cast<std::size_t>(gc.seq) * qkvz_stride);
                auto h_zsep = mk(static_cast<std::size_t>(gc.seq) * vdim);
                auto h_ba   = mk(static_cast<std::size_t>(gc.seq) * ba_stride);
                auto h_asep = mk(static_cast<std::size_t>(gc.seq) * gc.nv);
                auto h_cw   = mk(static_cast<std::size_t>(cdim) * ck);
                auto h_alog = mk(gc.nv, -0.5f, 0.3f);
                auto h_dtb  = mk(gc.nv, -0.2f, 0.2f);
                auto h_nw   = mk(gc.gate_before_norm ? vdim : gc.hv, 0.9f, 0.2f);
                auto h_cs0  = mk(static_cast<std::size_t>(cdim) * (ck - 1u), 0.0f, 0.2f);
                auto h_ss0  = mk(static_cast<std::size_t>(gc.nv) * gc.hv * gc.hk, 0.0f, 0.1f);
                const std::size_t snap_c_n = static_cast<std::size_t>(gc.seq) * cdim * (ck - 1u);
                const std::size_t snap_s_n = static_cast<std::size_t>(gc.seq) * gc.nv * gc.hv * gc.hk;

                auto run_gdn = [&](si::Device& dev, bool want_snap, std::vector<float>& out, std::vector<float>& cs_out,
                                   std::vector<float>& ss_out, std::vector<float>& sc_out, std::vector<float>& ssnp_out) -> bool {
                    auto& st = dev.default_stream();
                    auto bqkvz = *dev.allocate(h_qkvz.size() * 4);
                    auto bzsep = *dev.allocate(h_zsep.size() * 4);
                    auto bba   = *dev.allocate(h_ba.size() * 4);
                    auto basep = *dev.allocate(h_asep.size() * 4);
                    auto bcw   = *dev.allocate(h_cw.size() * 4);
                    auto balog = *dev.allocate(h_alog.size() * 4);
                    auto bdtb  = *dev.allocate(h_dtb.size() * 4);
                    auto bnw   = *dev.allocate(h_nw.size() * 4);
                    auto bcs   = *dev.allocate(h_cs0.size() * 4);
                    auto bss   = *dev.allocate(h_ss0.size() * 4);
                    auto bout  = *dev.allocate(static_cast<std::size_t>(gc.seq) * vdim * 4);
                    auto bsc   = want_snap ? *dev.allocate(snap_c_n * 4) : si::BufferPtr{};
                    auto bssnp = want_snap ? *dev.allocate(snap_s_n * 4) : si::BufferPtr{};
                    SI_CHECK(dev.copy_to_device(*bqkvz, 0, h_qkvz.data(), h_qkvz.size() * 4).is_ok());
                    SI_CHECK(dev.copy_to_device(*bzsep, 0, h_zsep.data(), h_zsep.size() * 4).is_ok());
                    SI_CHECK(dev.copy_to_device(*bba,   0, h_ba.data(),   h_ba.size() * 4).is_ok());
                    SI_CHECK(dev.copy_to_device(*basep, 0, h_asep.data(), h_asep.size() * 4).is_ok());
                    SI_CHECK(dev.copy_to_device(*bcw,   0, h_cw.data(),   h_cw.size() * 4).is_ok());
                    SI_CHECK(dev.copy_to_device(*balog, 0, h_alog.data(), h_alog.size() * 4).is_ok());
                    SI_CHECK(dev.copy_to_device(*bdtb,  0, h_dtb.data(),  h_dtb.size() * 4).is_ok());
                    SI_CHECK(dev.copy_to_device(*bnw,   0, h_nw.data(),   h_nw.size() * 4).is_ok());
                    SI_CHECK(dev.copy_to_device(*bcs,   0, h_cs0.data(),  h_cs0.size() * 4).is_ok());
                    SI_CHECK(dev.copy_to_device(*bss,   0, h_ss0.data(),  h_ss0.size() * 4).is_ok());
                    si::GdnGpuParams gp{
                        .seq_len = gc.seq, .conv_dim = cdim, .conv_kernel = ck,
                        .n_k_heads = gc.nk, .n_v_heads = gc.nv, .head_k_dim = gc.hk, .head_v_dim = gc.hv,
                        .qkvz_stride = qkvz_stride, .ba_stride = ba_stride,
                        .norm_eps = 1e-6f, .a_is_neg_exp = true, .sigmoid_gate = gc.sigmoid_gate,
                        .tiled_v_heads = false, .householder_count = gc.R, .decay_min = gc.decay_min,
                        .gate_before_norm = gc.gate_before_norm
                    };
                    si::Status rst = dev.op_gdn_step(st, *bqkvz, gc.sep_za ? bzsep.get() : nullptr,
                                                     *bba, gc.sep_za ? basep.get() : nullptr,
                                                     *bcw, balog.get(), bdtb.get(), bnw.get(),
                                                     *bcs, *bss, *bout, gp,
                                                     want_snap ? bsc.get() : nullptr,
                                                     want_snap ? bssnp.get() : nullptr);
                    if (!rst.is_ok()) return false;
                    out.resize(static_cast<std::size_t>(gc.seq) * vdim);
                    cs_out.resize(h_cs0.size());
                    ss_out.resize(h_ss0.size());
                    SI_CHECK(dev.copy_from_device(out.data(), *bout, 0, out.size() * 4).is_ok());
                    SI_CHECK(dev.copy_from_device(cs_out.data(), *bcs, 0, cs_out.size() * 4).is_ok());
                    SI_CHECK(dev.copy_from_device(ss_out.data(), *bss, 0, ss_out.size() * 4).is_ok());
                    if (want_snap) {
                        sc_out.resize(snap_c_n);
                        ssnp_out.resize(snap_s_n);
                        SI_CHECK(dev.copy_from_device(sc_out.data(), *bsc, 0, sc_out.size() * 4).is_ok());
                        SI_CHECK(dev.copy_from_device(ssnp_out.data(), *bssnp, 0, ssnp_out.size() * 4).is_ok());
                    }
                    return true;
                };
                std::vector<float> co, ccs, css, csc, cssn, vo, vcs, vss, vsc, vssn;
                SI_CHECK(run_gdn(*cpu, false, co, ccs, css, csc, cssn));
                if (gc.with_snap && gc.seq > 1u) {
                    // Build CPU reference snapshots by running seq_len single-token steps.
                    csc.resize(snap_c_n); cssn.resize(snap_s_n);
                    auto& cst = cpu->default_stream();
                    auto bcs1 = *cpu->allocate(h_cs0.size() * 4), bss1 = *cpu->allocate(h_ss0.size() * 4);
                    auto bcw1 = *cpu->allocate(h_cw.size() * 4), balog1 = *cpu->allocate(h_alog.size() * 4);
                    auto bdtb1 = *cpu->allocate(h_dtb.size() * 4), bnw1 = *cpu->allocate(h_nw.size() * 4);
                    auto bq1 = *cpu->allocate(qkvz_stride * 4), bz1 = *cpu->allocate(vdim * 4);
                    auto bba1 = *cpu->allocate(ba_stride * 4), ba1 = *cpu->allocate(gc.nv * 4);
                    auto bo1 = *cpu->allocate(vdim * 4);
                    SI_CHECK(cpu->copy_to_device(*bcs1, 0, h_cs0.data(), h_cs0.size() * 4).is_ok());
                    SI_CHECK(cpu->copy_to_device(*bss1, 0, h_ss0.data(), h_ss0.size() * 4).is_ok());
                    SI_CHECK(cpu->copy_to_device(*bcw1, 0, h_cw.data(), h_cw.size() * 4).is_ok());
                    SI_CHECK(cpu->copy_to_device(*balog1, 0, h_alog.data(), h_alog.size() * 4).is_ok());
                    SI_CHECK(cpu->copy_to_device(*bdtb1, 0, h_dtb.data(), h_dtb.size() * 4).is_ok());
                    SI_CHECK(cpu->copy_to_device(*bnw1, 0, h_nw.data(), h_nw.size() * 4).is_ok());
                    si::GdnGpuParams gp1{
                        .seq_len = 1u, .conv_dim = cdim, .conv_kernel = ck,
                        .n_k_heads = gc.nk, .n_v_heads = gc.nv, .head_k_dim = gc.hk, .head_v_dim = gc.hv,
                        .qkvz_stride = qkvz_stride, .ba_stride = ba_stride,
                        .norm_eps = 1e-6f, .a_is_neg_exp = true, .sigmoid_gate = gc.sigmoid_gate,
                        .tiled_v_heads = false, .householder_count = gc.R, .decay_min = gc.decay_min,
                        .gate_before_norm = gc.gate_before_norm
                    };
                    for (uint32_t t = 0u; t + 1u < gc.seq; ++t) {
                        SI_CHECK(cpu->copy_to_device(*bq1, 0, h_qkvz.data() + static_cast<std::size_t>(t) * qkvz_stride, qkvz_stride * 4).is_ok());
                        SI_CHECK(cpu->copy_to_device(*bz1, 0, h_zsep.data() + static_cast<std::size_t>(t) * vdim, vdim * 4).is_ok());
                        SI_CHECK(cpu->copy_to_device(*bba1, 0, h_ba.data() + static_cast<std::size_t>(t) * ba_stride, ba_stride * 4).is_ok());
                        SI_CHECK(cpu->copy_to_device(*ba1, 0, h_asep.data() + static_cast<std::size_t>(t) * gc.nv, gc.nv * 4).is_ok());
                        SI_CHECK(cpu->op_gdn_step(cst, *bq1, gc.sep_za ? bz1.get() : nullptr,
                                                  *bba1, gc.sep_za ? ba1.get() : nullptr,
                                                  *bcw1, balog1.get(), bdtb1.get(), bnw1.get(),
                                                  *bcs1, *bss1, *bo1, gp1).is_ok());
                        SI_CHECK(cpu->copy_from_device(csc.data() + static_cast<std::size_t>(t) * h_cs0.size(), *bcs1, 0, h_cs0.size() * 4).is_ok());
                        SI_CHECK(cpu->copy_from_device(cssn.data() + static_cast<std::size_t>(t) * h_ss0.size(), *bss1, 0, h_ss0.size() * 4).is_ok());
                    }
                }
                const char* dis_gdn = std::getenv("SI_VK_DISABLE_GDN");
                const bool gdn_off = (dis_gdn && dis_gdn[0] == '1');
                const bool vk_ok = run_gdn(*vk, gc.with_snap, vo, vcs, vss, vsc, vssn);
                if (gdn_off) {
                    SI_CHECK(!vk_ok);
                } else {
                    SI_CHECK(vk_ok);
                    auto rel = [](const std::vector<float>& a, const std::vector<float>& b, std::size_t n) {
                        double d2 = 0.0, r2 = 0.0;
                        for (std::size_t i = 0; i < n; ++i) {
                            const double df = static_cast<double>(b[i]) - static_cast<double>(a[i]);
                            d2 += df * df; r2 += static_cast<double>(a[i]) * static_cast<double>(a[i]);
                        }
                        return std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
                    };
                    const double ro  = rel(co, vo, co.size());
                    const double rcs = rel(ccs, vcs, ccs.size());
                    const double rss = rel(css, vss, css.size());
                    double rsc = 0.0, rssn = 0.0;
                    if (gc.with_snap && gc.seq > 1u) {
                        rsc  = rel(csc,  vsc,  static_cast<std::size_t>(gc.seq - 1u) * cdim * (ck - 1u));
                        rssn = rel(cssn, vssn, static_cast<std::size_t>(gc.seq - 1u) * gc.nv * gc.hv * gc.hk);
                    }
                    std::cout << "  [parity OK] op_gdn_step(" << gc.name << ") out=" << ro
                              << " cs=" << rcs << " ss=" << rss << " snap=" << std::max(rsc, rssn) << "\n";
                    SI_CHECK(ro < 1e-4 && rcs < 1e-5 && rss < 1e-4 && rsc < 1e-5 && rssn < 1e-4);
                }
            }
        }

        // 20. SIMD8 cooperative SLM activation-cache & (gy,gx) edge-case parity:
        // - Q8_0 M=19, N=41 (col_ok tail), K=320 (nb_pairs=5 odd -> has_p1=false tail of 2-pair SLM!)
        // - Q5_K & Q6_K M=17, N=41 (col_ok tail), K=512 (M > 12 multi-tile + SLM barrier convergence)
        // - op_hc_read_fused(HC=4, M=19, H=128, LR=256) hitting SPEC_M=16 up_mix
        // - grouped DP4A MoE(Q8_0, M=13, H=384 [n_units=12 non-mult-of-16], FF=256 [n_units=8])
        {
            std::mt19937 rng20(10301);
            std::uniform_real_distribution<float> d20(-0.6f, 0.6f);
            auto rel_l2 = [](const std::vector<float>& a, const std::vector<float>& b) {
                double d2 = 0.0, r2 = 0.0;
                for (std::size_t i = 0; i < a.size(); ++i) {
                    const double df = static_cast<double>(b[i]) - static_cast<double>(a[i]);
                    d2 += df * df; r2 += static_cast<double>(a[i]) * static_cast<double>(a[i]);
                }
                return std::sqrt(d2) / std::max(1e-6, std::sqrt(r2));
            };
            // 20a. Q8_0 M=19, N=41, K=320 (odd nb_pairs=5) + Q5_K/Q6_K M=17, N=41, K=512
            struct SlmCase { si::DType dt; const char* name; uint32_t M, N, K; };
            const SlmCase scases[] = {
                {si::DType::Q8_0, "q8_0_odd_pair", 19u, 41u, 320u},
                {si::DType::Q5_K, "q5_k_slm",      17u, 41u, 512u},
                {si::DType::Q6_K, "q6_k_slm",      17u, 41u, 512u},
            };
            for (const auto& sc : scases) {
                std::vector<float> ha(static_cast<std::size_t>(sc.M) * sc.K);
                std::vector<float> hb_f(static_cast<std::size_t>(sc.N) * sc.K);
                for (auto& v : ha) v = d20(rng20);
                for (auto& v : hb_f) v = d20(rng20);
                const std::size_t rb = si::dtype_nbytes(sc.dt, sc.K);
                std::vector<uint8_t> hb_q(static_cast<std::size_t>(sc.N) * rb);
                for (uint32_t n = 0; n < sc.N; ++n) {
                    const float* src = hb_f.data() + static_cast<std::size_t>(n) * sc.K;
                    uint8_t* dst = hb_q.data() + static_cast<std::size_t>(n) * rb;
                    if (sc.dt == si::DType::Q8_0)      si::quantize_row_q8_0(src, dst, sc.K);
                    else if (sc.dt == si::DType::Q5_K) {
                        const uint32_t nb = sc.K / 256u;
                        const uint16_t d16 = si::f32_to_f16(0.02f), dm16 = si::f32_to_f16(0.01f);
                        for (uint32_t b = 0; b < nb; ++b) {
                            uint8_t* qp = dst + b * 176u;
                            std::memcpy(qp, &d16, 2); std::memcpy(qp + 2, &dm16, 2);
                            for (uint32_t i = 4; i < 176u; ++i) qp[i] = static_cast<uint8_t>((n * 31u + b * 17u + i * 7u) & 0xFFu);
                        }
                    }
                    else                               si::quantize_row_q6_k(src, dst, sc.K);
                }
                auto ba_c = *cpu->allocate(ha.size() * 4), bb_c = *cpu->allocate(hb_q.size()), bc_c = *cpu->allocate(static_cast<std::size_t>(sc.M) * sc.N * 4);
                auto ba_v = *vk->allocate(ha.size() * 4),  bb_v = *vk->allocate(hb_q.size()),  bc_v = *vk->allocate(static_cast<std::size_t>(sc.M) * sc.N * 4);
                SI_CHECK(cpu->copy_to_device(*ba_c, 0, ha.data(), ha.size() * 4).is_ok());
                SI_CHECK(cpu->copy_to_device(*bb_c, 0, hb_q.data(), hb_q.size()).is_ok());
                SI_CHECK(vk->copy_to_device(*ba_v, 0, ha.data(), ha.size() * 4).is_ok());
                SI_CHECK(vk->copy_to_device(*bb_v, 0, hb_q.data(), hb_q.size()).is_ok());
                for (float beta : {0.0f, 0.35f}) {
                    std::vector<float> hc0(static_cast<std::size_t>(sc.M) * sc.N, 0.25f);
                    SI_CHECK(cpu->copy_to_device(*bc_c, 0, hc0.data(), hc0.size() * 4).is_ok());
                    SI_CHECK(vk->copy_to_device(*bc_v, 0, hc0.data(), hc0.size() * 4).is_ok());
                    si::GemmParams gp{.M = sc.M, .N = sc.N, .K = sc.K, .trans_b = true, .alpha = 0.85f, .beta = beta, .b_dtype = sc.dt};
                    SI_CHECK(cpu->op_gemm(cs, *ba_c, *bb_c, *bc_c, gp).is_ok());
                    SI_CHECK(vk->op_gemm(vs, *ba_v, *bb_v, *bc_v, gp).is_ok());
                    SI_CHECK(vk->synchronize().is_ok());
                    std::vector<float> rc(hc0.size()), rv(hc0.size());
                    SI_CHECK(cpu->copy_from_device(rc.data(), *bc_c, 0, rc.size() * 4).is_ok());
                    SI_CHECK(vk->copy_from_device(rv.data(), *bc_v, 0, rv.size() * 4).is_ok());
                    const double err = rel_l2(rc, rv);
                    std::cout << "  [parity OK] op_gemm(" << sc.name << ",M=" << sc.M << ",N=" << sc.N
                              << ",K=" << sc.K << ",beta=" << beta << ") rel_l2=" << err << "\n";
                    SI_CHECK(err < 2e-2);
                }
            }

            // 20b. op_hc_read_fused exercising pre-quantized SPEC_M=4/8/12/16, multi-tile M=37, tiled LR=384 (>256),
            // paired-c, odd-HC, and fused hc_norm_q8 (H<=1024, H=1280 v0+v1, H=2560 streaming, prev_write)
            struct HcCase { uint32_t HC, H, LR, M; bool has_prev; };
            for (const HcCase& tc : {HcCase{4u, 128u, 256u, 4u, false},  HcCase{4u, 128u, 256u, 19u, false},
                                     HcCase{4u, 128u, 256u, 37u, true},  HcCase{3u, 128u, 256u, 19u, false},
                                     HcCase{4u, 160u, 384u, 19u, true},  HcCase{8u, 72u, 384u, 19u, false},
                                     HcCase{3u, 192u, 384u, 37u, false},
                                     HcCase{2u, 1280u, 64u, 5u, true},   HcCase{2u, 2560u, 64u, 5u, true}}) {
                const uint32_t M = tc.M, H = tc.H, HC = tc.HC, LR = tc.LR, HN = HC * H, N_dn = LR + HC;
                std::vector<float> hh(static_cast<std::size_t>(M) * HN), hwn(HN), hdn_f(static_cast<std::size_t>(N_dn) * HN), hup_f(static_cast<std::size_t>(HN) * LR);
                std::vector<float> hpy(static_cast<std::size_t>(M) * H), hpi(static_cast<std::size_t>(M) * HC);
                for (auto& v : hh) v = d20(rng20);
                for (auto& v : hwn) v = 0.8f + 0.2f * d20(rng20);
                for (auto& v : hdn_f) v = d20(rng20) * 0.25f;
                for (auto& v : hup_f) v = d20(rng20) * 0.25f;
                for (auto& v : hpy) v = d20(rng20) * 0.5f;
                for (auto& v : hpi) v = 0.5f + 0.25f * d20(rng20);
                const std::size_t rb_dn = si::dtype_nbytes(si::DType::Q8_0, HN);
                const std::size_t rb_up = si::dtype_nbytes(si::DType::Q8_0, LR);
                std::vector<uint8_t> hdn_q(static_cast<std::size_t>(N_dn) * rb_dn), hup_q(static_cast<std::size_t>(HN) * rb_up);
                for (uint32_t n = 0; n < N_dn; ++n) si::quantize_row_q8_0(hdn_f.data() + static_cast<std::size_t>(n) * HN, hdn_q.data() + static_cast<std::size_t>(n) * rb_dn, HN);
                for (uint32_t n = 0; n < HN; ++n)   si::quantize_row_q8_0(hup_f.data() + static_cast<std::size_t>(n) * LR, hup_q.data() + static_cast<std::size_t>(n) * rb_up, LR);
                si::HcParams hp{.tokens = M, .hidden_dim = H, .hc_count = HC, .low_rank = LR, .eps = 1e-6f, .add_one = tc.has_prev,
                                .down_inj_dtype = si::DType::Q8_0, .up_dtype = si::DType::Q8_0};
                auto bh_v = *vk->allocate(hh.size() * 4), bwn_v = *vk->allocate(hwn.size() * 4);
                auto bdn_v = *vk->allocate(hdn_q.size()), bup_v = *vk->allocate(hup_q.size());
                auto bpy_v = *vk->allocate(hpy.size() * 4), bpi_v = *vk->allocate(hpi.size() * 4);
                auto bx_v = *vk->allocate(static_cast<std::size_t>(M) * H * 4), binj_v = *vk->allocate(static_cast<std::size_t>(M) * HC * 4);
                SI_CHECK(vk->copy_to_device(*bh_v, 0, hh.data(), hh.size() * 4).is_ok());
                SI_CHECK(vk->copy_to_device(*bwn_v, 0, hwn.data(), hwn.size() * 4).is_ok());
                SI_CHECK(vk->copy_to_device(*bdn_v, 0, hdn_q.data(), hdn_q.size()).is_ok());
                SI_CHECK(vk->copy_to_device(*bup_v, 0, hup_q.data(), hup_q.size()).is_ok());
                SI_CHECK(vk->copy_to_device(*bpy_v, 0, hpy.data(), hpy.size() * 4).is_ok());
                SI_CHECK(vk->copy_to_device(*bpi_v, 0, hpi.data(), hpi.size() * 4).is_ok());
                auto st_hc = vk->op_hc_read_fused(vs, *bh_v, tc.has_prev ? bpy_v.get() : nullptr,
                                                  tc.has_prev ? bpi_v.get() : nullptr, *bwn_v, *bdn_v, *bup_v, *bx_v, *binj_v, hp);
                if (st_hc.is_ok()) {
                    SI_CHECK(vk->synchronize().is_ok());
                    auto bh_c = *cpu->allocate(hh.size() * 4), bwn_c = *cpu->allocate(hwn.size() * 4);
                    auto bdn_c = *cpu->allocate(hdn_q.size()), bup_c = *cpu->allocate(hup_q.size());
                    auto bpy_c = *cpu->allocate(hpy.size() * 4), bpi_c = *cpu->allocate(hpi.size() * 4);
                    auto bn_c = *cpu->allocate(hh.size() * 4), bli_c = *cpu->allocate(static_cast<std::size_t>(M) * N_dn * 4);
                    auto blo_c = *cpu->allocate(static_cast<std::size_t>(M) * LR * 4), bg_c = *cpu->allocate(hh.size() * 4);
                    auto bx_c = *cpu->allocate(static_cast<std::size_t>(M) * H * 4), binj_c = *cpu->allocate(static_cast<std::size_t>(M) * HC * 4);
                    SI_CHECK(cpu->copy_to_device(*bh_c, 0, hh.data(), hh.size() * 4).is_ok());
                    SI_CHECK(cpu->copy_to_device(*bwn_c, 0, hwn.data(), hwn.size() * 4).is_ok());
                    SI_CHECK(cpu->copy_to_device(*bdn_c, 0, hdn_q.data(), hdn_q.size()).is_ok());
                    SI_CHECK(cpu->copy_to_device(*bup_c, 0, hup_q.data(), hup_q.size()).is_ok());
                    SI_CHECK(cpu->copy_to_device(*bpy_c, 0, hpy.data(), hpy.size() * 4).is_ok());
                    SI_CHECK(cpu->copy_to_device(*bpi_c, 0, hpi.data(), hpi.size() * 4).is_ok());
                    if (tc.has_prev) SI_CHECK(cpu->op_hc_write(cs, *bpy_c, *bpi_c, *bh_c, hp).is_ok());
                    SI_CHECK(cpu->op_hc_norm(cs, *bh_c, *bwn_c, *bn_c, hp).is_ok());
                    SI_CHECK(cpu->op_gemm(cs, *bn_c, *bdn_c, *bli_c, {.M = M, .N = N_dn, .K = HN, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok());
                    SI_CHECK(cpu->op_hc_split_gate(cs, *bli_c, *blo_c, binj_c.get(), hp).is_ok());
                    SI_CHECK(cpu->op_gemm(cs, *blo_c, *bup_c, *bg_c, {.M = M, .N = HN, .K = LR, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok());
                    SI_CHECK(cpu->op_hc_mix(cs, *bn_c, *bg_c, *bx_c, hp).is_ok());
                    std::vector<float> xc(static_cast<std::size_t>(M) * H), xv(xc.size()), ic(static_cast<std::size_t>(M) * HC), iv(ic.size());
                    std::vector<float> hc_out(hh.size()), hv_out(hh.size());
                    SI_CHECK(cpu->copy_from_device(xc.data(), *bx_c, 0, xc.size() * 4).is_ok());
                    SI_CHECK(vk->copy_from_device(xv.data(), *bx_v, 0, xv.size() * 4).is_ok());
                    SI_CHECK(cpu->copy_from_device(ic.data(), *binj_c, 0, ic.size() * 4).is_ok());
                    SI_CHECK(vk->copy_from_device(iv.data(), *binj_v, 0, iv.size() * 4).is_ok());
                    SI_CHECK(cpu->copy_from_device(hc_out.data(), *bh_c, 0, hc_out.size() * 4).is_ok());
                    SI_CHECK(vk->copy_from_device(hv_out.data(), *bh_v, 0, hv_out.size() * 4).is_ok());
                    const double ex = rel_l2(xc, xv), ei = rel_l2(ic, iv), eh = rel_l2(hc_out, hv_out);
                    std::cout << "  [parity OK] op_hc_read_fused(HC=" << HC << ",H=" << H << ",M=" << M << ",prev=" << tc.has_prev
                              << ") x_rel=" << ex << " inj_rel=" << ei << " h_rel=" << eh << "\n";
                    SI_CHECK(ex < 3e-2 && ei < 2e-2 && eh < 1e-5);
                }
            }

            // 20c. Grouped DP4A MoE with H=384 (n_units=12, non-multiple of 16) testing 16-unit SLM tail
            {
                const uint32_t M = 13u, H = 384u, FF = 256u, E = 4u, Ktop = 2u;
                std::vector<float> hx(static_cast<std::size_t>(M) * H), hrl(static_cast<std::size_t>(M) * E);
                for (auto& v : hx) v = d20(rng20);
                for (auto& v : hrl) v = d20(rng20) * 2.0f;
                const std::size_t rb_h = si::dtype_nbytes(si::DType::Q8_0, H);
                const std::size_t rb_f = si::dtype_nbytes(si::DType::Q8_0, FF);
                std::vector<uint8_t> wg(static_cast<std::size_t>(E) * FF * rb_h), wu(wg.size()), wd(static_cast<std::size_t>(E) * H * rb_f);
                std::vector<float> tmp_h(H), tmp_f(FF);
                for (uint32_t e = 0; e < E; ++e) {
                    for (uint32_t r = 0; r < FF; ++r) {
                        for (auto& v : tmp_h) v = d20(rng20) * 0.3f;
                        si::quantize_row_q8_0(tmp_h.data(), wg.data() + (static_cast<std::size_t>(e) * FF + r) * rb_h, H);
                        for (auto& v : tmp_h) v = d20(rng20) * 0.3f;
                        si::quantize_row_q8_0(tmp_h.data(), wu.data() + (static_cast<std::size_t>(e) * FF + r) * rb_h, H);
                    }
                    for (uint32_t r = 0; r < H; ++r) {
                        for (auto& v : tmp_f) v = d20(rng20) * 0.3f;
                        si::quantize_row_q8_0(tmp_f.data(), wd.data() + (static_cast<std::size_t>(e) * H + r) * rb_f, FF);
                    }
                }
                si::MoeFusedParams mp{.M = M, .H = H, .FF = FF, .num_experts = E, .top_k = Ktop,
                                      .norm_topk_prob = true, .gelu = false,
                                      .gate_dtype = si::DType::Q8_0, .up_dtype = si::DType::Q8_0, .down_dtype = si::DType::Q8_0};
                auto bx_c = *cpu->allocate(hx.size() * 4), br_c = *cpu->allocate(hrl.size() * 4);
                auto bg_c = *cpu->allocate(wg.size()), bu_c = *cpu->allocate(wu.size()), bd_c = *cpu->allocate(wd.size());
                auto bo_c = *cpu->allocate(hx.size() * 4);
                auto bx_v = *vk->allocate(hx.size() * 4), br_v = *vk->allocate(hrl.size() * 4);
                auto bg_v = *vk->allocate(wg.size()), bu_v = *vk->allocate(wu.size()), bd_v = *vk->allocate(wd.size());
                auto bo_v = *vk->allocate(hx.size() * 4);
                SI_CHECK(cpu->copy_to_device(*bx_c, 0, hx.data(), hx.size() * 4).is_ok());
                SI_CHECK(cpu->copy_to_device(*br_c, 0, hrl.data(), hrl.size() * 4).is_ok());
                SI_CHECK(cpu->copy_to_device(*bg_c, 0, wg.data(), wg.size()).is_ok());
                SI_CHECK(cpu->copy_to_device(*bu_c, 0, wu.data(), wu.size()).is_ok());
                SI_CHECK(cpu->copy_to_device(*bd_c, 0, wd.data(), wd.size()).is_ok());
                SI_CHECK(vk->copy_to_device(*bx_v, 0, hx.data(), hx.size() * 4).is_ok());
                SI_CHECK(vk->copy_to_device(*br_v, 0, hrl.data(), hrl.size() * 4).is_ok());
                SI_CHECK(vk->copy_to_device(*bg_v, 0, wg.data(), wg.size()).is_ok());
                SI_CHECK(vk->copy_to_device(*bu_v, 0, wu.data(), wu.size()).is_ok());
                SI_CHECK(vk->copy_to_device(*bd_v, 0, wd.data(), wd.size()).is_ok());
                SI_CHECK(cpu->op_moe_fused_ffn(cs, *bx_c, *br_c, *bg_c, *bu_c, *bd_c, *bo_c, mp).is_ok());
                SI_CHECK(vk->op_moe_fused_ffn(vs, *bx_v, *br_v, *bg_v, *bu_v, *bd_v, *bo_v, mp).is_ok());
                SI_CHECK(vk->synchronize().is_ok());
                std::vector<float> rc(hx.size()), rv(hx.size());
                SI_CHECK(cpu->copy_from_device(rc.data(), *bo_c, 0, rc.size() * 4).is_ok());
                SI_CHECK(vk->copy_from_device(rv.data(), *bo_v, 0, rv.size() * 4).is_ok());
                const double em = rel_l2(rc, rv);
                std::cout << "  [parity OK] op_moe_fused_ffn(grouped_slm_tail,M=13,H=384,FF=256) rel_l2=" << em << "\n";
                SI_CHECK(em < 2e-2);
            }
        }

        // 21. FlashAttention-2 prefill Br=8xBc=4 (F32 KV) + Br=4xBc=4 (F16 KV) parity at seq_q=13, hd=256:
        // Exercises non-multiple-of-8 q_valid tail lanes in pipe_attention_prefill_f32_ and SPEC_KV_F32=0 general path.
        {
            const uint32_t seq_q = 13u, seq_kv = 21u, nh = 4u, nkvh = 2u, hd = 256u;
            auto hq = make_random(seq_q * nh * hd, 211);
            auto hk = make_random(seq_kv * nkvh * hd, 212);
            auto hv = make_random(seq_kv * nkvh * hd, 213);
            std::vector<float> oc(hq.size()), ov(hq.size());
            auto cq = *cpu->allocate(hq.size() * 4), ck = *cpu->allocate(hk.size() * 4),
                 cv = *cpu->allocate(hv.size() * 4), co = *cpu->allocate(oc.size() * 4);
            auto vq = *vk->allocate(hq.size() * 4), vk_b = *vk->allocate(hk.size() * 4),
                 vv = *vk->allocate(hv.size() * 4), vo = *vk->allocate(ov.size() * 4);
            SI_CHECK(cpu->copy_to_device(*cq, 0, hq.data(), hq.size() * 4).is_ok());
            SI_CHECK(cpu->copy_to_device(*ck, 0, hk.data(), hk.size() * 4).is_ok());
            SI_CHECK(cpu->copy_to_device(*cv, 0, hv.data(), hv.size() * 4).is_ok());
            SI_CHECK(vk->copy_to_device(*vq, 0, hq.data(), hq.size() * 4).is_ok());
            SI_CHECK(vk->copy_to_device(*vk_b, 0, hk.data(), hk.size() * 4).is_ok());
            SI_CHECK(vk->copy_to_device(*vv, 0, hv.data(), hv.size() * 4).is_ok());
            si::AttentionParams ap{.seq_q = seq_q, .seq_kv = seq_kv, .n_heads = nh, .n_kv_heads = nkvh,
                                   .head_dim = hd, .pos_offset = 8u, .scale = 0.0f, .causal = true,
                                   .kv_dtype = si::KVDType::F32};
            SI_CHECK(cpu->op_attention(cs, *cq, *ck, *cv, *co, ap).is_ok());
            SI_CHECK(vk->op_attention(vs, *vq, *vk_b, *vv, *vo, ap).is_ok());
            SI_CHECK(cpu->copy_from_device(oc.data(), *co, 0, oc.size() * 4).is_ok());
            SI_CHECK(vk->copy_from_device(ov.data(), *vo, 0, ov.size() * 4).is_ok());
            SI_CHECK(parity_ok(ov, oc, 1e-4f, "op_attention(prefill_f32_br8,seq_q=13,hd=256)"));

            // Also verify F16 KV general Br=4xBc=4 path at seq_q=13, hd=256
            std::vector<uint16_t> hk16(hk.size()), hv16(hv.size());
            for (std::size_t i = 0; i < hk.size(); ++i) {
                hk16[i] = si::f32_to_f16(hk[i]);
                hv16[i] = si::f32_to_f16(hv[i]);
            }
            auto ck16 = *cpu->allocate(hk16.size() * 2), cv16 = *cpu->allocate(hv16.size() * 2);
            auto vk16 = *vk->allocate(hk16.size() * 2),  vv16 = *vk->allocate(hv16.size() * 2);
            SI_CHECK(cpu->copy_to_device(*ck16, 0, hk16.data(), hk16.size() * 2).is_ok());
            SI_CHECK(cpu->copy_to_device(*cv16, 0, hv16.data(), hv16.size() * 2).is_ok());
            SI_CHECK(vk->copy_to_device(*vk16, 0, hk16.data(), hk16.size() * 2).is_ok());
            SI_CHECK(vk->copy_to_device(*vv16, 0, hv16.data(), hv16.size() * 2).is_ok());
            ap.kv_dtype = si::KVDType::F16;
            SI_CHECK(cpu->op_attention(cs, *cq, *ck16, *cv16, *co, ap).is_ok());
            SI_CHECK(vk->op_attention(vs, *vq, *vk16, *vv16, *vo, ap).is_ok());
            SI_CHECK(cpu->copy_from_device(oc.data(), *co, 0, oc.size() * 4).is_ok());
            SI_CHECK(vk->copy_from_device(ov.data(), *vo, 0, ov.size() * 4).is_ok());
            SI_CHECK(parity_ok(ov, oc, 2e-3f, "op_attention(prefill_f16_br4,seq_q=13,hd=256)"));

            // Also verify I4R (FWHT-rotated quantized KV) on general Br=4xBc=4 prefill path.
            const std::size_t i4r_bytes = static_cast<std::size_t>(seq_kv) * nkvh * si::kv_head_stride_bytes(si::KVDType::I4R, hd);
            auto ck_i4 = *cpu->allocate(i4r_bytes), cv_i4 = *cpu->allocate(i4r_bytes);
            auto vk_i4 = *vk->allocate(i4r_bytes),  vv_i4 = *vk->allocate(i4r_bytes);
            si::KvStoreParams ksp{.seq_q = seq_kv, .n_kv_heads = nkvh, .head_dim = hd,
                                  .dst_pos_offset = 0u, .kv_dtype = si::KVDType::I4R};
            SI_CHECK(cpu->op_kv_store(cs, *ck, *cv, *ck_i4, *cv_i4, ksp).is_ok());
            SI_CHECK(vk->op_kv_store(vs, *vk_b, *vv, *vk_i4, *vv_i4, ksp).is_ok());
            ap.kv_dtype = si::KVDType::I4R;
            SI_CHECK(cpu->op_attention(cs, *cq, *ck_i4, *cv_i4, *co, ap).is_ok());
            SI_CHECK(vk->op_attention(vs, *vq, *vk_i4, *vv_i4, *vo, ap).is_ok());
            SI_CHECK(cpu->copy_from_device(oc.data(), *co, 0, oc.size() * 4).is_ok());
            SI_CHECK(vk->copy_from_device(ov.data(), *vo, 0, ov.size() * 4).is_ok());
            SI_CHECK(parity_ok(ov, oc, 2e-2f, "op_attention(prefill_i4r_br4,seq_q=13,hd=256)"));
        }

        // 21b. Head-dim=512 decode + Split-K parity (F32, F16, and FWHT-rotated I4R):
        // Exercises pipe_attention_512_ and pipe_attention_splitk_512_ (including 2-subgroup
        // local_size_x=32 / MAX_STEPS=16 wg_sum_f32 & fwht_shared on Intel Gen12 SIMD16).
        {
            const uint32_t hd = 512u, nh = 2u, nkvh = 2u; // gqa_ratio=1 guarantees pipe_attention_splitk_512_
            // (a) seq_q=3, seq_kv=19 -> pipe_attention_512_ (F32 + I4R)
            {
                const uint32_t seq_q = 3u, seq_kv = 19u;
                auto hq = make_random(seq_q * nh * hd, 214);
                auto hk = make_random(seq_kv * nkvh * hd, 215);
                auto hv = make_random(seq_kv * nkvh * hd, 216);
                std::vector<float> oc(hq.size()), ov(hq.size());
                auto cq = *cpu->allocate(hq.size() * 4), ck = *cpu->allocate(hk.size() * 4),
                     cv = *cpu->allocate(hv.size() * 4), co = *cpu->allocate(oc.size() * 4);
                auto vq = *vk->allocate(hq.size() * 4), vk_b = *vk->allocate(hk.size() * 4),
                     vv = *vk->allocate(hv.size() * 4), vo = *vk->allocate(ov.size() * 4);
                SI_CHECK(cpu->copy_to_device(*cq, 0, hq.data(), hq.size() * 4).is_ok());
                SI_CHECK(cpu->copy_to_device(*ck, 0, hk.data(), hk.size() * 4).is_ok());
                SI_CHECK(cpu->copy_to_device(*cv, 0, hv.data(), hv.size() * 4).is_ok());
                SI_CHECK(vk->copy_to_device(*vq, 0, hq.data(), hq.size() * 4).is_ok());
                SI_CHECK(vk->copy_to_device(*vk_b, 0, hk.data(), hk.size() * 4).is_ok());
                SI_CHECK(vk->copy_to_device(*vv, 0, hv.data(), hv.size() * 4).is_ok());
                si::AttentionParams ap{.seq_q = seq_q, .seq_kv = seq_kv, .n_heads = nh, .n_kv_heads = nkvh,
                                       .head_dim = hd, .pos_offset = 16u, .scale = 0.0f, .causal = true,
                                       .kv_dtype = si::KVDType::F32};
                SI_CHECK(cpu->op_attention(cs, *cq, *ck, *cv, *co, ap).is_ok());
                SI_CHECK(vk->op_attention(vs, *vq, *vk_b, *vv, *vo, ap).is_ok());
                SI_CHECK(cpu->copy_from_device(oc.data(), *co, 0, oc.size() * 4).is_ok());
                SI_CHECK(vk->copy_from_device(ov.data(), *vo, 0, ov.size() * 4).is_ok());
                SI_CHECK(parity_ok(ov, oc, 1e-4f, "op_attention(hd=512,seq_q=3,f32)"));

                const std::size_t i4r_bytes = static_cast<std::size_t>(seq_kv) * nkvh * si::kv_head_stride_bytes(si::KVDType::I4R, hd);
                auto ck_i4 = *cpu->allocate(i4r_bytes), cv_i4 = *cpu->allocate(i4r_bytes);
                auto vk_i4 = *vk->allocate(i4r_bytes),  vv_i4 = *vk->allocate(i4r_bytes);
                si::KvStoreParams ksp{.seq_q = seq_kv, .n_kv_heads = nkvh, .head_dim = hd,
                                      .dst_pos_offset = 0u, .kv_dtype = si::KVDType::I4R};
                SI_CHECK(cpu->op_kv_store(cs, *ck, *cv, *ck_i4, *cv_i4, ksp).is_ok());
                SI_CHECK(vk->op_kv_store(vs, *vk_b, *vv, *vk_i4, *vv_i4, ksp).is_ok());
                ap.kv_dtype = si::KVDType::I4R;
                SI_CHECK(cpu->op_attention(cs, *cq, *ck_i4, *cv_i4, *co, ap).is_ok());
                SI_CHECK(vk->op_attention(vs, *vq, *vk_i4, *vv_i4, *vo, ap).is_ok());
                SI_CHECK(cpu->copy_from_device(oc.data(), *co, 0, oc.size() * 4).is_ok());
                SI_CHECK(vk->copy_from_device(ov.data(), *vo, 0, ov.size() * 4).is_ok());
                SI_CHECK(parity_ok(ov, oc, 2e-2f, "op_attention(hd=512,seq_q=3,i4r)"));
            }
            // (b) seq_q=1, seq_kv=96 -> pipe_attention_splitk_512_ (F16 + I4R)
            {
                const uint32_t seq_q = 1u, seq_kv = 96u;
                auto hq = make_random(seq_q * nh * hd, 217);
                auto hk = make_random(seq_kv * nkvh * hd, 218);
                auto hv = make_random(seq_kv * nkvh * hd, 219);
                std::vector<float> oc(hq.size()), ov(hq.size());
                auto cq = *cpu->allocate(hq.size() * 4), ck = *cpu->allocate(hk.size() * 4),
                     cv = *cpu->allocate(hv.size() * 4), co = *cpu->allocate(oc.size() * 4);
                auto vq = *vk->allocate(hq.size() * 4), vk_b = *vk->allocate(hk.size() * 4),
                     vv = *vk->allocate(hv.size() * 4), vo = *vk->allocate(ov.size() * 4);
                SI_CHECK(cpu->copy_to_device(*cq, 0, hq.data(), hq.size() * 4).is_ok());
                SI_CHECK(cpu->copy_to_device(*ck, 0, hk.data(), hk.size() * 4).is_ok());
                SI_CHECK(cpu->copy_to_device(*cv, 0, hv.data(), hv.size() * 4).is_ok());
                SI_CHECK(vk->copy_to_device(*vq, 0, hq.data(), hq.size() * 4).is_ok());
                SI_CHECK(vk->copy_to_device(*vk_b, 0, hk.data(), hk.size() * 4).is_ok());
                SI_CHECK(vk->copy_to_device(*vv, 0, hv.data(), hv.size() * 4).is_ok());

                std::vector<uint16_t> hk16(hk.size()), hv16(hv.size());
                for (std::size_t i = 0; i < hk.size(); ++i) {
                    hk16[i] = si::f32_to_f16(hk[i]);
                    hv16[i] = si::f32_to_f16(hv[i]);
                }
                auto ck16 = *cpu->allocate(hk16.size() * 2), cv16 = *cpu->allocate(hv16.size() * 2);
                auto vk16 = *vk->allocate(hk16.size() * 2),  vv16 = *vk->allocate(hv16.size() * 2);
                SI_CHECK(cpu->copy_to_device(*ck16, 0, hk16.data(), hk16.size() * 2).is_ok());
                SI_CHECK(cpu->copy_to_device(*cv16, 0, hv16.data(), hv16.size() * 2).is_ok());
                SI_CHECK(vk->copy_to_device(*vk16, 0, hk16.data(), hk16.size() * 2).is_ok());
                SI_CHECK(vk->copy_to_device(*vv16, 0, hv16.data(), hv16.size() * 2).is_ok());
                si::AttentionParams ap{.seq_q = seq_q, .seq_kv = seq_kv, .n_heads = nh, .n_kv_heads = nkvh,
                                       .head_dim = hd, .pos_offset = seq_kv - 1u, .scale = 0.0f, .causal = true,
                                       .kv_dtype = si::KVDType::F16};
                SI_CHECK(cpu->op_attention(cs, *cq, *ck16, *cv16, *co, ap).is_ok());
                SI_CHECK(vk->op_attention(vs, *vq, *vk16, *vv16, *vo, ap).is_ok());
                SI_CHECK(cpu->copy_from_device(oc.data(), *co, 0, oc.size() * 4).is_ok());
                SI_CHECK(vk->copy_from_device(ov.data(), *vo, 0, ov.size() * 4).is_ok());
                SI_CHECK(parity_ok(ov, oc, 2e-3f, "op_attention(splitk,hd=512,seq_kv=96,f16)"));

                const std::size_t i4r_bytes = static_cast<std::size_t>(seq_kv) * nkvh * si::kv_head_stride_bytes(si::KVDType::I4R, hd);
                auto ck_i4 = *cpu->allocate(i4r_bytes), cv_i4 = *cpu->allocate(i4r_bytes);
                auto vk_i4 = *vk->allocate(i4r_bytes),  vv_i4 = *vk->allocate(i4r_bytes);
                si::KvStoreParams ksp{.seq_q = seq_kv, .n_kv_heads = nkvh, .head_dim = hd,
                                      .dst_pos_offset = 0u, .kv_dtype = si::KVDType::I4R};
                SI_CHECK(cpu->op_kv_store(cs, *ck, *cv, *ck_i4, *cv_i4, ksp).is_ok());
                SI_CHECK(vk->op_kv_store(vs, *vk_b, *vv, *vk_i4, *vv_i4, ksp).is_ok());
                ap.kv_dtype = si::KVDType::I4R;
                SI_CHECK(cpu->op_attention(cs, *cq, *ck_i4, *cv_i4, *co, ap).is_ok());
                SI_CHECK(vk->op_attention(vs, *vq, *vk_i4, *vv_i4, *vo, ap).is_ok());
                SI_CHECK(cpu->copy_from_device(oc.data(), *co, 0, oc.size() * 4).is_ok());
                SI_CHECK(vk->copy_from_device(ov.data(), *vo, 0, ov.size() * 4).is_ok());
                SI_CHECK(parity_ok(ov, oc, 2e-2f, "op_attention(splitk,hd=512,seq_kv=96,i4r)"));
            }
        }

        // 22. M-parallel dense GEMV for N=1 and N=2 across M=19 (e.g. shexp_gate_inp prefill):
        // Covers F32, F16, BF16, FP8_E4M3 with both beta=0 and beta=0.35 across non-multiple-of-8 M.
        {
            const uint32_t M = 19u, K = 256u;
            auto ha = make_random(M * K, 2201);
            auto ca = *cpu->allocate(ha.size() * 4), va = *vk->allocate(ha.size() * 4);
            SI_CHECK(cpu->copy_to_device(*ca, 0, ha.data(), ha.size() * 4).is_ok());
            SI_CHECK(vk->copy_to_device(*va, 0, ha.data(), ha.size() * 4).is_ok());
            const si::DType dts[4] = {si::DType::F32, si::DType::F16, si::DType::BF16, si::DType::FP8_E4M3};
            for (uint32_t N : {1u, 2u}) {
                auto hb_f32 = make_random(N * K, 2210u + N);
                auto hc_init = make_random(M * N, 2220u + N);
                for (si::DType dt : dts) {
                    std::vector<uint8_t> hb_raw;
                    if (dt == si::DType::F32) {
                        hb_raw.resize(hb_f32.size() * 4);
                        std::memcpy(hb_raw.data(), hb_f32.data(), hb_raw.size());
                    } else if (dt == si::DType::F16) {
                        hb_raw.resize(hb_f32.size() * 2);
                        auto* p16 = reinterpret_cast<uint16_t*>(hb_raw.data());
                        for (std::size_t i = 0; i < hb_f32.size(); ++i) p16[i] = si::f32_to_f16(hb_f32[i]);
                    } else if (dt == si::DType::BF16) {
                        hb_raw.resize(hb_f32.size() * 2);
                        auto* p16 = reinterpret_cast<uint16_t*>(hb_raw.data());
                        for (std::size_t i = 0; i < hb_f32.size(); ++i) p16[i] = si::f32_to_bf16(hb_f32[i]);
                    } else {
                        hb_raw.resize(hb_f32.size());
                        for (std::size_t i = 0; i < hb_f32.size(); ++i) hb_raw[i] = si::f32_to_fp8_e4m3(hb_f32[i]);
                    }
                    auto vb = *vk->allocate(hb_raw.size());
                    auto vc = *vk->allocate(hc_init.size() * 4);
                    SI_CHECK(vk->copy_to_device(*vb, 0, hb_raw.data(), hb_raw.size()).is_ok());
                    const std::size_t rb_s = si::dtype_nbytes(dt, K);
                    std::vector<float> b_deq(static_cast<std::size_t>(N) * K);
                    for (uint32_t n = 0; n < N; ++n) {
                        si::dequantize_row(dt, hb_raw.data() + static_cast<std::size_t>(n) * rb_s, b_deq.data() + static_cast<std::size_t>(n) * K, K);
                    }
                    for (float beta : {0.0f, 0.35f}) {
                        SI_CHECK(vk->copy_to_device(*vc, 0, hc_init.data(), hc_init.size() * 4).is_ok());
                        si::GemmParams gp{.M = M, .N = N, .K = K, .trans_b = true, .alpha = 1.0f, .beta = beta, .b_dtype = dt};
                        SI_CHECK(vk->op_gemm(vs, *va, *vb, *vc, gp).is_ok());
                        std::vector<float> rc(M * N), rv(M * N);
                        SI_CHECK(vk->copy_from_device(rv.data(), *vc, 0, rv.size() * 4).is_ok());
                        for (uint32_t m = 0; m < M; ++m) {
                            for (uint32_t n = 0; n < N; ++n) {
                                double acc = 0.0;
                                for (uint32_t k = 0; k < K; ++k) acc += static_cast<double>(ha[m * K + k]) * b_deq[n * K + k];
                                rc[m * N + n] = static_cast<float>(acc) + beta * hc_init[m * N + n];
                            }
                        }
                        SI_CHECK(parity_ok(rv, rc, 1e-4f, "op_gemm(small_n_mpar)"));
                    }
                }
            }
        }

    std::cout << "PASS test_vulkan_parity\n";
    return 0;
}
