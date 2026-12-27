#include <cmath>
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
        for (si::DType dt : {si::DType::Q8_0, si::DType::Q4_K, si::DType::Q6_K, si::DType::NVFP4}) {
            const std::size_t rb = si::dtype_nbytes(dt, K);
            std::vector<uint8_t> wb(static_cast<std::size_t>(N) * rb);
            for (uint32_t n = 0; n < N; ++n) {
                const float* src = hb_f32.data() + n * K;
                uint8_t* dst = wb.data() + n * rb;
                if (dt == si::DType::Q8_0)       si::quantize_row_q8_0(src, dst, K);
                else if (dt == si::DType::Q4_K)  si::quantize_row_q4_k(src, dst, K);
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

    std::cout << "PASS test_vulkan_parity\n";
    return 0;
}
