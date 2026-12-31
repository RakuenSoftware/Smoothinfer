#include "hal/registry.h"
#include "smoothinfer/quant.h"
#include "smoothinfer/qs.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace si;

namespace {

int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                        \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,      \
                         ##__VA_ARGS__);                                             \
            ++g_failures;                                                            \
        }                                                                            \
    } while (0)

void unset_env_var(const char* name) {
#if defined(_WIN32)
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val);
#else
    setenv(name, val, 1);
#endif
}

void test_tier_parsing_and_policy() {
    QsTier t = QsTier::Off;
    CHECK(parse_qs_tier("qs1", t) && t == QsTier::QS1, "parse qs1");
    CHECK(parse_qs_tier("QS1", t) && t == QsTier::QS1, "parse QS1");
    CHECK(parse_qs_tier("1", t)   && t == QsTier::QS1, "parse 1");
    CHECK(parse_qs_tier("qs2", t) && t == QsTier::QS2, "parse qs2");
    CHECK(parse_qs_tier("qs3", t) && t == QsTier::QS3, "parse qs3");
    CHECK(parse_qs_tier("qs4", t) && t == QsTier::QS4, "parse qs4");
    CHECK(parse_qs_tier("auto", t) && t == QsTier::Auto, "parse auto");
    CHECK(parse_qs_tier("QS-AUTO", t) && t == QsTier::Auto, "parse QS-AUTO");
    CHECK(parse_qs_tier("qs_auto", t) && t == QsTier::Auto, "parse qs_auto");
    CHECK(parse_qs_tier("off", t) && t == QsTier::Off, "parse off");
    CHECK(parse_qs_tier("none", t) && t == QsTier::Off, "parse none");
    CHECK(!parse_qs_tier("qs5", t), "reject qs5");
    CHECK(!parse_qs_tier("", t), "reject empty");

    const QsPolicy p_off  = make_qs_policy(QsTier::Off);
    const QsPolicy p_qs1  = make_qs_policy(QsTier::QS1);
    const QsPolicy p_qs2  = make_qs_policy(QsTier::QS2);
    const QsPolicy p_qs3  = make_qs_policy(QsTier::QS3);
    const QsPolicy p_qs4  = make_qs_policy(QsTier::QS4);
    const QsPolicy p_auto = make_qs_policy(QsTier::Auto);
    const QsPolicy p_ovr  = make_qs_policy(QsTier::Auto, KVDType::F16_INT4_2P, true);

    CHECK(p_off.policy_id == 0u && p_off.kv_dtype == KVDType::F32 && p_off.act_levels == QsActLevels::Default,
          "off defaults");
    CHECK(p_qs1.kv_dtype == KVDType::Q8_NVFP4 && p_qs1.act_levels == QsActLevels::L1 && p_qs1.policy_id != 0u,
          "qs1 defaults");
    CHECK(p_qs2.kv_dtype == KVDType::Q8_NVFP4 && p_qs2.act_levels == QsActLevels::L2,
          "qs2 defaults");
    CHECK(p_qs3.kv_dtype == KVDType::Q8_INT4_J2P && p_qs3.act_levels == QsActLevels::L3,
          "qs3 defaults");
    CHECK(p_qs4.kv_dtype == KVDType::F16_INT4_J2P && p_qs4.act_levels == QsActLevels::L3,
          "qs4 defaults");
    CHECK(p_auto.kv_dtype == KVDType::Q8_INT4_2P && p_auto.act_levels == QsActLevels::Auto,
          "auto defaults");
    CHECK(p_ovr.kv_dtype == KVDType::F16_INT4_2P && p_ovr.act_levels == QsActLevels::Auto && p_ovr.kv_explicit,
          "explicit kv override precedence");
    CHECK(p_qs1.policy_id != p_qs2.policy_id && p_qs2.policy_id != p_qs3.policy_id &&
          p_qs3.policy_id != p_qs4.policy_id && p_qs4.policy_id != p_auto.policy_id &&
          p_auto.policy_id != p_ovr.policy_id,
          "distinct policy ids");
}

void test_level_resolution_and_env_override() {
    unset_env_var("SI_QS_LEVELS");
    unset_env_var("SI_CUDA_NVFP4_GEMM_LEVELS");

    const QsPolicy p_qs1  = make_qs_policy(QsTier::QS1);
    const QsPolicy p_qs2  = make_qs_policy(QsTier::QS2);
    const QsPolicy p_qs3  = make_qs_policy(QsTier::QS3);
    const QsPolicy p_auto = make_qs_policy(QsTier::Auto);
    const QsPolicy p_off  = make_qs_policy(QsTier::Off);

    CHECK(qs_resolve_act_levels(p_qs1, 128, QsGemmRole::FfnDown, 4096) == 1u, "qs1 L1");
    CHECK(qs_resolve_act_levels(p_qs2, 128, QsGemmRole::FfnDown, 4096) == 2u, "qs2 L2");
    CHECK(qs_resolve_act_levels(p_qs3, 128, QsGemmRole::Qkv, 4096) == 3u, "qs3 L3");
    CHECK(qs_resolve_act_levels(p_off, 128, QsGemmRole::Qkv, 4096) == 3u, "off default L3");

    // Auto (C223): decode/verify M<=32 stays L3 for all roles
    CHECK(qs_resolve_act_levels(p_auto, 1, QsGemmRole::Qkv, 4096) == 3u, "auto M=1 Qkv L3");
    CHECK(qs_resolve_act_levels(p_auto, 32, QsGemmRole::FfnGateUp, 4096) == 3u, "auto M=32 GateUp L3");
    // Auto (C223): prefill M>32 uses L2 on NormInput/Qkv/FfnGateUp, L3 on FfnDown/OProj/LmHead/General/large-N
    CHECK(qs_resolve_act_levels(p_auto, 64, QsGemmRole::NormInput, 4096) == 2u, "auto M=64 NormInput L2");
    CHECK(qs_resolve_act_levels(p_auto, 64, QsGemmRole::Qkv, 4096) == 2u, "auto M=64 Qkv L2");
    CHECK(qs_resolve_act_levels(p_auto, 64, QsGemmRole::FfnGateUp, 8192) == 2u, "auto M=64 FfnGateUp L2");
    CHECK(qs_resolve_act_levels(p_auto, 64, QsGemmRole::FfnDown, 4096) == 3u, "auto M=64 FfnDown L3");
    CHECK(qs_resolve_act_levels(p_auto, 64, QsGemmRole::OProj, 4096) == 3u, "auto M=64 OProj L3");
    CHECK(qs_resolve_act_levels(p_auto, 64, QsGemmRole::LmHead, 4096) == 3u, "auto M=64 LmHead L3");
    CHECK(qs_resolve_act_levels(p_auto, 64, QsGemmRole::General, 4096) == 3u, "auto M=64 General L3");
    CHECK(qs_resolve_act_levels(p_auto, 64, QsGemmRole::Qkv, 65536) == 3u, "auto M=64 large-N L3");

    // Explicit per-call level override
    CHECK(qs_resolve_act_levels(p_qs1, 64, QsGemmRole::Qkv, 4096, 3u) == 3u, "explicit level 3 overrides qs1");
    CHECK(qs_resolve_act_levels(p_qs3, 64, QsGemmRole::FfnDown, 4096, 1u) == 1u, "explicit level 1 overrides qs3");

    // Environment debug override
    set_env_var("SI_QS_LEVELS", "2");
    CHECK(qs_resolve_act_levels(p_qs3, 64, QsGemmRole::FfnDown, 4096) == 2u, "SI_QS_LEVELS=2 override");
    CHECK(qs_resolve_max_act_levels(p_qs3) == 2u, "max levels respects SI_QS_LEVELS=2");
    unset_env_var("SI_QS_LEVELS");

    set_env_var("SI_CUDA_NVFP4_GEMM_LEVELS", "auto");
    CHECK(qs_resolve_act_levels(p_qs3, 64, QsGemmRole::Qkv, 4096) == 2u, "legacy env auto Qkv L2");
    CHECK(qs_resolve_act_levels(p_qs3, 64, QsGemmRole::FfnDown, 4096) == 3u, "legacy env auto FfnDown L3");
    unset_env_var("SI_CUDA_NVFP4_GEMM_LEVELS");
}

void test_canonical_int4_codecs() {
    // 1. Signed-magnitude 4-bit nibble round-trip
    for (int32_t q = -7; q <= 7; ++q) {
        const uint8_t nib = qs_sm4_encode(q);
        CHECK(qs_sm4_decode(nib) == q, "sm4 round-trip q=%d got=%d", q, qs_sm4_decode(nib));
    }
    for (int32_t q0 = -7; q0 <= 7; ++q0) {
        for (int32_t q1 = -7; q1 <= 7; ++q1) {
            const uint8_t pk = qs_sm4_pack2(q0, q1);
            int32_t d0 = 0, d1 = 0;
            qs_sm4_unpack2(pk, d0, d1);
            CHECK(d0 == q0 && d1 == q1, "sm4 pack2 (%d,%d) -> (%d,%d)", q0, q1, d0, d1);
        }
    }

    // 2. Bijective radix-15 Shared-2P round-trip across all 225 uniform levels [-112..+112]
    for (int32_t q = -112; q <= 112; ++q) {
        int32_t p0 = 0, p1 = 0;
        qs_shared2p_encode_pair(q, p0, p1);
        const int32_t rec = qs_shared2p_decode_pair(p0, p1);
        CHECK(p0 >= -7 && p0 <= 7 && p1 >= -7 && p1 <= 7 && rec == q,
              "shared2p bijective q=%d -> (%d,%d) -> %d", q, p0, p1, rec);
    }

    // 3. Multi-plane signed-magnitude INT4 activation quantization & dot product
    std::mt19937 rng(20261231u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    constexpr uint32_t kN = 512u;
    std::vector<float> a(kN), b(kN), rec(kN);
    for (uint32_t i = 0; i < kN; ++i) {
        a[i] = nd(rng);
        b[i] = nd(rng);
    }
    // Inject realistic heavy-tailed outliers (like FFN down / Gemma 4)
    a[13] = 18.5f;
    a[177] = -24.0f;
    a[401] = 14.25f;

    double ref_norm2 = 0.0;
    for (float v : a) ref_norm2 += static_cast<double>(v) * v;

    for (uint32_t bs : {16u, 32u, 256u}) {
        double errs[3] = {0.0, 0.0, 0.0};
        for (uint32_t lv = 1u; lv <= 3u; ++lv) {
            const uint32_t nb = kN / bs;
            std::vector<uint8_t> nibs(lv * (kN / 2u), 0u);
            std::vector<float> scs(lv * nb, 0.0f);
            qs_act_quantize_sm4_planes(a.data(), kN, bs, lv, nibs.data(), scs.data());
            qs_act_dequantize_sm4_planes(nibs.data(), scs.data(), kN, bs, lv, rec.data());

            double diff2 = 0.0;
            double dense_dot = 0.0;
            for (uint32_t i = 0; i < kN; ++i) {
                const double d = static_cast<double>(rec[i]) - static_cast<double>(a[i]);
                diff2 += d * d;
                dense_dot += static_cast<double>(rec[i]) * static_cast<double>(b[i]);
            }
            errs[lv - 1u] = std::sqrt(diff2 / ref_norm2);
            const float ref_dot_fn = qs_act_dot_sm4_planes_f32(nibs.data(), scs.data(), b.data(), kN, bs, lv);
            CHECK(std::fabs(static_cast<double>(ref_dot_fn) - dense_dot) < 1e-3,
                  "sm4 dot mismatch bs=%u lv=%u fn=%.6f dense=%.6f", bs, lv, ref_dot_fn, dense_dot);
        }
        std::printf("  [codec] sm4 multi-plane bs=%3u rel_l2: L1=%.6f L2=%.6f L3=%.6f\n",
                    bs, errs[0], errs[1], errs[2]);
        CHECK(errs[0] > errs[1] && errs[1] > errs[2],
              "monotonic multi-plane error bs=%u: L1=%.6f L2=%.6f L3=%.6f", bs, errs[0], errs[1], errs[2]);
        CHECK(errs[2] < (bs <= 32u ? 1.5e-3 : 5e-3), "L3 accuracy bs=%u err=%.6f", bs, errs[2]);
    }

    // 4. Strict-packed incompatibility check on synthetic non-packed caps
    QsBackendCaps fake_caps{};
    fake_caps.supports_packed_int4_kv = false;
    const QsPolicy strict_auto = make_qs_policy(QsTier::Auto, KVDType::F32, false, true);
    const QsResolvedPlan bad_plan = qs_resolve_plan(strict_auto, fake_caps);
    CHECK(!bad_plan.compatible && !bad_plan.packed_kv_native, "strict_packed rejects non-packed caps");
}

void test_live_devices_and_nvfp4_gemm_switching() {
    unset_env_var("SI_QS_LEVELS");
    unset_env_var("SI_CUDA_NVFP4_GEMM_LEVELS");

    DeviceRegistry reg;
    EngineConfig cfg{};
    cfg.probe.run_bandwidth_probe = false;
    cfg.probe.run_compute_probe = false;
    Status st = reg.discover(cfg);
    CHECK(st.is_ok(), "DeviceRegistry::discover failed: %s", st.to_string().c_str());

    const auto devs = reg.devices();
    CHECK(!devs.empty(), "Expected at least one device");

    // Prepare deterministic NVFP4 weight matrix B[N, K] and activation A[M, K]
    constexpr uint32_t M = 64u;
    constexpr uint32_t N = 256u;
    constexpr uint32_t K = 256u;

    std::mt19937 rng(42u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> a_host(static_cast<std::size_t>(M) * K);
    std::vector<float> w_f32(static_cast<std::size_t>(N) * K);
    for (float& v : a_host) v = nd(rng);
    for (float& v : w_f32) v = nd(rng) * 0.5f;
    // Inject heavy-tailed activation outliers to distinguish L1 vs L2/L3 fidelity
    for (uint32_t m = 0; m < M; ++m) {
        a_host[static_cast<std::size_t>(m) * K + (m % K)] = (m & 1u) ? 16.0f : -16.0f;
    }

    const std::size_t w_row_bytes = dtype_nbytes(DType::NVFP4, K);
    std::vector<uint8_t> w_nvfp4(static_cast<std::size_t>(N) * w_row_bytes);
    std::vector<float> w_deq(static_cast<std::size_t>(N) * K);
    for (uint32_t n = 0; n < N; ++n) {
        quantize_row_nvfp4(w_f32.data() + static_cast<std::size_t>(n) * K,
                           w_nvfp4.data() + static_cast<std::size_t>(n) * w_row_bytes, K);
        // Set uniform per-tensor scale d=1.0 across blocks (matching real NVFP4 checkpoints
        // so Blackwell lossless cuBLASLt repack isolates pure activation-level QS fidelity).
        auto* blks = reinterpret_cast<BlockNVFP4*>(w_nvfp4.data() + static_cast<std::size_t>(n) * w_row_bytes);
        for (uint32_t b = 0; b < K / 64u; ++b) blks[b].d = 1.0f;
        dequantize_row(DType::NVFP4, w_nvfp4.data() + static_cast<std::size_t>(n) * w_row_bytes,
                       w_deq.data() + static_cast<std::size_t>(n) * K, K);
    }

    // Exact FP32 reference: C_ref = A @ W_deq^T
    std::vector<float> c_ref(static_cast<std::size_t>(M) * N, 0.0f);
    double ref_norm2 = 0.0;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                acc += static_cast<double>(a_host[static_cast<std::size_t>(m) * K + k]) *
                       static_cast<double>(w_deq[static_cast<std::size_t>(n) * K + k]);
            }
            c_ref[static_cast<std::size_t>(m) * N + n] = static_cast<float>(acc);
            ref_norm2 += acc * acc;
        }
    }

    const QsTier tiers[] = {QsTier::QS1, QsTier::QS2, QsTier::Auto, QsTier::QS3, QsTier::QS4};

    for (Device* dev : devs) {
        if (!dev) continue;
        const auto& info = dev->info();
        if (info.kind == DeviceKind::Npu) continue; // NPU backends have separate contract

        const QsBackendCaps caps = dev->qs_caps();
        CHECK(caps.supports_packed_int4_kv, "%s(%s) should report supports_packed_int4_kv=true",
              info.id.c_str(), info.backend_name.c_str());

        for (QsTier tier : tiers) {
            const QsPolicy pol = make_qs_policy(tier, KVDType::F32, false, true);
            const QsResolvedPlan plan = qs_resolve_plan(pol, caps);
            CHECK(plan.compatible && plan.packed_kv_native,
                  "%s tier=%s strict_packed plan incompatible", info.id.c_str(), qs_tier_name(tier));
            if (tier == QsTier::Auto) {
                std::printf("  [device] %s\n",
                            qs_format_plan_summary(plan, info.id, info.backend_name).c_str());
            }
        }

        if ((info.supported_quants & QuantBit::NVFP4) == 0u) continue;

        auto a_buf = dev->allocate(a_host.size() * sizeof(float), MemDomain::DeviceLocal);
        auto w_buf = dev->allocate(w_nvfp4.size(), MemDomain::DeviceLocal);
        auto c_buf = dev->allocate(c_ref.size() * sizeof(float), MemDomain::DeviceLocal);
        if (!a_buf || !w_buf || !c_buf) {
            CHECK(false, "%s buffer allocation failed", info.id.c_str());
            continue;
        }
        CHECK(dev->copy_to_device(**a_buf, 0, a_host.data(), a_host.size() * sizeof(float)).is_ok(),
              "%s copy A", info.id.c_str());
        CHECK(dev->copy_to_device(**w_buf, 0, w_nvfp4.data(), w_nvfp4.size()).is_ok(),
              "%s copy W", info.id.c_str());

        std::vector<float> c_out(c_ref.size(), 0.0f);
        auto run_case = [&](QsTier tier, QsGemmRole role, bool reuse_a) -> double {
            dev->set_qs_policy(make_qs_policy(tier));
            CHECK(dev->qs_policy().tier == tier, "%s policy sticky check", info.id.c_str());
            GemmParams gp{};
            gp.M = M;
            gp.N = N;
            gp.K = K;
            gp.trans_b = true;
            gp.b_dtype = DType::NVFP4;
            gp.nvfp4_uniform_d = 1.0f;
            gp.reuse_a_preq = reuse_a;
            gp.qs_role = role;
            Status gst = dev->op_gemm(dev->default_stream(), **a_buf, **w_buf, **c_buf, gp);
            CHECK(gst.is_ok(), "%s op_gemm NVFP4 tier=%s failed: %s",
                  info.id.c_str(), qs_tier_name(tier), gst.to_string().c_str());
            if (!gst.is_ok()) return 1e9;
            CHECK(dev->synchronize().is_ok(), "%s sync", info.id.c_str());
            CHECK(dev->copy_from_device(c_out.data(), **c_buf, 0, c_out.size() * sizeof(float)).is_ok(),
                  "%s copy C", info.id.c_str());
            double d2 = 0.0;
            for (std::size_t i = 0; i < c_ref.size(); ++i) {
                CHECK(std::isfinite(c_out[i]), "%s nonfinite C[%zu]", info.id.c_str(), i);
                const double d = static_cast<double>(c_out[i]) - static_cast<double>(c_ref[i]);
                d2 += d * d;
            }
            return std::sqrt(d2 / ref_norm2);
        };

        // Deliberately pass reuse_a_preq=true across policy transitions to verify cache invalidation!
        const double err_qs1  = run_case(QsTier::QS1,  QsGemmRole::Qkv,     false);
        const double err_qs2  = run_case(QsTier::QS2,  QsGemmRole::Qkv,     true);
        const double err_aqkv = run_case(QsTier::Auto, QsGemmRole::Qkv,     true);
        const double err_adn  = run_case(QsTier::Auto, QsGemmRole::FfnDown, true);
        const double err_qs3  = run_case(QsTier::QS3,  QsGemmRole::General, true);

        // Restore Off policy
        dev->set_qs_policy(make_qs_policy(QsTier::Off));

        std::printf("  [gemm %s/%s] NVFP4 rel_l2: QS1=%.6f QS2=%.6f Auto(Qkv)=%.6f Auto(Dn)=%.6f QS3=%.6f\n",
                    info.id.c_str(), info.backend_name.c_str(),
                    err_qs1, err_qs2, err_aqkv, err_adn, err_qs3);

        // QS1 may use 4-bit (E2M1 ~9% rel_l2) or 8-bit (~0.5%) or W4A16 (~0.05%) depending on backend.
        CHECK(err_qs1 < 0.15, "%s QS1 rel_l2 too high: %.6f", info.id.c_str(), err_qs1);
        CHECK(err_qs2 < 0.03, "%s QS2 rel_l2 too high: %.6f", info.id.c_str(), err_qs2);
        CHECK(err_aqkv < 0.03, "%s Auto(Qkv) rel_l2 too high: %.6f", info.id.c_str(), err_aqkv);
        CHECK(err_adn < 0.01, "%s Auto(FfnDown) rel_l2 too high: %.6f", info.id.c_str(), err_adn);
        CHECK(err_qs3 < 0.01, "%s QS3 rel_l2 too high: %.6f", info.id.c_str(), err_qs3);
        // High-precision QS3 / Auto(FfnDown) must never be worse than QS1 (within tiny numerical noise)
        CHECK(err_qs3 <= err_qs1 + 1e-4, "%s QS3 (%.6f) worse than QS1 (%.6f) — possible stale preq cache!",
              info.id.c_str(), err_qs3, err_qs1);
    }
}

} // namespace

int main() {
    std::printf("=== test_qs_core ===\n");
    test_tier_parsing_and_policy();
    test_level_resolution_and_env_override();
    test_canonical_int4_codecs();
    test_live_devices_and_nvfp4_gemm_switching();
    if (g_failures == 0) {
        std::printf("ALL test_qs_core CHECKS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "test_qs_core FAILED (%d failures)\n", g_failures);
    return 1;
}
