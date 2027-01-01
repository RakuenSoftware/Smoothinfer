#include "hal/registry.h"
#include "runtime/kv_cache.h"
#include <fstream>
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
    CHECK(parse_qs_tier("qs5", t) && t == QsTier::QS5, "parse qs5");
    CHECK(parse_qs_tier("qs6", t) && t == QsTier::QS6, "parse qs6");
    CHECK(parse_qs_tier("qs8", t) && t == QsTier::QS8, "parse qs8");
    CHECK(parse_qs_tier("qs16", t) && t == QsTier::QS16, "parse qs16");
    CHECK(parse_qs_tier("sk4", t) && t == QsTier::SK4, "parse sk4");
    CHECK(parse_qs_tier("sk5", t) && t == QsTier::SK5, "parse sk5");
    CHECK(parse_qs_tier("sk6", t) && t == QsTier::SK6, "parse sk6");
    CHECK(parse_qs_tier("auto", t) && t == QsTier::Auto, "parse auto");
    CHECK(parse_qs_tier("QS-AUTO", t) && t == QsTier::Auto, "parse QS-AUTO");
    CHECK(parse_qs_tier("qs_auto", t) && t == QsTier::Auto, "parse qs_auto");
    CHECK(parse_qs_tier("off", t) && t == QsTier::Off, "parse off");
    CHECK(parse_qs_tier("none", t) && t == QsTier::Off, "parse none");
    CHECK(!parse_qs_tier("qs7", t), "reject qs7");
    CHECK(!parse_qs_tier("qs9", t), "reject qs9");
    CHECK(!parse_qs_tier("", t), "reject empty");

    const QsPolicy p_off  = make_qs_policy(QsTier::Off);
    const QsPolicy p_qs1  = make_qs_policy(QsTier::QS1);
    const QsPolicy p_qs2  = make_qs_policy(QsTier::QS2);
    const QsPolicy p_qs3  = make_qs_policy(QsTier::QS3);
    const QsPolicy p_qs4  = make_qs_policy(QsTier::QS4);
    const QsPolicy p_qs5  = make_qs_policy(QsTier::QS5);
    const QsPolicy p_qs6  = make_qs_policy(QsTier::QS6);
    const QsPolicy p_qs8  = make_qs_policy(QsTier::QS8);
    const QsPolicy p_qs16 = make_qs_policy(QsTier::QS16);
    const QsPolicy p_auto = make_qs_policy(QsTier::Auto);
    const QsPolicy p_ovr  = make_qs_policy(QsTier::Auto, KVDType::F16_INT8, true);

    CHECK(p_off.policy_id == 0u && p_off.kv_dtype == KVDType::F32 && p_off.act_levels == QsActLevels::Default,
          "off defaults");
    CHECK(p_qs1.kv_dtype == KVDType::Q8_INT4 && p_qs1.act_levels == QsActLevels::L1 && p_qs1.policy_id != 0u,
          "qs1 defaults (q8-int4 + L1)");
    CHECK(p_qs2.kv_dtype == KVDType::Q8_INT4 && p_qs2.act_levels == QsActLevels::L2,
          "qs2 defaults (q8-int4 + L2)");
    CHECK(p_qs3.kv_dtype == KVDType::Q8_INT6 && p_qs3.act_levels == QsActLevels::L3,
          "qs3 defaults (q8-int6 + L3)");
    CHECK(p_qs4.kv_dtype == KVDType::Q8_INT4 && p_qs4.act_levels == QsActLevels::L2,
          "qs4 defaults (q8-int4 + L2)");
    CHECK(p_qs5.kv_dtype == KVDType::Q8_INT5 && p_qs5.act_levels == QsActLevels::Auto,
          "qs5 defaults (q8-int5 + Auto)");
    CHECK(p_qs6.kv_dtype == KVDType::Q8_INT6 && p_qs6.act_levels == QsActLevels::Auto,
          "qs6 defaults (q8-int6 + Auto)");
    CHECK(p_qs8.kv_dtype == KVDType::Q8_INT8 && p_qs8.act_levels == QsActLevels::L3,
          "qs8 defaults (q8-int8 + L3)");
    CHECK(p_qs16.kv_dtype == KVDType::F16_INT8 && p_qs16.act_levels == QsActLevels::L3,
          "qs16 defaults (f16-int8 + L3)");
    CHECK(p_auto.kv_dtype == KVDType::K6_INT6 && p_auto.act_levels == QsActLevels::Auto,
          "auto defaults (sk6 + Auto)");
    CHECK(p_ovr.kv_dtype == KVDType::F16_INT8 && p_ovr.act_levels == QsActLevels::Auto && p_ovr.kv_explicit,
          "explicit kv override precedence");

    // Memory invariants for qs4/qs5/qs6/qs8/qs16 ladder
    const std::size_t i8_128  = kv_k_head_stride_bytes(KVDType::I8, 128u) + kv_v_head_stride_bytes(KVDType::I8, 128u);
    const std::size_t f16_128 = kv_k_head_stride_bytes(KVDType::F16, 128u) + kv_v_head_stride_bytes(KVDType::F16, 128u);
    CHECK(kv_k_head_stride_bytes(KVDType::Q8_INT4, 128u) == 136u &&
          kv_v_head_stride_bytes(KVDType::Q8_INT4, 128u) == 84u && (136u + 84u) < i8_128,
          "Q8_INT4 compact 220 B/hd < I8 264 B/hd");
    CHECK(kv_k_head_stride_bytes(KVDType::Q8_INT5, 128u) == 136u &&
          kv_v_head_stride_bytes(KVDType::Q8_INT5, 128u) == 100u && (136u + 100u) < i8_128,
          "Q8_INT5 compact 236 B/hd < I8 264 B/hd");
    CHECK(kv_k_head_stride_bytes(KVDType::Q8_INT6, 128u) == 136u &&
          kv_v_head_stride_bytes(KVDType::Q8_INT6, 128u) == 116u && (136u + 116u) < i8_128,
          "Q8_INT6 compact 252 B/hd < I8 264 B/hd");
    CHECK(kv_k_head_stride_bytes(KVDType::Q8_INT8, 128u) == 136u &&
          kv_v_head_stride_bytes(KVDType::Q8_INT8, 128u) == 136u,
          "Q8_INT8 planar Q8_0 272 B/hd");
    CHECK(kv_k_head_stride_bytes(KVDType::F16_INT8, 128u) == 256u &&
          kv_v_head_stride_bytes(KVDType::F16_INT8, 128u) == 136u && (256u + 136u) < f16_128,
          "F16_INT8 392 B/hd < F16 512 B/hd");
    CHECK(qs_kv_codec_for_dtype(KVDType::Q8_INT4) == QsKvCodec::SinglePlaneInt4 &&
          qs_kv_codec_for_dtype(KVDType::Q8_INT5) == QsKvCodec::TightAffInt5 &&
          qs_kv_codec_for_dtype(KVDType::Q8_INT6) == QsKvCodec::TightAffInt6 &&
          qs_kv_codec_for_dtype(KVDType::Q8_INT8) == QsKvCodec::BlockQ8Int8 &&
          qs_kv_codec_for_dtype(KVDType::F16_INT8) == QsKvCodec::BlockQ8Int8,
          "QS KV codec classification");
    CHECK(p_qs4.policy_id != p_qs5.policy_id && p_qs5.policy_id != p_qs6.policy_id &&
          p_qs6.policy_id != p_qs8.policy_id && p_qs8.policy_id != p_qs16.policy_id &&
          p_qs16.policy_id != p_auto.policy_id && p_auto.policy_id != p_ovr.policy_id,
          "distinct policy ids");

    // Adaptive qs_select_auto_kv_dtype across qs4 / qs6 / qs8 (standard + high-sensitivity models)
    const uint64_t MiB = 1024ULL * 1024ULL;
    const char* rsn = nullptr;
    CHECK(qs_select_auto_kv_dtype(300 * MiB, 278 * MiB, 242 * MiB, 4096 * MiB, 4096u, &rsn) == KVDType::Q8_INT8,
          "auto selects qs8 with ample headroom and short ctx");
    CHECK(qs_select_auto_kv_dtype(1100 * MiB, 1020 * MiB, 890 * MiB, 4096 * MiB, 16384u, &rsn) == KVDType::Q8_INT8,
          "auto selects qs8 for 16K ctx when <=45pct budget");
    CHECK(qs_select_auto_kv_dtype(1600 * MiB, 1480 * MiB, 1290 * MiB, 4096 * MiB, 24576u, &rsn) == KVDType::Q8_INT6,
          "auto selects qs6 for >16K ctx");
    CHECK(qs_select_auto_kv_dtype(700 * MiB, 650 * MiB, 560 * MiB, 1300 * MiB, 4096u, &rsn) == KVDType::Q8_INT6,
          "auto selects qs6 when qs8 > 45pct budget but qs6 <= 75pct");
    CHECK(qs_select_auto_kv_dtype(1100 * MiB, 1020 * MiB, 890 * MiB, 1200 * MiB, 8192u, &rsn) == KVDType::Q8_INT4,
          "auto downshifts to qs4 under >75pct VRAM pressure");
    CHECK(qs_select_auto_kv_dtype(200 * MiB, 185 * MiB, 160 * MiB, 0u, 2048u, &rsn) == KVDType::Q8_INT4,
          "auto downshifts to qs4 when weights exceed VRAM (budget=0)");
    CHECK(qs_select_auto_kv_dtype(2200 * MiB, 2040 * MiB, 1780 * MiB, 10240 * MiB, 32768u, &rsn) == KVDType::Q8_INT4,
          "auto downshifts to qs4 at >=32K ctx when KV > 512 MiB");
    QsAutoHints sens{};
    sens.high_sensitivity = true;
    CHECK(qs_select_auto_kv_dtype(714 * MiB, 656 * MiB, 572 * MiB, 1013 * MiB, 4096u, &rsn, sens) == KVDType::Q8_INT8,
          "high-sensitivity model prefers qs8 up to 80pct post-reserve budget (Gemma-4 12B 4K)");
    CHECK(qs_select_auto_kv_dtype(880 * MiB, 815 * MiB, 710 * MiB, 1000 * MiB, 16384u, &rsn, sens) == KVDType::Q8_INT6,
          "high-sensitivity model guards at qs6 up to 92pct budget");
    CHECK(qs_select_auto_kv_dtype(980 * MiB, 940 * MiB, 820 * MiB, 1000 * MiB, 16384u, &rsn, sens) == KVDType::Q8_INT4,
          "high-sensitivity model falls back to qs4 only when qs6 > 92pct");
    QsAutoHints moe_sens{};
    moe_sens.high_sensitivity = true;
    moe_sens.is_moe = true;
    CHECK(qs_select_auto_kv_dtype(85 * MiB, 78 * MiB, 68 * MiB, 10000 * MiB, 8192u, &rsn, moe_sens) == KVDType::Q8_INT8,
          "hybrid MoE high-sensitivity small KV selects qs8 cleanly");
    CHECK(qs_select_auto_kv_dtype(1200 * MiB, 1100 * MiB, 960 * MiB, 2000 * MiB, 16384u, &rsn, moe_sens) == KVDType::Q8_INT6,
          "MoE preserves hot-expert VRAM by downshifting large KV from qs8 to qs6");

    // Wave 5 QS-Auto multi-LLM & backend-aware tests:
    // (a) Sliding-window model at 32K ctx: allocated KV is 2040 MiB, but SWA effective read is 340 MiB -> stay on qs6!
    QsAutoHints swa_hints{};
    swa_hints.eff_read_bytes_qs6 = 340 * MiB;
    CHECK(qs_select_auto_kv_dtype(2200 * MiB, 2040 * MiB, 1780 * MiB, 10240 * MiB, 32768u, &rsn, swa_hints) == KVDType::Q8_INT6,
          "SWA model at 32K with low effective read footprint stays on qs6 instead of false long_ctx_bandwidth");
    // (b) Blackwell SM120 fast E0M3 INT4 decode at 24K ctx with large full-attention read footprint -> qs4
    QsAutoHints sm120_hints{};
    sm120_hints.has_fast_int4_decode = true;
    sm120_hints.eff_read_bytes_qs6 = 1480 * MiB;
    CHECK(qs_select_auto_kv_dtype(1600 * MiB, 1480 * MiB, 1290 * MiB, 8192 * MiB, 24576u, &rsn, sm120_hints) == KVDType::Q8_INT4,
          "SM120 fast E0M3 decode downshifts to qs4 at >=24K ctx with large read footprint");
    // (c) Low-BW CPU/iGPU: short ctx prefers qs8 (faster & lower KLD), long ctx >=16K >256 MiB downshifts to qs4
    QsAutoHints lowbw_hints{};
    lowbw_hints.is_low_bw_backend = true;
    CHECK(qs_select_auto_kv_dtype(500 * MiB, 460 * MiB, 400 * MiB, 1000 * MiB, 4096u, &rsn, lowbw_hints) == KVDType::Q8_INT8,
          "low-BW backend at short ctx prefers qs8 up to 55pct budget");
    CHECK(qs_select_auto_kv_dtype(600 * MiB, 550 * MiB, 480 * MiB, 4096 * MiB, 16384u, &rsn, lowbw_hints) == KVDType::Q8_INT6,
          "low-BW backend at 16K ctx ample headroom prefers qs6 over qs4");
    CHECK(qs_select_auto_kv_dtype(900 * MiB, 825 * MiB, 720 * MiB, 4096 * MiB, 24576u, &rsn, lowbw_hints) == KVDType::Q8_INT4,
          "low-BW backend at >=24K ctx >256 MiB downshifts to qs4 for DRAM bandwidth");
    // (d) Hybrid recurrent (Mamba-2 / GDN + sparse attn) small KV stays on qs8 up to 32K
    QsAutoHints hybrid_hints{};
    hybrid_hints.is_hybrid_recurrent = true;
    hybrid_hints.is_moe = true;
    CHECK(qs_select_auto_kv_dtype(280 * MiB, 258 * MiB, 224 * MiB, 1024 * MiB, 32768u, &rsn, hybrid_hints) == KVDType::Q8_INT8,
          "hybrid recurrent MoE with small <=384 MiB KV stays on qs8 at 32K ctx");
        // Pass 5 SWA low-effective-read refinement (e.g. Muse-30B-NVFP4 16K SWA: qs8=442 MiB / 789 MiB, eff_read6=141 MiB)
        {
            const char* reason = "";
            QsAutoHints swa{};
            swa.has_fast_int4_decode = true;
            swa.eff_read_bytes_qs6 = 141ULL * 1024ULL * 1024ULL;
            CHECK(qs_select_auto_kv_dtype(442ULL << 20, 410ULL << 20, 358ULL << 20, 789ULL << 20, 16384u, &reason, swa) == KVDType::Q8_INT8 &&
                  std::string_view(reason) == "swa_low_read_qs8", "auto swa_low_read_qs8 Muse-30B 16K");
            // At 32K SWA when budget is exceeded, must still fall back to Q8_INT4
            CHECK(qs_select_auto_kv_dtype(884ULL << 20, 819ULL << 20, 715ULL << 20, 789ULL << 20, 32768u, &reason, swa) == KVDType::Q8_INT4,
                  "auto swa 32K tight budget -> qs4");
            // Pass 7: 32K SWA with low effective read (<=192 MiB) & ample budget (<=45%) upgrades to qs8
            CHECK(qs_select_auto_kv_dtype(884ULL << 20, 819ULL << 20, 715ULL << 20, 2048ULL << 20, 32768u, &reason, swa) == KVDType::Q8_INT8 &&
                  std::string_view(reason) == "swa_low_read_qs8", "auto swa_low_read_qs8 32K ample budget");
            // Pass 7: ultra-sparse hybrid recurrent MoE (e.g. NemoChonk-95B 64K = 338 MiB) stays on qs8 at 64K
            CHECK(qs_select_auto_kv_dtype(338 * MiB, 312 * MiB, 272 * MiB, 1024 * MiB, 65536u, &reason, hybrid_hints) == KVDType::Q8_INT8 &&
                  std::string_view(reason) == "hybrid_small_kv_qs8", "auto hybrid_small_kv_qs8 64K NemoChonk");
            // Pass 8: high-sensitivity hybrid-recurrent MoE (actual NemoChonk-95B sens=1 64K = 272 MiB) also keeps qs8 at 64K
            QsAutoHints hs_hybrid = hybrid_hints;
            hs_hybrid.high_sensitivity = true;
            hs_hybrid.is_moe = true;
            CHECK(qs_select_auto_kv_dtype(272 * MiB, 250 * MiB, 218 * MiB, 10613 * MiB, 65536u, &reason, hs_hybrid) == KVDType::Q8_INT8 &&
                  std::string_view(reason) == "high_sens_qs8", "auto high_sens hybrid 64K NemoChonk -> qs8");
            // Pass 10: 3-tier low-BW progression on CPU/iGPU without fast INT4 HW (8K qs8 -> 16K qs6 -> 32K qs4)
            QsAutoHints low_bw{};
            low_bw.is_low_bw_backend = true;
            low_bw.has_fast_int4_decode = false;
            CHECK(qs_select_auto_kv_dtype(306 * MiB, 284 * MiB, 248 * MiB, 7200 * MiB, 4096u, &reason, low_bw) == KVDType::Q8_INT8 &&
                  std::string_view(reason) == "low_bw_short_ctx_qs8", "auto low_bw 4K -> qs8");
            CHECK(qs_select_auto_kv_dtype(1224 * MiB, 1134 * MiB, 990 * MiB, 7200 * MiB, 16384u, &reason, low_bw) == KVDType::Q8_INT6 &&
                  std::string_view(reason) == "low_bw_med_ctx_qs6", "auto low_bw 16K ample -> qs6");
            CHECK(qs_select_auto_kv_dtype(1224 * MiB, 1134 * MiB, 990 * MiB, 2300 * MiB, 16384u, &reason, low_bw) == KVDType::Q8_INT6 &&
                  std::string_view(reason) == "low_bw_med_ctx_qs6", "auto low_bw 16K 49pct -> qs6");
            CHECK(qs_select_auto_kv_dtype(1224 * MiB, 1134 * MiB, 990 * MiB, 1900 * MiB, 16384u, &reason, low_bw) == KVDType::Q8_INT4 &&
                  std::string_view(reason) == "low_bw_long_ctx_qs4", "auto low_bw 16K tight -> qs4");
            CHECK(qs_select_auto_kv_dtype(2448 * MiB, 2268 * MiB, 1980 * MiB, 7200 * MiB, 32768u, &reason, low_bw) == KVDType::Q8_INT4 &&
                  std::string_view(reason) == "low_bw_long_ctx_qs4", "auto low_bw 32K -> qs4");
        }
        // Pass 13: Data-sensitivity-driven per-layer QS-Auto (qs4/qs6/qs8 mix by data sensitivity, not flat memory cutoff)
        {
            std::vector<QsLayerAutoInput> dense32(32u);
            for (uint32_t l = 0u; l < 32u; ++l) {
                dense32[l].layer_idx   = l;
                dense32[l].active      = true;
                dense32[l].is_boundary = (l == 0u || l == 31u);
                dense32[l].wv_crest    = (l == 14u) ? 9.0f : 4.5f;
                dense32[l].wv_rms      = 0.04f;
                dense32[l].wo_rms      = (l == 14u) ? 0.08f : 0.04f;
                dense32[l].bytes_qs8   = 272u * 16u * 1024u;
                dense32[l].bytes_qs6   = 216u * 16u * 1024u;
                dense32[l].bytes_qs5   = 200u * 16u * 1024u;
                dense32[l].bytes_qs4   = 184u * 16u * 1024u;
            }
            const auto plan_ample = qs_plan_auto_layer_kv_dtypes(dense32, 4096u * MiB, 4096u);
            CHECK(plan_ample.n_qs8 > 0u && plan_ample.n_qs6 > 0u && plan_ample.n_qs5 == 0u && plan_ample.n_qs4 == 0u,
                  "per-layer QS-Auto allocates across {qs8, sk6} under ample VRAM");
            CHECK(plan_ample.layer_dtypes[0] == KVDType::Q8_INT8 && plan_ample.layer_dtypes[31] == KVDType::Q8_INT8,
                  "boundary sink/readout layers get qs8");
            CHECK(plan_ample.layer_dtypes[14] == KVDType::Q8_INT8,
                  "high-outlier/high-gain interior layer gets promoted to qs8 purely from weight sensitivity");
            CHECK(plan_ample.layer_dtypes[24] == KVDType::K6_INT6,
                  "smooth low-sensitivity deep layer uses sk6 under ample VRAM");
            CHECK(plan_ample.layer_dtypes[29] == KVDType::Q8_INT8 && plan_ample.layer_dtypes[30] == KVDType::Q8_INT8,
                  "readout-zone layers (frac >= 0.90) stay protected at qs8 under ample VRAM");
            const auto plan_mod = qs_plan_auto_layer_kv_dtypes(dense32, 104u * MiB, 4096u);
            CHECK(plan_mod.budget_capped && plan_mod.total_bytes <= 104u * MiB && plan_mod.n_qs5 > 0u && plan_mod.n_qs4 == 0u,
                  "moderate budget cap water-fills lowest-sensitivity layers into sk5 without touching sk4");
            const auto plan_tight = qs_plan_auto_layer_kv_dtypes(dense32, 96u * MiB, 4096u);
            CHECK(plan_tight.budget_capped && plan_tight.total_bytes <= 96u * MiB && plan_tight.n_qs4 > 0u,
                  "per-layer QS-Auto steps down qs8->k6->k5->k4 under tight memory budget cap");
            CHECK(plan_tight.layer_dtypes[0] == KVDType::Q8_INT8 || plan_tight.layer_dtypes[0] == KVDType::K6_INT6,
                  "boundary layer retains higher precision under budget cap");

            std::vector<QsLayerAutoInput> swa16(16u);
            for (uint32_t l = 0u; l < 16u; ++l) {
                const bool is_glob = (l == 3u || l == 7u || l == 11u || l == 15u);
                swa16[l].layer_idx        = l;
                swa16[l].active           = true;
                swa16[l].is_boundary      = (l == 0u || l == 15u);
                swa16[l].is_global_in_swa = is_glob;
                swa16[l].is_swa_local     = !is_glob;
                swa16[l].wv_crest         = 4.0f;
                swa16[l].wv_rms           = 0.04f;
                swa16[l].wo_rms           = 0.04f;
                swa16[l].bytes_qs8        = 272u * 16u * 1024u;
                swa16[l].bytes_qs6        = 216u * 16u * 1024u;
                swa16[l].bytes_qs5        = 200u * 16u * 1024u;
                swa16[l].bytes_qs4        = 184u * 16u * 1024u;
            }
            const auto plan_swa = qs_plan_auto_layer_kv_dtypes(swa16, 4096u * MiB, 16384u);
            CHECK(plan_swa.layer_dtypes[7] == KVDType::Q8_INT8 && plan_swa.layer_dtypes[11] == KVDType::Q8_INT8,
                  "SWA global layers receive qs8");
            CHECK(plan_swa.n_qs6 > 0u && plan_swa.n_qs5 == 0u, "SWA local smooth layers use sk6 under ample budget");

            CHECK(plan_ample.layer_dtypes[30] == KVDType::K6_INT6 || plan_ample.layer_dtypes[30] == KVDType::Q8_INT8,
                  "penultimate readout layer avoids deep-layer penalty");
            CHECK(qs_adapt_layer_kv_dtype_from_live_v(KVDType::K4_INT4, KVDType::K4_INT4, 0.090f, 0.130f, 0.72f, true, false) == KVDType::K6_INT6,
                  "live V spike promotes sk4 -> sk6 on KPC ladder");
            CHECK(qs_adapt_layer_kv_dtype_from_live_v(KVDType::Q8_INT8, KVDType::K4_INT4, 0.050f, 0.062f, 0.26f, true, true) == KVDType::K6_INT6,
                  "live V smooth unprotected qs8 demotes to sk6 when min_dt is KPC");
            CHECK(qs_layer_can_adapt_live(KVDType::Q8_INT8, KVDType::Q8_INT8, true, true, true) == false,
                  "locked qs8 anchor skips GPU live-probe sync completely");
            CHECK(qs_layer_can_adapt_live(KVDType::Q8_INT4, KVDType::Q8_INT4, false, false, false) == false,
                  "budget-capped qs4 layer skips GPU live-probe sync completely");
            CHECK(qs_adapt_layer_kv_dtype_from_live_v(KVDType::Q8_INT4, KVDType::Q8_INT4, 0.090f, 0.130f, 0.72f, true, true) == KVDType::Q8_INT8,
                  "live V spike promotes qs4 -> qs8 when budget permits");
            CHECK(qs_adapt_layer_kv_dtype_from_live_v(KVDType::Q8_INT4, KVDType::Q8_INT4, 0.090f, 0.130f, 0.72f, true, false) == KVDType::Q8_INT6,
                  "live V spike falls back to qs4 -> qs6 when budget only allows qs6");
            CHECK(qs_adapt_layer_kv_dtype_from_live_v(KVDType::Q8_INT4, KVDType::Q8_INT4, 0.090f, 0.130f, 0.72f, false, false, 0.0f, 0.0f, 0.5f, true) == KVDType::Q8_INT5,
                  "live V spike falls back to qs4 -> qs5 when budget only allows qs5");
            CHECK(qs_adapt_layer_kv_dtype_from_live_v(KVDType::Q8_INT5, KVDType::Q8_INT4, 0.072f, 0.096f, 0.52f, true, true) == KVDType::Q8_INT6,
                  "live V moderate post-RHT sensitivity promotes qs5 -> qs6");
            CHECK(qs_adapt_layer_kv_dtype_from_live_v(KVDType::Q8_INT5, KVDType::Q8_INT4, 0.058f, 0.068f, 0.31f, true, true) == KVDType::Q8_INT5,
                  "normal post-RHT Gaussian V stays on qs5 without false promotion");
            CHECK(qs_adapt_layer_kv_dtype_from_live_v(KVDType::Q8_INT6, KVDType::Q8_INT4, 0.050f, 0.064f, 0.28f, true, false) == KVDType::Q8_INT5,
                  "live V ultra-smooth non-protected layer steps down qs6 -> qs5 under tight budget");
            CHECK(qs_adapt_layer_kv_dtype_from_live_v(KVDType::Q8_INT6, KVDType::Q8_INT4, 0.050f, 0.064f, 0.28f, true, true) == KVDType::Q8_INT6,
                  "live V keeps smooth qs6 layer on qs6 when ample budget permits (no unnecessary qs5 drop)");
            CHECK(qs_adapt_layer_kv_dtype_from_live_v(KVDType::Q8_INT5, KVDType::Q8_INT4, 0.046f, 0.058f, 0.24f, true, true) == KVDType::Q8_INT4,
                  "live V exceptionally smooth qs5 layer steps down qs5 -> qs4");
            CHECK(qs_adapt_layer_kv_dtype_from_live_v(KVDType::Q8_INT8, KVDType::Q8_INT4, 0.050f, 0.062f, 0.26f, true, true) == KVDType::Q8_INT6,
                  "live V ultra-smooth non-protected qs8 layer demotes qs8 -> qs6");
            CHECK(qs_adapt_layer_kv_dtype_from_live_v(KVDType::Q8_INT8, KVDType::Q8_INT8, 0.045f, 0.055f, 0.22f, true, true) == KVDType::Q8_INT8,
                  "live V never demotes protected qs8 anchor");
            CHECK(qs_adapt_layer_kv_dtype_from_live_v(KVDType::F16, KVDType::Q8_INT4, 0.150f, 0.200f, 0.90f, true, true) == KVDType::F16,
                  "live V probe never overrides non-QS reference cache (F16)");
            // Live residual-injection ratio (R_l / R_early & local spike R_l / R_local) adaptation:
            CHECK(qs_adapt_layer_kv_dtype_from_live_v(KVDType::Q8_INT5, KVDType::Q8_INT4, 0.062f, 0.070f, 0.28f, true, true, 1.54f, 1.68f, 0.92f) == KVDType::Q8_INT8,
                  "live residual-injection bottleneck spike promotes qs5 -> qs8 (e.g. Qwen3-8B L33)");
            CHECK(qs_adapt_layer_kv_dtype_from_live_v(KVDType::Q8_INT5, KVDType::Q8_INT4, 0.062f, 0.070f, 0.28f, true, true, 1.25f, 1.24f, 0.60f) == KVDType::Q8_INT6,
                  "live moderate residual-injection spike promotes qs5 -> qs6 (e.g. Qwen3-1.7B L17)");
            CHECK(qs_adapt_layer_kv_dtype_from_live_v(KVDType::Q8_INT6, KVDType::Q8_INT4, 0.062f, 0.070f, 0.28f, true, true, 0.37f, 1.52f, 0.47f) == KVDType::Q8_INT8,
                  "live mid-model local residual spike promotes qs6 -> qs8 (e.g. Muse-30B L24)");
            CHECK(qs_adapt_layer_kv_dtype_from_live_v(KVDType::Q8_INT8, KVDType::Q8_INT4, 0.061f, 0.066f, 0.26f, true, true, 0.19f, 0.65f, 0.65f) == KVDType::Q8_INT6,
                  "live low residual-injection unprotected qs8 layer steps down one notch qs8 -> qs6");
            CHECK(qs_adapt_layer_kv_dtype_from_live_v(KVDType::Q8_INT6, KVDType::Q8_INT4, 0.061f, 0.066f, 0.26f, true, false, 0.19f, 0.65f, 0.65f) == KVDType::Q8_INT5,
                  "live low residual-injection unprotected qs6 layer steps down qs6 -> qs5 when budget-tight");
            CHECK(qs_adapt_layer_kv_dtype_from_live_v(KVDType::Q8_INT5, KVDType::Q8_INT4, 0.056f, 0.066f, 0.26f, true, true, 0.10f, 0.45f, 0.65f) == KVDType::Q8_INT4,
                  "live near-silent closed-gate qs5 layer demotes qs5 -> qs4");
            CHECK(qs_adapt_layer_kv_dtype_from_live_v(KVDType::Q8_INT6, KVDType::Q8_INT6, 0.061f, 0.066f, 0.26f, true, false, 0.19f, 0.65f, 0.65f) == KVDType::Q8_INT6,
                  "live low residual-injection never demotes protected qs6 floor");
            // Live K-probe: extreme intra-page K spike on sk6/sk4 promotes to qs8; normal K stays on sk6
            CHECK(qs_adapt_layer_kv_dtype_from_live_v(KVDType::K6_INT6, KVDType::K4_INT4, 0.058f, 0.068f, 0.30f, true, true, 0.0f, 0.0f, 0.5f, true, 0.030f) == KVDType::Q8_INT8,
                  "live K-probe promotes spiky sk6 layer -> qs8 when budget permits");
            CHECK(qs_adapt_layer_kv_dtype_from_live_v(KVDType::K6_INT6, KVDType::K4_INT4, 0.058f, 0.068f, 0.30f, true, true, 0.0f, 0.0f, 0.5f, true, 0.008f) == KVDType::K6_INT6,
                  "live K-probe leaves normal smooth sk6 layer untouched");
        }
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

    // INT8 multi-plane mapping: lv<=2 -> 1 plane (W4A8_I8), lv>=3 -> 2 planes (W4A15_I8)
    CHECK(qs_resolve_i8_planes(p_qs1, 64, QsGemmRole::FfnDown, 4096) == 1u, "i8_planes qs1 == 1");
    CHECK(qs_resolve_i8_planes(p_qs2, 64, QsGemmRole::FfnDown, 4096) == 1u, "i8_planes qs2 == 1");
    CHECK(qs_resolve_i8_planes(p_auto, 64, QsGemmRole::Qkv, 4096) == 1u, "i8_planes auto M=64 Qkv == 1");
    CHECK(qs_resolve_i8_planes(p_auto, 64, QsGemmRole::FfnGateUp, 4096) == 1u, "i8_planes auto M=64 GateUp == 1");
    CHECK(qs_resolve_i8_planes(p_auto, 64, QsGemmRole::FfnDown, 4096) == 2u, "i8_planes auto M=64 FfnDown == 2");
    CHECK(qs_resolve_i8_planes(p_auto, 64, QsGemmRole::OProj, 4096) == 2u, "i8_planes auto M=64 OProj == 2");
    CHECK(qs_resolve_i8_planes(p_auto, 16, QsGemmRole::Qkv, 4096) == 2u, "i8_planes auto M=16 Qkv == 2");
    CHECK(qs_resolve_i8_planes(p_qs3, 64, QsGemmRole::Qkv, 4096) == 2u, "i8_planes qs3 == 2");
    CHECK(qs_resolve_i8_planes(p_off, 64, QsGemmRole::Qkv, 4096) == 2u, "i8_planes off == 2");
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

    const QsTier tiers[] = {QsTier::SK4, QsTier::SK5, QsTier::SK6, QsTier::QS4, QsTier::QS5, QsTier::QS6, QsTier::QS8, QsTier::QS16, QsTier::Auto};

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
                if (info.backend_name == "vulkan") {
                    const uint64_t f0 = dev->query_free_mem_bytes();
                    CHECK(f0 > 0u && f0 <= info.mem_total_bytes, "vulkan query_free_mem_bytes in range");
                    if (info.kind == DeviceKind::IntegratedGpu && info.mem_total_bytes >= (4ULL << 30)) {
                        CHECK(info.mem_avail_bytes < info.mem_total_bytes, "vulkan UMA reserves headroom");
                    }
                    constexpr std::size_t kProbeBytes = 32ull << 20;
                    if (f0 > kProbeBytes * 2u) {
                        auto pb = dev->allocate(kProbeBytes, MemDomain::DeviceLocal);
                        CHECK(pb.is_ok(), "vulkan UMA probe alloc");
                        if (pb.is_ok()) {
                            const uint64_t f1 = dev->query_free_mem_bytes();
                            CHECK(f1 + kProbeBytes <= f0, "vulkan query_free_mem_bytes tracks live alloc");
                            pb->reset();
                            (void)dev->synchronize();
                            const uint64_t f2 = dev->query_free_mem_bytes();
                            CHECK(f2 >= f1 + kProbeBytes, "vulkan query_free_mem_bytes restores on free");
                        }
                    }
                }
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

        // Also test DType::NVFP4_SPLIT multi-plane policy switching when supported
        if ((info.supported_quants & QuantBit::NVFP4_SPLIT) != 0u) {
            const std::size_t split_rb = dtype_nbytes(DType::NVFP4_SPLIT, K);
            std::vector<uint8_t> w_split(static_cast<std::size_t>(N) * split_rb, 0u);
            std::vector<float> w_split_deq(static_cast<std::size_t>(N) * K, 0.0f);
            for (uint32_t n = 0; n < N; ++n) {
                const auto* blks = reinterpret_cast<const BlockNVFP4*>(
                    w_nvfp4.data() + static_cast<std::size_t>(n) * w_row_bytes);
                uint8_t* dst_row = w_split.data() + static_cast<std::size_t>(n) * split_rb;
                uint8_t* dst_sc  = dst_row + (K >> 1u);
                for (uint32_t b = 0; b < K / 64u; ++b) {
                    std::memcpy(dst_row + b * 32u, blks[b].qs, 32u);
                    std::memcpy(dst_sc  + b * 4u,  blks[b].sc, 4u);
                }
                dequantize_row(DType::NVFP4_SPLIT, dst_row, w_split_deq.data() + static_cast<std::size_t>(n) * K, K);
            }
            auto ws_buf = dev->allocate(w_split.size(), MemDomain::DeviceLocal);
            CHECK(ws_buf.is_ok(), "%s alloc NVFP4_SPLIT", info.id.c_str());
            if (ws_buf) {
                CHECK(dev->copy_to_device(**ws_buf, 0, w_split.data(), w_split.size()).is_ok(), "%s copy NVFP4_SPLIT", info.id.c_str());
                auto run_split = [&](QsTier tier, QsGemmRole role, bool reuse_a) -> double {
                    dev->set_qs_policy(make_qs_policy(tier));
                    GemmParams gp{};
                    gp.M = M; gp.N = N; gp.K = K; gp.trans_b = true;
                    gp.b_dtype = DType::NVFP4_SPLIT;
                    gp.reuse_a_preq = reuse_a;
                    gp.qs_role = role;
                    Status gst = dev->op_gemm(dev->default_stream(), **a_buf, **ws_buf, **c_buf, gp);
                    CHECK(gst.is_ok(), "%s op_gemm NVFP4_SPLIT tier=%s failed: %s",
                          info.id.c_str(), qs_tier_name(tier), gst.to_string().c_str());
                    if (!gst.is_ok()) return 1e9;
                    CHECK(dev->synchronize().is_ok(), "%s sync split", info.id.c_str());
                    CHECK(dev->copy_from_device(c_out.data(), **c_buf, 0, c_out.size() * sizeof(float)).is_ok(),
                          "%s copy C split", info.id.c_str());
                    double d2 = 0.0;
                    for (std::size_t i = 0; i < c_ref.size(); ++i) {
                        const double d = static_cast<double>(c_out[i]) - static_cast<double>(c_ref[i]);
                        d2 += d * d;
                    }
                    return std::sqrt(d2 / ref_norm2);
                };
                const double s_qkv = run_split(QsTier::Auto, QsGemmRole::Qkv, false);
                const double s_dn  = run_split(QsTier::Auto, QsGemmRole::FfnDown, true);
                dev->set_qs_policy(make_qs_policy(QsTier::Off));
                std::printf("  [gemm %s/%s] NVFP4_SPLIT rel_l2: Auto(Qkv)=%.6f Auto(Dn)=%.6f\n",
                            info.id.c_str(), info.backend_name.c_str(), s_qkv, s_dn);
                CHECK(s_qkv < 0.03, "%s NVFP4_SPLIT Auto(Qkv) rel_l2 too high: %.6f", info.id.c_str(), s_qkv);
                CHECK(s_dn < 0.01, "%s NVFP4_SPLIT Auto(FfnDown) rel_l2 too high: %.6f", info.id.c_str(), s_dn);
                CHECK(s_dn <= s_qkv + 1e-4, "%s NVFP4_SPLIT Auto(Dn) %.6f > Auto(Qkv) %.6f",
                      info.id.c_str(), s_dn, s_qkv);
            }
        }
    }

    // Verify SIKV v2 persistence + fail-closed mismatch rejection for all 4 canonical INT4 KV dtypes
    Device* cpu_dev = nullptr;
    for (Device* d : devs) {
        if (d && d->info().kind == DeviceKind::Cpu) { cpu_dev = d; break; }
    }
    if (cpu_dev) {
        ModelConfig mc{};
        mc.num_layers = 2;
        mc.num_heads = 4;
        mc.num_kv_heads = 2;
        mc.head_dim = 128;
        mc.hidden_size = 512;
        mc.max_seq_len = 64;
        PlacementPlan pp{};
        pp.embed_device = cpu_dev;
        pp.lm_head_device = cpu_dev;
        pp.active_devices = {cpu_dev};
        pp.layers.resize(mc.num_layers);
        for (uint32_t l = 0; l < mc.num_layers; ++l) {
            pp.layers[l].layer_index = l;
            pp.layers[l].attn_device = cpu_dev;
            pp.layers[l].ffn_device = cpu_dev;
        }
        const KVDType int4_dts[] = {
            KVDType::Q8_INT4, KVDType::Q8_INT5, KVDType::Q8_INT6, KVDType::Q8_INT8,
            KVDType::F16_INT8, KVDType::F16_INT4,
            KVDType::Q8_INT4_2P, KVDType::F16_INT4_2P,
            KVDType::Q8_INT4_J2P, KVDType::F16_INT4_J2P,
        };
        constexpr uint32_t kSeq = 8u;
        const std::size_t kv_elems = static_cast<std::size_t>(kSeq) * mc.num_kv_heads * mc.head_dim;
        std::vector<float> k_in(kv_elems), v_in(kv_elems);
        for (std::size_t i = 0; i < kv_elems; ++i) {
            k_in[i] = nd(rng);
            v_in[i] = nd(rng) * 0.7f;
        }
        auto kb_or = cpu_dev->allocate(kv_elems * sizeof(float), MemDomain::DeviceLocal);
        auto vb_or = cpu_dev->allocate(kv_elems * sizeof(float), MemDomain::DeviceLocal);
        CHECK(kb_or.is_ok() && vb_or.is_ok(), "SIKV test alloc");
        if (kb_or && vb_or) {
            (void)cpu_dev->copy_to_device(**kb_or, 0, k_in.data(), kv_elems * sizeof(float));
            (void)cpu_dev->copy_to_device(**vb_or, 0, v_in.data(), kv_elems * sizeof(float));
            for (KVDType dt : int4_dts) {
                PagedKVCache c1, c2;
                CHECK(c1.init(mc, pp, 32u, dt).is_ok(), "SIKV init c1 %s", kv_dtype_name(dt));
                // Verify packed historical KV allocation (zero FP16/FP32 expansion in cache buffers)
                CHECK(c1.k_buffer(0).size_bytes() == static_cast<std::size_t>(32u) * mc.num_kv_heads * kv_k_head_stride_bytes(dt, mc.head_dim),
                      "packed K buffer size %s", kv_dtype_name(dt));
                CHECK(c1.v_buffer(0).size_bytes() == static_cast<std::size_t>(32u) * mc.num_kv_heads * kv_v_head_stride_bytes(dt, mc.head_dim),
                      "packed V buffer size %s", kv_dtype_name(dt));
                CHECK(c2.init(mc, pp, 32u, dt).is_ok(), "SIKV init c2 %s", kv_dtype_name(dt));
                for (uint32_t l = 0; l < mc.num_layers; ++l) {
                    CHECK(c1.append(l, 0u, kSeq, **kb_or, **vb_or).is_ok(), "SIKV append %s", kv_dtype_name(dt));
                }
                c1.advance(kSeq);
                const std::string path = std::string("/tmp/test_qs_sikv_") + kv_dtype_name(dt) + ".sikv";
                CHECK(c1.save_to_file(path).is_ok(), "SIKV save %s", kv_dtype_name(dt));
                CHECK(c2.load_from_file(path).is_ok(), "SIKV load %s", kv_dtype_name(dt));
                CHECK(c2.seq_len() == kSeq, "SIKV len %s", kv_dtype_name(dt));
                for (uint32_t l = 0; l < mc.num_layers; ++l) {
                    const std::size_t kb = static_cast<std::size_t>(kSeq) * mc.num_kv_heads * kv_k_head_stride_bytes(dt, mc.head_dim);
                    const std::size_t vb = static_cast<std::size_t>(kSeq) * mc.num_kv_heads * kv_v_head_stride_bytes(dt, mc.head_dim);
                    CHECK(std::memcmp(c1.k_buffer(l).host_ptr(), c2.k_buffer(l).host_ptr(), kb) == 0,
                          "SIKV K bit-exact %s", kv_dtype_name(dt));
                    CHECK(std::memcmp(c1.v_buffer(l).host_ptr(), c2.v_buffer(l).host_ptr(), vb) == 0,
                          "SIKV V bit-exact %s", kv_dtype_name(dt));
                }
                // Corrupt kv_layout_version in header -> must fail closed!
                {
                    std::fstream fs(path, std::ios::in | std::ios::out | std::ios::binary);
                    KVBinaryLayoutDescriptor hdr{};
                    fs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
                    hdr.kv_layout_version = 99u;
                    fs.seekp(0);
                    fs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
                }
                CHECK(!c2.load_from_file(path).is_ok(), "SIKV bad layout_version rejected %s", kv_dtype_name(dt));
                std::remove(path.c_str());
            }
            std::printf("  [sikv] v2 persist/reload bit-exact + fail-closed rejection PASS (q8-int4, f16-int4, q8-int4-j2p, f16-int4-j2p)\n");
        }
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
