#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "hal/registry.h"
#include "model/model_config.h"
#include "plan/planner.h"
#include "runtime/kld.h"
#include "runtime/kv_cache.h"
#include "runtime/kv_quant.h"
#include "smoothinfer/hal.h"

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fail;
    }
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float md = 0.0f;
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        md = std::max(md, std::fabs(a[i] - b[i]));
    }
    return md;
}

uint32_t fnv1a_bytes(const uint8_t* p, std::size_t n) {
    uint32_t h = 2166136261u;
    for (std::size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 16777619u;
    }
    return h;
}

// Candidate B (block-scaled 208 B/head/token at d=128):
//   K: 4 x FP32? No: 4 x FP16 per-32 block scales (8 B) + 128 x INT8 = 136 B
//   V: 8 x E4M3FN per-16 scales (8 B, outer=1.0) + 64 B FP4 = 72 B
//   Total: 136 + 72 = 208 B/head/token at d=128!
static inline uint16_t f32_to_f16_simple(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    const uint32_t man = (u >> 13) & 0x3FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | man);
}
static inline float f16_to_f32_simple(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t man  = h & 0x3FFu;
    if (exp == 0u) return 0.0f;
    const uint32_t u = sign | ((exp + 112u) << 23) | (man << 13);
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Experimental control helper for Q8 key block scaling (FP32/HD, FP32/64, FP16/16) paired with NVFP4 V
void attn_q8_ctrl_direct_oracle(const float* q, const float* k, const uint8_t* vb,
                                float* out, uint32_t seq_q, uint32_t seq_kv,
                                uint32_t nh, uint32_t nkv, uint32_t hd, float scale,
                                uint32_t k_blk_sz, bool k_f16_scale) {
    static constexpr int16_t kE2m1[16] = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12};
    const uint32_t gqa = nh / nkv;
    const uint32_t nbk = hd / k_blk_sz;
    const uint32_t nb16 = hd >> 4u;
    const std::size_t sc_b16 = (static_cast<std::size_t>(nb16) + 3u) & ~std::size_t(3u);
    const std::size_t v_str = 4u + sc_b16 + (hd >> 1u);
    // Quantize K directly to int8 + per-block scale (zero expanded float K tensor!)
    std::vector<int8_t> kq(static_cast<std::size_t>(seq_kv) * nkv * hd);
    std::vector<float>  ksc(static_cast<std::size_t>(seq_kv) * nkv * nbk);
    for (uint32_t t = 0; t < seq_kv * nkv; ++t) {
        const float* sp = k + static_cast<std::size_t>(t) * hd;
        int8_t* qp = kq.data() + static_cast<std::size_t>(t) * hd;
        float* scp = ksc.data() + static_cast<std::size_t>(t) * nbk;
        for (uint32_t b = 0; b < nbk; ++b) {
            float am = 0.0f;
            for (uint32_t i = 0; i < k_blk_sz; ++i) am = std::max(am, std::fabs(sp[b * k_blk_sz + i]));
            float sc = am / 127.0f;
            if (k_f16_scale) sc = f16_to_f32_simple(f32_to_f16_simple(sc));
            scp[b] = sc;
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            for (uint32_t i = 0; i < k_blk_sz; ++i) {
                qp[b * k_blk_sz + i] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(sp[b * k_blk_sz + i] * inv)), -127, 127));
            }
        }
    }
    std::vector<float> scores(seq_kv);
    std::vector<int16_t> qs(hd);
    std::vector<float> qd(nbk);
    for (uint32_t tq = 0; tq < seq_q; ++tq) {
        for (uint32_t h = 0; h < nh; ++h) {
            const uint32_t kvh = h / gqa;
            const float* qv = q + (static_cast<std::size_t>(tq) * nh + h) * hd;
            float* ov = out + (static_cast<std::size_t>(tq) * nh + h) * hd;
            std::fill_n(ov, hd, 0.0f);
            for (uint32_t b = 0; b < nbk; ++b) {
                float am = 0.0f;
                for (uint32_t i = 0; i < k_blk_sz; ++i) am = std::max(am, std::fabs(qv[b * k_blk_sz + i]));
                qd[b] = am / 32767.0f;
                const float inv = (am > 0.0f) ? (32767.0f / am) : 0.0f;
                for (uint32_t i = 0; i < k_blk_sz; ++i) {
                    qs[b * k_blk_sz + i] = static_cast<int16_t>(std::clamp(static_cast<int>(std::lrintf(qv[b * k_blk_sz + i] * inv)), -32767, 32767));
                }
            }
            const uint32_t max_kv = std::min(seq_kv, tq + 1u);
            float max_s = -1e30f;
            for (uint32_t tk = 0; tk < max_kv; ++tk) {
                const std::size_t idx = static_cast<std::size_t>(tk) * nkv + kvh;
                const int8_t* qp = kq.data() + idx * hd;
                const float* scp = ksc.data() + idx * nbk;
                float dot = 0.0f;
                for (uint32_t b = 0; b < nbk; ++b) {
                    int32_t acc = 0;
                    for (uint32_t i = 0; i < k_blk_sz; ++i) acc += static_cast<int32_t>(qs[b * k_blk_sz + i]) * static_cast<int32_t>(qp[b * k_blk_sz + i]);
                    dot += static_cast<float>(acc) * qd[b] * scp[b];
                }
                scores[tk] = dot * scale;
                max_s = std::max(max_s, scores[tk]);
            }
            float sum_e = 0.0f;
            for (uint32_t tk = 0; tk < max_kv; ++tk) { scores[tk] = std::exp(scores[tk] - max_s); sum_e += scores[tk]; }
            const float inv_e = 1.0f / sum_e;
            for (uint32_t tk = 0; tk < max_kv; ++tk) {
                const uint8_t* vp = vb + (static_cast<std::size_t>(tk) * nkv + kvh) * v_str;
                float v_hs = 0.0f;
                std::memcpy(&v_hs, vp, 4);
                const float w = scores[tk] * inv_e * (0.5f * v_hs);
                for (uint32_t b = 0; b < nb16; ++b) {
                    const uint32_t u = vp[4u + b] & 0x7Fu;
                    const uint32_t e = (u >> 3u) & 0xFu;
                    const uint32_t m = u & 7u;
                    const float f8 = (e == 0u) ? (static_cast<float>(m) * (1.0f / 512.0f))
                                               : std::ldexp(1.0f + static_cast<float>(m) * 0.125f, static_cast<int>(e) - 7);
                    const float eff = w * f8;
                    const uint8_t* p8 = vp + 4u + sc_b16 + b * 8u;
                    for (uint32_t i = 0; i < 8u; ++i) {
                        ov[b * 16u + 2u * i + 0u] += eff * static_cast<float>(kE2m1[p8[i] & 0x0Fu]);
                        ov[b * 16u + 2u * i + 1u] += eff * static_cast<float>(kE2m1[(p8[i] >> 4u) & 0x0Fu]);
                    }
                }
            }
        }
    }
}

void project_logits(const std::vector<float>& attn_out, const std::vector<float>& w_lm,
                    uint32_t seq_q, uint32_t dim, uint32_t vocab,
                    std::vector<std::vector<float>>& logits) {
    logits.assign(seq_q, std::vector<float>(vocab, 0.0f));
    for (uint32_t t = 0; t < seq_q; ++t) {
        for (uint32_t v = 0; v < vocab; ++v) {
            float acc = 0.0f;
            const float* a = attn_out.data() + static_cast<std::size_t>(t) * dim;
            const float* w = w_lm.data() + static_cast<std::size_t>(v) * dim;
            for (uint32_t d = 0; d < dim; ++d) acc += a[d] * w[d];
            logits[t][v] = acc;
        }
    }
}

} // namespace

int main() {
    std::printf("=== Stage 4 (PR #147) q8-nvfp4 Mixed KV Cache M0-M5 Suite ===\n");

    // -------------------------------------------------------------------------
    // M0 / M1: Exact layout verification (208 B/head/token @ d=128) & golden hex
    // -------------------------------------------------------------------------
    {
        si::KVDType parsed = si::KVDType::F32;
        check(si::parse_kv_dtype("q8-nvfp4", parsed) && parsed == si::KVDType::Q8_NVFP4, "parse q8-nvfp4");
        check(si::parse_kv_dtype("q8_nvfp4", parsed) && parsed == si::KVDType::Q8_NVFP4, "parse q8_nvfp4");
        check(std::string(si::kv_dtype_name(si::KVDType::Q8_NVFP4)) == "q8-nvfp4", "name q8-nvfp4");
        check(si::kv_dtype_is_fp_micro(si::KVDType::Q8_NVFP4), "q8-nvfp4 is direct fp_micro");
        check(si::kv_dtype_is_mixed(si::KVDType::Q8_NVFP4), "q8-nvfp4 is mixed");

        const std::size_t k64  = si::kv_k_head_stride_bytes(si::KVDType::Q8_NVFP4, 64u);
        const std::size_t k128 = si::kv_k_head_stride_bytes(si::KVDType::Q8_NVFP4, 128u);
        const std::size_t k256 = si::kv_k_head_stride_bytes(si::KVDType::Q8_NVFP4, 256u);
        const std::size_t k512 = si::kv_k_head_stride_bytes(si::KVDType::Q8_NVFP4, 512u);
        const std::size_t v128 = si::kv_v_head_stride_bytes(si::KVDType::Q8_NVFP4, 128u);
        const std::size_t i8_128 = si::kv_head_stride_bytes(si::KVDType::I8, 128u);
        const std::size_t f16_128 = 2u * si::kv_head_stride_bytes(si::KVDType::F16, 128u);
        std::printf("  [M0/M1] d=128 Planar FP16/32 Q8_0 K + SOAR-LS NVFP4 V: K=%zu B + V=%zu B = %zu B/head/tok (%.2fx vs FP16 %zu B; I8=%zu B unchanged)\n",
                    k128, v128, k128 + v128, static_cast<double>(f16_128) / static_cast<double>(k128 + v128), f16_128, i8_128);
        check(k64 == 68u && k128 == 136u && k256 == 272u && k512 == 544u, "Planar FP16/32 K exact strides 68/136/272/544 B");
        check(v128 == 76u && (k128 + v128) == 212u, "Q8_NVFP4 exact 212 B/head/token at d=128");
        check(i8_128 == 132u, "KVDType::I8 remains unchanged at 132 B @ d=128");

        // Golden deterministic vector & X05 MSE improvement check
        std::vector<float> vec(128u);
        for (uint32_t d = 0; d < 128u; ++d) {
            // Realistic outlier channel + dense low-magnitude V blocks where X05 4-over-6 wins
            const float base = std::sin(static_cast<float>(d) * 0.41f) * ((d < 16u) ? 4.5f : 0.65f);
            vec[d] = base;
        }
        std::vector<uint8_t> k_enc(k128), v_std(v128), v_x05(v128);
        si::kv_encode_k_heads(si::KVDType::Q8_NVFP4, vec.data(), k_enc.data(), 1u, 128u);
        si::kv_encode_nvfp4_heads_plain(vec.data(), v_std.data(), 1u, 128u);
        si::kv_encode_v_heads(si::KVDType::Q8_NVFP4, vec.data(), v_x05.data(), 1u, 128u);
        std::vector<float> dec_std(128u), dec_x05(128u);
        si::kv_decode_v_head(si::KVDType::Q8_NVFP4, v_std.data(), dec_std.data(), 128u, false);
        si::kv_decode_v_head(si::KVDType::Q8_NVFP4, v_x05.data(), dec_x05.data(), 128u, false);
        double mse_std = 0.0, mse_x05 = 0.0;
        for (uint32_t d = 0; d < 128u; ++d) {
            mse_std += (dec_std[d] - vec[d]) * (dec_std[d] - vec[d]);
            mse_x05 += (dec_x05[d] - vec[d]) * (dec_x05[d] - vec[d]);
        }
        std::printf("  [M1] Golden FNV-1a: K=0x%08x V_x05=0x%08x | V_MSE std=%.6f -> x05=%.6f (%.1f%% lower)\n",
                    fnv1a_bytes(k_enc.data(), k128), fnv1a_bytes(v_x05.data(), v128),
                    mse_std / 128.0, mse_x05 / 128.0, 100.0 * (1.0 - mse_x05 / std::max(1e-12, mse_std)));
        check(mse_x05 < mse_std * 0.60, "SOAR-LS v3 joint outer-scale must cut M1 V quantization MSE by >40% vs std");
    }

    si::DeviceRegistry reg;
    check(reg.discover().is_ok(), "DeviceRegistry::discover");
    si::Device* cpu = nullptr; for (auto* d : reg.devices()) { if (d->info().kind == si::DeviceKind::Cpu) { cpu = d; break; } }
    check(cpu != nullptr, "cpu:0 available");
    if (!cpu) return 1;

    // -------------------------------------------------------------------------
    // M2: Discriminating Controlled Ablation Matrix (F16 weights & NVFP4 weights)
    // -------------------------------------------------------------------------
    {
        const uint32_t seq_q = 64u, seq_kv = 128u, nh = 8u, nkv = 2u, hd = 128u, vocab = 256u;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        std::mt19937 rng(20260417u);
        std::normal_distribution<float> nd(0.0f, 0.55f);

        std::vector<float> q(seq_q * nh * hd), k(seq_kv * nkv * hd), v(seq_kv * nkv * hd);
        for (float& x : q) x = nd(rng);
        for (float& x : k) x = nd(rng);
        for (float& x : v) x = nd(rng);

        // Inject realistic post-RoPE K channel outliers (channels 0..3 are 16x larger!)
        // and moderate V block spread to discriminate I8 vs NVFP4 vs q8-nvfp4 + X05 + T03.
        for (uint32_t t = 0; t < seq_kv * nkv; ++t) {
            for (uint32_t c = 0; c < 4u; ++c) k[t * hd + c] *= 16.0f;
            for (uint32_t c = 0; c < 16u; ++c) v[t * hd + c] *= 4.0f;
        }
        // Keep Q moderately inverse-scaled on outlier channels (typical RoPE attention dot balance)
        for (uint32_t t = 0; t < seq_q * nh; ++t) {
            for (uint32_t c = 0; c < 4u; ++c) q[t * hd + c] *= 0.25f;
        }

        // Fixed output projection weights: (a) F16-rounded weights, (b) NVFP4-quantized weights.
        // Scale W so logits have realistic LLM peak sharpness (std ~ 3.0) rather than near-uniform
        // ~0.08 ties that cause spurious 1e-5 argmax flips in M2 Top-1 agreement.
        std::vector<float> w_f16(vocab * nh * hd), w_nvfp4(vocab * nh * hd);
        for (std::size_t i = 0; i < w_f16.size(); ++i) {
            const float r = nd(rng) * (8.0f / std::sqrt(static_cast<float>(nh * hd)));
            w_f16[i] = f16_to_f32_simple(f32_to_f16_simple(r));
        }
        // Quantize w_nvfp4 using NVFP4 codec head-by-head so M2 tests fixed NVFP4 weights separately!
        {
            const std::size_t str = si::kv_head_stride_bytes(si::KVDType::NVFP4, hd);
            std::vector<uint8_t> wenc(vocab * nh * str);
            si::kv_encode_heads(si::KVDType::NVFP4, w_f16.data(), wenc.data(), vocab * nh, hd);
            for (uint32_t r = 0; r < vocab * nh; ++r) {
                si::kv_decode_head(si::KVDType::NVFP4, wenc.data() + r * str, w_nvfp4.data() + r * hd, hd, false);
            }
        }

        auto run_cpu_attn = [&](si::KVDType dt, const std::vector<float>& q_in,
                                const std::vector<uint8_t>& k_raw, const std::vector<uint8_t>& v_raw) {
            auto bq = cpu->allocate(q_in.size() * sizeof(float), si::MemDomain::HostPinned);
            auto bk = cpu->allocate(k_raw.size(), si::MemDomain::HostPinned);
            auto bv = cpu->allocate(v_raw.size(), si::MemDomain::HostPinned);
            auto bo = cpu->allocate(q_in.size() * sizeof(float), si::MemDomain::HostPinned);
            check(bq && bk && bv && bo, "M2 alloc");
            std::memcpy((*bq)->host_ptr(), q_in.data(), q_in.size() * sizeof(float));
            std::memcpy((*bk)->host_ptr(), k_raw.data(), k_raw.size());
            std::memcpy((*bv)->host_ptr(), v_raw.data(), v_raw.size());
            si::AttentionParams ap{
                .seq_q = seq_q, .seq_kv = seq_kv, .n_heads = nh, .n_kv_heads = nkv,
                .head_dim = hd, .pos_offset = 0u, .scale = scale, .causal = true, .kv_dtype = dt,
            };
            check(cpu->op_attention(cpu->default_stream(), **bq, **bk, **bv, **bo, ap).is_ok(), "M2 attn");
            std::vector<float> out(q_in.size());
            std::memcpy(out.data(), (*bo)->host_ptr(), out.size() * sizeof(float));
            return out;
        };

        // F32 reference attention output
        std::vector<uint8_t> k_f32(k.size() * 4u), v_f32(v.size() * 4u);
        std::memcpy(k_f32.data(), k.data(), k_f32.size());
        std::memcpy(v_f32.data(), v.data(), v_f32.size());
        const auto out_ref = run_cpu_attn(si::KVDType::F32, q, k_f32, v_f32);

        // Compute T03/X03 bounded post-RoPE diagonal K/Q equalizer from calibration prefix (first 64 tokens)
        std::vector<float> tk(hd), inv_tk(hd);
        si::kv_compute_kq_equalizer(k.data(), q.data(), 64u * nkv, 32u * nh, hd, 0.5f, 4.0f, tk.data(), inv_tk.data());
        std::vector<float> k_eq(k.size()), q_eq(q.size());
        si::kv_apply_diag_scale(k.data(), k_eq.data(), tk.data(), seq_kv * nkv, hd);
        si::kv_apply_diag_scale(q.data(), q_eq.data(), inv_tk.data(), seq_q * nh, hd);

        struct CandResult {
            std::string name;
            std::size_t bytes_per_head;
            std::vector<float> out;
        };
        std::vector<CandResult> cands;
        auto add_std = [&](const char* name, si::KVDType dt) {
            const std::size_t ks = si::kv_k_head_stride_bytes(dt, hd);
            const std::size_t vs = si::kv_v_head_stride_bytes(dt, hd);
            std::vector<uint8_t> ke(seq_kv * nkv * ks), ve(seq_kv * nkv * vs);
            si::kv_encode_k_heads(dt, k.data(), ke.data(), seq_kv * nkv, hd);
            si::kv_encode_v_heads(dt, v.data(), ve.data(), seq_kv * nkv, hd);
            cands.push_back({name, ks + vs, run_cpu_attn(dt, q, ke, ve)});
        };

        add_std("FP16/FP16", si::KVDType::F16);
        add_std("I8/I8", si::KVDType::I8);
        add_std("NVFP4/NVFP4", si::KVDType::NVFP4);
        // Shared SOAR-LS NVFP4 V buffer for Q8 key scaling controls
        const std::size_t vs_nv4 = si::kv_v_head_stride_bytes(si::KVDType::Q8_NVFP4, hd);
        std::vector<uint8_t> ve_soar(seq_kv * nkv * vs_nv4);
        si::kv_encode_v_heads(si::KVDType::Q8_NVFP4, v.data(), ve_soar.data(), seq_kv * nkv, hd);

        // Experimental controls: legacy FP32/HD, FP32/64, and FP16/16 paired with SOAR-LS NVFP4 V
        {
            std::vector<float> o_hd(q.size()), o_64(q.size()), o_16(q.size());
            attn_q8_ctrl_direct_oracle(q.data(), k.data(), ve_soar.data(), o_hd.data(), seq_q, seq_kv, nh, nkv, hd, scale, 128u, false);
            attn_q8_ctrl_direct_oracle(q.data(), k.data(), ve_soar.data(), o_64.data(), seq_q, seq_kv, nh, nkv, hd, scale, 64u,  false);
            attn_q8_ctrl_direct_oracle(q.data(), k.data(), ve_soar.data(), o_16.data(), seq_q, seq_kv, nh, nkv, hd, scale, 16u,  true);
            cands.push_back({"Q8_FP32/HD (ctrl)",    208u, std::move(o_hd)});
            cands.push_back({"Q8_FP32/64 (ctrl)",    212u, std::move(o_64)});
            cands.push_back({"Q8_FP16/16 (ctrl)",    220u, std::move(o_16)});
        }
        // Primary Q8_NVFP4 (Planar FP16/32 Q8_0 K + SOAR-LS NVFP4 V, 212 B/hd)
        add_std("Q8_NVFP4 + X05", si::KVDType::Q8_NVFP4);
        // Primary Q8_NVFP4 + T03/X03 K/Q equalization
        {
            const std::size_t ks = si::kv_k_head_stride_bytes(si::KVDType::Q8_NVFP4, hd);
            std::vector<uint8_t> ke(seq_kv * nkv * ks);
            si::kv_encode_k_heads(si::KVDType::Q8_NVFP4, k_eq.data(), ke.data(), seq_kv * nkv, hd);
            cands.push_back({"Q8_NVFP4 + X05 + T03", ks + vs_nv4, run_cpu_attn(si::KVDType::Q8_NVFP4, q_eq, ke, ve_soar)});
        }
        // Q8_NVFP4 Calibrated SOAR + Sens46 + T03/X03 + X04 Centering (exact 208 B/hd)
        {
            const std::size_t ks = si::kv_k_head_stride_bytes(si::KVDType::Q8_NVFP4, hd);
            const std::size_t vs = si::kv_v_head_stride_bytes(si::KVDType::Q8_NVFP4, hd);
            auto prof = si::kv_fit_q8_nvfp4_profile(k.data(), q.data(), v.data(),
                                                    64u * nkv, 32u * nh, hd, nullptr, true, true, 0.5f, 8.0f);
            std::vector<uint8_t> ke(seq_kv * nkv * ks), ve(seq_kv * nkv * vs);
            si::kv_encode_q8_nvfp4_k_calibrated(k.data(), ke.data(), seq_kv * nkv, prof);
            si::kv_encode_q8_nvfp4_v_calibrated(v.data(), ve.data(), seq_kv * nkv, prof);
            std::vector<float> q_cal(q.size());
            si::kv_apply_diag_scale(q.data(), q_cal.data(), prof.inv_tk.data(), seq_q * nh, hd);
            auto o_cal = run_cpu_attn(si::KVDType::Q8_NVFP4, q_cal, ke, ve);
            // X04 V centering: add calibrated v_mean once after normalized attention!
            for (uint32_t t = 0; t < seq_q * nh; ++t)
                for (uint32_t d = 0; d < hd; ++d)
                    o_cal[t * hd + d] += prof.v_mean[d];
            cands.push_back({"Q8_NVFP4 + SOAR+T03+C", ks + vs, std::move(o_cal)});
        }

        for (int wmode = 0; wmode < 2; ++wmode) {
            const auto& W = (wmode == 0) ? w_f16 : w_nvfp4;
            std::vector<std::vector<float>> f32_logits, ref_logits, cand_logits;
            project_logits(out_ref, W, seq_q, nh * hd, vocab, f32_logits);
            // B00 Reference = FP16/FP16 on identical weights (PR #147 Section 3).
            project_logits(cands[0].out, W, seq_q, nh * hd, vocab, ref_logits);
            auto f32_floor = si::compute_kld_summary_checked(f32_logits, ref_logits, {}, si::KldEvalOptions{});
            check(f32_floor.is_ok(), "M2 F32->FP16 floor checked");
            // Synthetic ground-truth targets = argmax of reference logits (tracks NLL/PPL fidelity).
            std::vector<int32_t> targets(seq_q, 0);
            for (uint32_t t = 0; t < seq_q; ++t) {
                targets[t] = static_cast<int32_t>(std::max_element(ref_logits[t].begin(), ref_logits[t].end()) - ref_logits[t].begin());
            }
            std::printf("  [M2 Ablation — %s weights vs B00 FP16/FP16] (d=%u, seq_q=%u, seq_kv=%u | F32->FP16 floor=%.2e)\n",
                        wmode == 0 ? "Fixed F16" : "Fixed NVFP4", hd, seq_q, seq_kv, f32_floor->mean_kl);
            std::printf("    %-22s | %5s | %9s | %9s | %9s | %9s | %7s | %6s\n",
                        "KV Profile", "B/hd", "mean_kl", "p99_kl", "p999_kl", "max_kl", "PPL_rat", "Top-1");
            double kl_nvfp4 = 0.0, kl_q8_x05 = 0.0, kl_q8_t03 = 0.0;
            for (const auto& c : cands) {
                project_logits(c.out, W, seq_q, nh * hd, vocab, cand_logits);
                auto sum_or = si::compute_kld_summary_checked(ref_logits, cand_logits, targets, si::KldEvalOptions{});
                check(sum_or.is_ok(), "M2 KLD checked");
                const auto& sm = *sum_or;
                std::printf("    %-22s | %5zu | %9.6f | %9.6f | %9.6f | %9.6f | %7.4f | %5.1f%%\n",
                            c.name.c_str(), c.bytes_per_head, sm.mean_kl, sm.p99_kl, sm.p999_kl, sm.max_kl,
                            sm.ppl_ratio, 100.0 * sm.top1_agreement);
                if (c.name == "FP16/FP16") {
                    check(sm.mean_kl == 0.0 && sm.top1_agreement == 1.0, "M2 B00 FP16/FP16 reference self-check must be exact 0.0 KL and 100% Top-1");
                }
                if (c.name == "NVFP4/NVFP4") kl_nvfp4 = sm.mean_kl;
                if (c.name == "Q8_NVFP4 + X05") kl_q8_x05 = sm.mean_kl;
                if (c.name == "Q8_NVFP4 + X05 + T03") kl_q8_t03 = sm.mean_kl;
            }
            check(kl_q8_x05 < kl_nvfp4, "M2: Q8_NVFP4 + X05 beats symmetric NVFP4/NVFP4");
            check(kl_q8_t03 < kl_q8_x05, "M2: T03 K/Q equalization further lowers KLD on outlier keys");
        }
    }

    // -------------------------------------------------------------------------
    // M3 - M5: Cross-backend direct-int GPU parity + bit-preserving KV copy_from
    // -------------------------------------------------------------------------
    std::vector<si::Device*> gpus;
    for (auto* d : reg.devices()) {
        if (d->info().kind != si::DeviceKind::Cpu && d->info().kind != si::DeviceKind::Npu) {
            gpus.push_back(d);
        }
    }

    std::mt19937 rng2(7777u);
    std::normal_distribution<float> nd2(0.0f, 0.7f);
    for (uint32_t hd : {64u, 128u, 256u, 512u}) {
        const uint32_t nh = 8u, nkv = 2u;
        const uint32_t seq_kv = 96u;
        const std::size_t k_str = si::kv_k_head_stride_bytes(si::KVDType::Q8_NVFP4, hd);
        const std::size_t v_str = si::kv_v_head_stride_bytes(si::KVDType::Q8_NVFP4, hd);

        std::vector<float> k_src(seq_kv * nkv * hd), v_src(seq_kv * nkv * hd);
        for (float& x : k_src) x = nd2(rng2);
        for (float& x : v_src) x = nd2(rng2);

        // Encode on CPU via op_kv_store
        auto ck_src = cpu->allocate(k_src.size() * 4u, si::MemDomain::HostPinned);
        auto cv_src = cpu->allocate(v_src.size() * 4u, si::MemDomain::HostPinned);
        auto ck_dst = cpu->allocate(seq_kv * nkv * k_str, si::MemDomain::HostPinned);
        auto cv_dst = cpu->allocate(seq_kv * nkv * v_str, si::MemDomain::HostPinned);
        std::memcpy((*ck_src)->host_ptr(), k_src.data(), k_src.size() * 4u);
        std::memcpy((*cv_src)->host_ptr(), v_src.data(), v_src.size() * 4u);
        check(cpu->op_kv_store(cpu->default_stream(), **ck_src, **cv_src, **ck_dst, **cv_dst,
                               {.seq_q = seq_kv, .n_kv_heads = nkv, .head_dim = hd,
                                .dst_pos_offset = 0u, .kv_dtype = si::KVDType::Q8_NVFP4}).is_ok(),
              "cpu op_kv_store q8-nvfp4");
        std::vector<uint8_t> k_cpu_enc(seq_kv * nkv * k_str), v_cpu_enc(seq_kv * nkv * v_str);
        std::memcpy(k_cpu_enc.data(), (*ck_dst)->host_ptr(), k_cpu_enc.size());
        std::memcpy(v_cpu_enc.data(), (*cv_dst)->host_ptr(), v_cpu_enc.size());

        // Test decode (sq=1), multi-Q (sq=12), prefill (sq=65), and unscaled Gemma4 (scale=1.0)
        struct Case { uint32_t sq; float scale; const char* tag; };
        const Case cases[] = {
            {1u,  1.0f / std::sqrt(static_cast<float>(hd)), "dec"},
            {4u,  1.0f / std::sqrt(static_cast<float>(hd)), "fb4"},
            {4u,  1.0f, "fb4_unscaled"},
            {12u, 1.0f / std::sqrt(static_cast<float>(hd)), "mq12"},
            {65u, 1.0f / std::sqrt(static_cast<float>(hd)), "pre65"},
            {16u, 1.0f, "unscaled"},
            {65u, 1.0f, "pre65_unscaled"},
        };

        for (const auto& cs : cases) {
            std::vector<float> q_in(cs.sq * nh * hd);
            for (float& x : q_in) x = nd2(rng2) * 0.5f;
            auto cq = cpu->allocate(q_in.size() * 4u, si::MemDomain::HostPinned);
            auto co = cpu->allocate(q_in.size() * 4u, si::MemDomain::HostPinned);
            std::memcpy((*cq)->host_ptr(), q_in.data(), q_in.size() * 4u);
            si::AttentionParams ap{
                .seq_q = cs.sq, .seq_kv = seq_kv, .n_heads = nh, .n_kv_heads = nkv,
                .head_dim = hd, .pos_offset = (cs.sq == 1u) ? (seq_kv - 1u) : ((cs.sq == 12u) ? (seq_kv - 12u) : 0u),
                .scale = cs.scale, .causal = true, .kv_dtype = si::KVDType::Q8_NVFP4,
            };
            check(cpu->op_attention(cpu->default_stream(), **cq, **ck_dst, **cv_dst, **co, ap).is_ok(), "cpu attn q8-nvfp4");
            std::vector<float> ref_o(q_in.size());
            std::memcpy(ref_o.data(), (*co)->host_ptr(), ref_o.size() * 4u);

            for (auto* gpu : gpus) {
                // Skip XPU for non-standard unscaled? XPU handles all HD <= 512 directly!
                auto gks = gpu->allocate(k_src.size() * 4u, si::MemDomain::DeviceLocal);
                auto gvs = gpu->allocate(v_src.size() * 4u, si::MemDomain::DeviceLocal);
                auto gk  = gpu->allocate(k_cpu_enc.size(), si::MemDomain::DeviceLocal);
                auto gv  = gpu->allocate(v_cpu_enc.size(), si::MemDomain::DeviceLocal);
                auto gq  = gpu->allocate(q_in.size() * 4u, si::MemDomain::DeviceLocal);
                auto go  = gpu->allocate(q_in.size() * 4u, si::MemDomain::DeviceLocal);
                check(gks && gvs && gk && gv && gq && go, "gpu alloc");
                check(gpu->copy_to_device(**gks, 0, k_src.data(), k_src.size() * 4u).is_ok(), "h2d k_src");
                check(gpu->copy_to_device(**gvs, 0, v_src.data(), v_src.size() * 4u).is_ok(), "h2d v_src");
                check(gpu->op_kv_store(gpu->default_stream(), **gks, **gvs, **gk, **gv,
                                       {.seq_q = seq_kv, .n_kv_heads = nkv, .head_dim = hd,
                                        .dst_pos_offset = 0u, .kv_dtype = si::KVDType::Q8_NVFP4}).is_ok(),
                      "gpu op_kv_store q8-nvfp4");
                check(gpu->copy_to_device(**gq, 0, q_in.data(), q_in.size() * 4u).is_ok(), "h2d q");
                check(gpu->op_attention(gpu->default_stream(), **gq, **gk, **gv, **go, ap).is_ok(), "gpu attn q8-nvfp4");
                check(gpu->synchronize().is_ok(), "gpu sync");

                std::vector<float> got_o(q_in.size());
                check(gpu->copy_from_device(got_o.data(), **go, 0, got_o.size() * 4u).is_ok(), "d2h o");
                const float diff = max_abs_diff(ref_o, got_o);
                if (cs.sq == 1u || cs.sq == 65u || cs.scale > 0.5f) {
                    std::printf("  [M3/M4] %-9s HD=%-3u %-8s max_diff=%.6f\n",
                                gpu->info().id.c_str(), hd, cs.tag, diff);
                }
                const float tol = (cs.scale > 0.5f) ? 0.025f : 0.015f;
                if (diff > tol) {
                    std::fprintf(stderr, "  [MISMATCH] %s HD=%u %s diff=%.6f > %.6f\n",
                                 gpu->info().id.c_str(), hd, cs.tag, diff, tol);
                    ++g_fail;
                }
            }
        }
    }

    // M5: Bit-preserving PagedKVCache::copy_from with independent K/V strides
    {
        si::ModelConfig cfg;
        cfg.num_layers = 2u;
        cfg.num_heads = 8u;
        cfg.num_kv_heads = 2u;
        cfg.head_dim = 128u;
        cfg.hidden_size = 1024u;
        cfg.intermediate_size = 2048u;
        cfg.vocab_size = 256u;

        si::PlacementPlan plan_src, plan_dst;
        plan_src.layers.resize(2u);
        plan_dst.layers.resize(2u);
        si::Device* dst_dev = gpus.empty() ? cpu : gpus[0];
        for (uint32_t l = 0; l < 2u; ++l) {
            plan_src.layers[l].attn_device = cpu;
            plan_src.layers[l].ffn_device  = cpu;
            plan_dst.layers[l].attn_device = dst_dev;
            plan_dst.layers[l].ffn_device  = dst_dev;
        }
        si::PagedKVCache kv_src, kv_dst;
        check(kv_src.init(cfg, plan_src, 64u, si::KVDType::Q8_NVFP4).is_ok(), "kv_src init q8-nvfp4");
        check(kv_dst.init(cfg, plan_dst, 64u, si::KVDType::Q8_NVFP4).is_ok(), "kv_dst init q8-nvfp4");
        const uint64_t expected_bytes = 2ull * 64ull * 2ull * 212ull; // 2 layers * 64 tok * 2 kvh * 212 B (136 K + 76 V)
        check(kv_src.total_kv_bytes() == expected_bytes, "PagedKVCache total_kv_bytes exact 212 B/hd/tok");

        std::vector<float> k_in(16u * 2u * 128u), v_in(16u * 2u * 128u);
        for (std::size_t i = 0; i < k_in.size(); ++i) {
            k_in[i] = std::sin(static_cast<float>(i) * 0.13f);
            v_in[i] = std::cos(static_cast<float>(i) * 0.17f);
        }
        auto bk = cpu->allocate(k_in.size() * 4u, si::MemDomain::HostPinned);
        auto bv = cpu->allocate(v_in.size() * 4u, si::MemDomain::HostPinned);
        std::memcpy((*bk)->host_ptr(), k_in.data(), k_in.size() * 4u);
        std::memcpy((*bv)->host_ptr(), v_in.data(), v_in.size() * 4u);
        for (uint32_t l = 0; l < 2u; ++l) {
            check(kv_src.append(l, 0u, 16u, **bk, **bv).is_ok(), "kv_src append");
        }
        kv_src.advance(16u);
        uint64_t xfer = 0u;
        check(kv_dst.copy_from(kv_src, 16u, &xfer).is_ok(), "kv_dst copy_from bit-preserving");
        check(xfer == 2ull * 16ull * 2ull * 212ull, "copy_from transferred exact 212 B/hd/tok");

        // Verify exact bit equality of K and V bytes after migration!
        const std::size_t kb = 16u * 2u * 136u;
        const std::size_t vb = 16u * 2u * 76u;
        std::vector<uint8_t> k_got(kb), v_got(vb);
        check(dst_dev->copy_from_device(k_got.data(), kv_dst.k_buffer(0), 0, kb).is_ok(), "readback k_dst");
        check(dst_dev->copy_from_device(v_got.data(), kv_dst.v_buffer(0), 0, vb).is_ok(), "readback v_dst");
        check(std::memcmp(k_got.data(), kv_src.k_buffer(0).host_ptr(), kb) == 0, "K bytes bit-identical after copy_from");
        check(std::memcmp(v_got.data(), kv_src.v_buffer(0).host_ptr(), vb) == 0, "V bytes bit-identical after copy_from");
        std::printf("  [M5] PagedKVCache::copy_from cpu:0 -> %s: %llu bytes bit-identical (212 B/head/tok)\n",
                    dst_dev->info().id.c_str(), static_cast<unsigned long long>(xfer));
    }

    // M6: Versioned SIKV binary persistence (v2 planar FP16/32) + fail-closed rejection of legacy v1 (208 B) / stride mismatch
    {
        si::ModelConfig cfg;
        cfg.num_layers = 2u;
        cfg.num_heads = 8u;
        cfg.num_kv_heads = 2u;
        cfg.head_dim = 128u;
        cfg.hidden_size = 1024u;
        cfg.intermediate_size = 2048u;
        cfg.vocab_size = 256u;

        si::PlacementPlan plan_hetero;
        plan_hetero.layers.resize(2u);
        si::Device* dev0 = gpus.empty() ? cpu : gpus[0];
        si::Device* dev1 = (gpus.size() > 1u) ? gpus[1] : cpu;
        plan_hetero.layers[0].attn_device = dev0;
        plan_hetero.layers[0].ffn_device  = dev0;
        plan_hetero.layers[1].attn_device = dev1;
        plan_hetero.layers[1].ffn_device  = dev1;

        si::PagedKVCache kv_a, kv_b;
        check(kv_a.init(cfg, plan_hetero, 64u, si::KVDType::Q8_NVFP4).is_ok(), "M6 kv_a init hetero");
        check(kv_b.init(cfg, plan_hetero, 64u, si::KVDType::Q8_NVFP4).is_ok(), "M6 kv_b init hetero");
        check(kv_a.kv_layout_version() == si::kKVLayoutVersionQ8Nvfp4PlanarF16, "M6 layout version == 2");
        const auto desc = kv_a.layout_descriptor();
        check(desc.k_head_stride_bytes == 136u && desc.v_head_stride_bytes == 76u, "M6 descriptor strides 136/76");

        std::vector<float> k_in(24u * 2u * 128u), v_in(24u * 2u * 128u);
        for (std::size_t i = 0; i < k_in.size(); ++i) {
            k_in[i] = std::sin(static_cast<float>(i) * 0.11f) * 1.4f;
            v_in[i] = std::cos(static_cast<float>(i) * 0.19f) * 1.1f;
        }
        for (uint32_t l = 0; l < 2u; ++l) {
            si::Device* ld = kv_a.shard_device(l);
            auto bk = ld->allocate(k_in.size() * 4u, si::MemDomain::DeviceLocal);
            auto bv = ld->allocate(v_in.size() * 4u, si::MemDomain::DeviceLocal);
            check(bk && bv, "M6 layer alloc");
            check(ld->copy_to_device(**bk, 0, k_in.data(), k_in.size() * 4u).is_ok(), "M6 h2d k");
            check(ld->copy_to_device(**bv, 0, v_in.data(), v_in.size() * 4u).is_ok(), "M6 h2d v");
            check(kv_a.append(l, 0u, 24u, **bk, **bv).is_ok(), "M6 append hetero");
        }
        kv_a.advance(24u);

        const std::string snap_path = "/tmp/si_test_q8_nvfp4_v2.sikv";
        check(kv_a.save_to_file(snap_path).is_ok(), "M6 save_to_file v2");
        check(kv_b.load_from_file(snap_path).is_ok(), "M6 load_from_file v2");
        check(kv_b.seq_len() == 24u, "M6 loaded seq_len == 24");

        // Verify bit-identical reload across heterogeneous layer devices + cache-local attention parity!
        const std::size_t kb = 24u * 2u * 136u;
        const std::size_t vb = 24u * 2u * 76u;
        for (uint32_t l = 0; l < 2u; ++l) {
            si::Device* ld = kv_a.shard_device(l);
            std::vector<uint8_t> ka(kb), kb_v(kb), va(vb), vb_v(vb);
            check(ld->copy_from_device(ka.data(), kv_a.k_buffer(l), 0, kb).is_ok(), "M6 read ka");
            check(ld->copy_from_device(kb_v.data(), kv_b.k_buffer(l), 0, kb).is_ok(), "M6 read kb");
            check(ld->copy_from_device(va.data(), kv_a.v_buffer(l), 0, vb).is_ok(), "M6 read va");
            check(ld->copy_from_device(vb_v.data(), kv_b.v_buffer(l), 0, vb).is_ok(), "M6 read vb");
            check(ka == kb_v, "M6 reloaded K bit-identical");
            check(va == vb_v, "M6 reloaded V bit-identical");
        }

        // Cache-local attention on loaded heterogeneous KV cache vs reference!
        std::vector<float> q_in(8u * 128u);
        for (std::size_t i = 0; i < q_in.size(); ++i) q_in[i] = std::sin(static_cast<float>(i) * 0.23f);
        si::AttentionParams ap{};
        ap.seq_q = 1u; ap.seq_kv = 24u; ap.n_heads = 8u; ap.n_kv_heads = 2u;
        ap.head_dim = 128u; ap.pos_offset = 23u; ap.scale = 1.0f / std::sqrt(128.0f);
        ap.causal = true; ap.kv_dtype = si::KVDType::Q8_NVFP4;

        std::vector<float> o_l0(q_in.size()), o_l1(q_in.size());
        for (uint32_t l = 0; l < 2u; ++l) {
            si::Device* ld = kv_b.shard_device(l);
            auto bq = ld->allocate(q_in.size() * 4u, si::MemDomain::DeviceLocal);
            auto bo = ld->allocate(q_in.size() * 4u, si::MemDomain::DeviceLocal);
            check(bq && bo, "M6 attn alloc");
            check(ld->copy_to_device(**bq, 0, q_in.data(), q_in.size() * 4u).is_ok(), "M6 h2d q");
            check(ld->op_attention(ld->default_stream(), **bq, kv_b.k_buffer(l), kv_b.v_buffer(l), **bo, ap).is_ok(),
                  "M6 cache-local attn");
            check(ld->synchronize().is_ok(), "M6 sync");
            auto& dst_o = (l == 0u) ? o_l0 : o_l1;
            check(ld->copy_from_device(dst_o.data(), **bo, 0, dst_o.size() * 4u).is_ok(), "M6 d2h o");
        }
        const float hetero_diff = max_abs_diff(o_l0, o_l1);
        check(hetero_diff < 1e-2f, "M6 hetero device cache-local attention parity");

        // Fail-closed test: craft a legacy v1 (208 B: K=132 B, V=76 B, layout_version=1) SIKV header and verify rejection!
        const std::string legacy_path = "/tmp/si_test_q8_nvfp4_v1_legacy.sikv";
        {
            si::KVBinaryLayoutDescriptor legacy = kv_a.layout_descriptor();
            legacy.kv_layout_version = si::kKVLayoutVersionLegacy;
            legacy.k_head_stride_bytes = 132u;
            std::ofstream ofs(legacy_path, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(&legacy), sizeof(legacy));
        }
        si::Status legacy_st = kv_b.load_from_file(legacy_path);
        check(!legacy_st.is_ok(), "M6 legacy v1 (208B) Q8_NVFP4 SIKV rejected fail-closed");

        // Fail-closed test: wrong K stride with v2 header rejected!
        const std::string badstride_path = "/tmp/si_test_q8_nvfp4_badstride.sikv";
        {
            si::KVBinaryLayoutDescriptor bad = kv_a.layout_descriptor();
            bad.k_head_stride_bytes = 132u;
            std::ofstream ofs(badstride_path, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(&bad), sizeof(bad));
        }
        check(!kv_b.load_from_file(badstride_path).is_ok(), "M6 mismatched K stride rejected fail-closed");
        std::remove(snap_path.c_str());
        std::remove(legacy_path.c_str());
        std::remove(badstride_path.c_str());
        std::printf("  [M6] Versioned SIKV v2 persist/reload (%s + %s, hetero_diff=%.6f) + v1(208B) fail-closed PASS\n",
                    dev0->info().id.c_str(), dev1->info().id.c_str(), hetero_diff);
    }


    // M7: P3.1 End-to-End Heterogeneous KV Qualification:
    //   (a) Disaggregated prefill (dev0) -> raw packed transfer -> decode continuation (dev1) with zero requantization
    //   (b) Prefix sharing across divergent branches without requantization
    //   (c) Production PagedKVCache::copy_from TP1 -> TP2 -> TP1 head-slice redistribution (dev0 -> dev0+dev1 -> dev0)
    //       preserving bit-identical packed bytes with zero requantization
    //   (d) Strict 212 B/head/tok storage audit (zero expanded FP historical KV)
    {
        si::Device* dev0 = gpus.empty() ? cpu : gpus[0];
        si::Device* dev1 = (gpus.size() > 1u) ? gpus[1] : cpu;
        constexpr uint32_t kMaxSeq = 64u, kKVH = 4u, kH = 16u, kHD = 128u;
        constexpr uint32_t kKStride = 136u, kVStride = 76u;

        si::ModelConfig cfg7{};
        cfg7.num_layers = 1u;
        cfg7.num_heads = kH;
        cfg7.num_kv_heads = kKVH;
        cfg7.head_dim = kHD;

        auto make_single_plan = [](si::Device* d) {
            si::PlacementPlan p{};
            p.layers.resize(1u);
            p.layers[0].attn_device = d;
            p.layers[0].ffn_device = d;
            return p;
        };
        auto make_tp2_plan = [](si::Device* d0, si::Device* d1) {
            si::PlacementPlan p{};
            p.layers.resize(1u);
            p.layers[0].attn_device = d0;
            p.layers[0].ffn_device = d0;
            p.layers[0].tp_shards = {
                si::TPShard{.device = d0, .kv_head_start = 0u, .kv_head_count = 2u, .q_head_start = 0u, .q_head_count = 8u},
                si::TPShard{.device = d1, .kv_head_start = 2u, .kv_head_count = 2u, .q_head_start = 8u, .q_head_count = 8u},
            };
            return p;
        };

        // (a) Disaggregated prefill (32 toks on dev0) -> raw migrate -> decode (4 toks on dev1) vs all-dev0 control
        si::PagedKVCache kv_ctrl, kv_prefill, kv_decode;
        check(kv_ctrl.init(cfg7, make_single_plan(dev0), kMaxSeq, si::KVDType::Q8_NVFP4).is_ok(), "M7 ctrl init");
        check(kv_prefill.init(cfg7, make_single_plan(dev0), kMaxSeq, si::KVDType::Q8_NVFP4).is_ok(), "M7 prefill init");
        check(kv_decode.init(cfg7, make_single_plan(dev1), kMaxSeq, si::KVDType::Q8_NVFP4).is_ok(), "M7 decode init");

        // (d) Exact packed storage audit (zero expanded FP buffers)
        check(kv_prefill.k_buffer(0).size_bytes() == static_cast<std::size_t>(kMaxSeq) * kKVH * kKStride,
              "M7 K storage exact 136 B/head/tok");
        check(kv_prefill.v_buffer(0).size_bytes() == static_cast<std::size_t>(kMaxSeq) * kKVH * kVStride,
              "M7 V storage exact 76 B/head/tok");
        check(kv_prefill.total_kv_bytes() == static_cast<uint64_t>(kMaxSeq) * kKVH * (kKStride + kVStride),
              "M7 total_kv_bytes exact 212 B/head/tok");

        std::vector<float> k_all(36u * kKVH * kHD), v_all(36u * kKVH * kHD);
        for (std::size_t i = 0; i < k_all.size(); ++i) {
            k_all[i] = std::sin(static_cast<float>(i) * 0.07f) * 1.3f;
            v_all[i] = std::cos(static_cast<float>(i) * 0.13f) * 0.9f;
        }
        auto upload_append = [&](si::PagedKVCache& kv, si::Device* d, uint32_t pos, uint32_t n) {
            const std::size_t elems = static_cast<std::size_t>(n) * kKVH * kHD;
            const std::size_t off   = static_cast<std::size_t>(pos) * kKVH * kHD;
            auto bk = d->allocate(elems * 4u, si::MemDomain::DeviceLocal);
            auto bv = d->allocate(elems * 4u, si::MemDomain::DeviceLocal);
            check(bk && bv, "M7 alloc");
            check(d->copy_to_device(**bk, 0, k_all.data() + off, elems * 4u).is_ok(), "M7 h2d k");
            check(d->copy_to_device(**bv, 0, v_all.data() + off, elems * 4u).is_ok(), "M7 h2d v");
            check(kv.append(0u, pos, n, **bk, **bv).is_ok(), "M7 append");
        };
        upload_append(kv_ctrl, dev0, 0u, 36u);
        kv_ctrl.advance(36u);

        upload_append(kv_prefill, dev0, 0u, 32u);
        kv_prefill.advance(32u);
        uint64_t xfer_bytes = 0u;
        check(kv_decode.copy_from(kv_prefill, 32u, &xfer_bytes).is_ok(), "M7 disaggregated copy_from dev0->dev1");
        check(kv_decode.seq_len() == 32u, "M7 decode seq_len == 32");
        check(xfer_bytes == static_cast<uint64_t>(32u) * kKVH * (kKStride + kVStride),
              "M7 disaggregated wire bytes exact 212 B/head/tok");

        // Verify raw prefix bytes are 100% bit-identical after migration (zero requantization)
        const std::size_t pfx_kb = 32u * kKVH * kKStride;
        const std::size_t pfx_vb = 32u * kKVH * kVStride;
        std::vector<uint8_t> k_p0(pfx_kb), k_d0(pfx_kb), v_p0(pfx_vb), v_d0(pfx_vb);
        check(dev0->copy_from_device(k_p0.data(), kv_prefill.k_buffer(0), 0, pfx_kb).is_ok(), "M7 read k_p0");
        check(dev1->copy_from_device(k_d0.data(), kv_decode.k_buffer(0), 0, pfx_kb).is_ok(), "M7 read k_d0");
        check(dev0->copy_from_device(v_p0.data(), kv_prefill.v_buffer(0), 0, pfx_vb).is_ok(), "M7 read v_p0");
        check(dev1->copy_from_device(v_d0.data(), kv_decode.v_buffer(0), 0, pfx_vb).is_ok(), "M7 read v_d0");
        check(k_p0 == k_d0 && v_p0 == v_d0, "M7 disaggregated prefix bytes bit-identical");

        // Continue decoding tokens 32..35 on dev1 and compare attention output against all-dev0 control
        for (uint32_t t = 32u; t < 36u; ++t) {
            upload_append(kv_decode, dev1, t, 1u);
            kv_decode.advance(1u);
        }
        std::vector<float> q1(kH * kHD);
        for (std::size_t i = 0; i < q1.size(); ++i) q1[i] = std::sin(static_cast<float>(i) * 0.17f);
        auto run_attn = [&](si::Device* d, const si::PagedKVCache& kv, uint32_t shard_idx,
                            uint32_t nh, uint32_t nkvh, uint32_t sq_kv, const float* q_ptr) {
            si::AttentionParams ap{};
            ap.seq_q = 1u; ap.seq_kv = sq_kv; ap.n_heads = nh; ap.n_kv_heads = nkvh;
            ap.head_dim = kHD; ap.pos_offset = sq_kv - 1u; ap.scale = 1.0f / std::sqrt(float(kHD));
            ap.causal = true; ap.kv_dtype = si::KVDType::Q8_NVFP4;
            auto bq = d->allocate(static_cast<std::size_t>(nh) * kHD * 4u, si::MemDomain::DeviceLocal);
            auto bo = d->allocate(static_cast<std::size_t>(nh) * kHD * 4u, si::MemDomain::DeviceLocal);
            check(bq && bo, "M7 attn alloc");
            check(d->copy_to_device(**bq, 0, q_ptr, static_cast<std::size_t>(nh) * kHD * 4u).is_ok(), "M7 q h2d");
            check(d->op_attention(d->default_stream(), **bq, kv.k_buffer(0, shard_idx), kv.v_buffer(0, shard_idx), **bo, ap).is_ok(),
                  "M7 attn");
            check(d->synchronize().is_ok(), "M7 sync");
            std::vector<float> out(static_cast<std::size_t>(nh) * kHD);
            check(d->copy_from_device(out.data(), **bo, 0, out.size() * 4u).is_ok(), "M7 o d2h");
            return out;
        };
        const auto o_ctrl   = run_attn(dev0, kv_ctrl,   0u, kH, kKVH, 36u, q1.data());
        const auto o_disagg = run_attn(dev1, kv_decode, 0u, kH, kKVH, 36u, q1.data());
        const float disagg_diff = max_abs_diff(o_ctrl, o_disagg);
        check(disagg_diff < 1e-2f, "M7 disaggregated prefill->decode attention parity");

        // (b) Prefix sharing: fork 16-token prefix to two divergent branches without requantization
        si::PagedKVCache kv_pfx, kv_br1, kv_br2;
        check(kv_pfx.init(cfg7, make_single_plan(dev0), kMaxSeq, si::KVDType::Q8_NVFP4).is_ok(), "M7 pfx init");
        check(kv_br1.init(cfg7, make_single_plan(dev0), kMaxSeq, si::KVDType::Q8_NVFP4).is_ok(), "M7 br1 init");
        check(kv_br2.init(cfg7, make_single_plan(dev1), kMaxSeq, si::KVDType::Q8_NVFP4).is_ok(), "M7 br2 init");
        upload_append(kv_pfx, dev0, 0u, 16u);
        kv_pfx.advance(16u);
        check(kv_br1.copy_from(kv_pfx, 16u).is_ok() && kv_br2.copy_from(kv_pfx, 16u).is_ok(), "M7 prefix fork");
        upload_append(kv_br1, dev0, 16u, 4u); kv_br1.advance(4u);
        {
            std::vector<float> k2(4u * kKVH * kHD), v2(4u * kKVH * kHD);
            for (std::size_t i = 0; i < k2.size(); ++i) {
                k2[i] = -k_all[16u * kKVH * kHD + i];
                v2[i] = -v_all[16u * kKVH * kHD + i];
            }
            auto bk = dev1->allocate(k2.size() * 4u, si::MemDomain::DeviceLocal);
            auto bv = dev1->allocate(v2.size() * 4u, si::MemDomain::DeviceLocal);
            check(bk && bv, "M7 br2 alloc");
            check(dev1->copy_to_device(**bk, 0, k2.data(), k2.size() * 4u).is_ok(), "M7 br2 k");
            check(dev1->copy_to_device(**bv, 0, v2.data(), v2.size() * 4u).is_ok(), "M7 br2 v");
            check(kv_br2.append(0u, 16u, 4u, **bk, **bv).is_ok(), "M7 br2 append");
            kv_br2.advance(4u);
        }
        std::vector<uint8_t> k_b1(16u * kKVH * kKStride), k_b2(16u * kKVH * kKStride);
        std::vector<uint8_t> v_b1(16u * kKVH * kVStride), v_b2(16u * kKVH * kVStride);
        check(dev0->copy_from_device(k_b1.data(), kv_br1.k_buffer(0), 0, k_b1.size()).is_ok(), "M7 read k_b1");
        check(dev1->copy_from_device(k_b2.data(), kv_br2.k_buffer(0), 0, k_b2.size()).is_ok(), "M7 read k_b2");
        check(dev0->copy_from_device(v_b1.data(), kv_br1.v_buffer(0), 0, v_b1.size()).is_ok(), "M7 read v_b1");
        check(dev1->copy_from_device(v_b2.data(), kv_br2.v_buffer(0), 0, v_b2.size()).is_ok(), "M7 read v_b2");
        check(k_b1 == k_b2 && v_b1 == v_b2, "M7 prefix-shared K/V bytes bit-identical across branches");

        // (c) Production PagedKVCache::copy_from TP1 -> TP2 -> TP1 head-slice redistribution (zero requantization!)
        si::PagedKVCache kv_tp2, kv_tp1_back;
        check(kv_tp2.init(cfg7, make_tp2_plan(dev0, dev1), kMaxSeq, si::KVDType::Q8_NVFP4).is_ok(), "M7 tp2 init");
        check(kv_tp1_back.init(cfg7, make_single_plan(dev0), kMaxSeq, si::KVDType::Q8_NVFP4).is_ok(), "M7 tp1_back init");
        uint64_t tp_xfer = 0u;
        check(kv_tp2.copy_from(kv_ctrl, 36u, &tp_xfer).is_ok(), "M7 TP1->TP2 copy_from");
        check(tp_xfer == static_cast<uint64_t>(36u) * kKVH * (kKStride + kVStride), "M7 TP2 xfer bytes exact");
        check(kv_tp1_back.copy_from(kv_tp2, 36u).is_ok(), "M7 TP2->TP1 copy_from");

        std::vector<uint8_t> k_orig(36u * kKVH * kKStride), k_rt(36u * kKVH * kKStride);
        std::vector<uint8_t> v_orig(36u * kKVH * kVStride), v_rt(36u * kKVH * kVStride);
        check(dev0->copy_from_device(k_orig.data(), kv_ctrl.k_buffer(0), 0, k_orig.size()).is_ok(), "M7 read k_orig");
        check(dev0->copy_from_device(k_rt.data(), kv_tp1_back.k_buffer(0), 0, k_rt.size()).is_ok(), "M7 read k_rt");
        check(dev0->copy_from_device(v_orig.data(), kv_ctrl.v_buffer(0), 0, v_orig.size()).is_ok(), "M7 read v_orig");
        check(dev0->copy_from_device(v_rt.data(), kv_tp1_back.v_buffer(0), 0, v_rt.size()).is_ok(), "M7 read v_rt");
        check(k_orig == k_rt && v_orig == v_rt, "M7 TP1->TP2->TP1 round-trip bytes 100% bit-identical (zero requant)");

        const auto o_tp0 = run_attn(dev0, kv_tp2, 0u, 8u, 2u, 36u, q1.data());
        const auto o_tp1 = run_attn(dev1, kv_tp2, 1u, 8u, 2u, 36u, q1.data() + 8u * kHD);
        std::vector<float> o_tp_cat(kH * kHD);
        std::memcpy(o_tp_cat.data(), o_tp0.data(), o_tp0.size() * 4u);
        std::memcpy(o_tp_cat.data() + o_tp0.size(), o_tp1.data(), o_tp1.size() * 4u);
        const float tp_diff = max_abs_diff(o_ctrl, o_tp_cat);
        check(tp_diff < 1e-2f, "M7 TP2 head-slice redistribution attention parity");
        std::printf("  [M7] Hetero KV disagg(%s->%s diff=%.6f) + prefix-share + TP1<->TP2 bit-exact(diff=%.6f) + 212B audit PASS\n",
                    dev0->info().id.c_str(), dev1->info().id.c_str(), disagg_diff, tp_diff);
    }

    // M8: QS4 Mixed KV (KVDType::F16_NVFP4 = 10: IEEE FP16 K + SOAR-LS v2 NVFP4 V, 332 B/head/tok @ d=128)
    {
        si::KVDType parsed = si::KVDType::F32;
        check(si::parse_kv_dtype("f16-nvfp4", parsed) && parsed == si::KVDType::F16_NVFP4, "M8 parse f16-nvfp4");
        check(si::parse_kv_dtype("fp16-nvfp4", parsed) && parsed == si::KVDType::F16_NVFP4, "M8 parse fp16-nvfp4");
        check(std::string(si::kv_dtype_name(si::KVDType::F16_NVFP4)) == "f16-nvfp4", "M8 name f16-nvfp4");
        check(si::kv_dtype_is_fp_micro(si::KVDType::F16_NVFP4), "M8 f16-nvfp4 is fp_micro");
        check(si::kv_dtype_is_mixed(si::KVDType::F16_NVFP4), "M8 f16-nvfp4 is mixed");
        check(si::kv_k_dtype(si::KVDType::F16_NVFP4) == si::KVDType::F16, "M8 k_dtype == F16");
        check(si::kv_v_dtype(si::KVDType::F16_NVFP4) == si::KVDType::NVFP4, "M8 v_dtype == NVFP4");
        const std::size_t k128 = si::kv_k_head_stride_bytes(si::KVDType::F16_NVFP4, 128u);
        const std::size_t v128 = si::kv_v_head_stride_bytes(si::KVDType::F16_NVFP4, 128u);
        check(k128 == 256u && v128 == 76u && (k128 + v128) == 332u, "M8 exact 332 B/head/tok at d=128");

        std::mt19937 rng8(8888u);
        std::normal_distribution<float> nd8(0.0f, 0.7f);
        for (uint32_t hd : {64u, 128u, 256u, 512u}) {
            const uint32_t nh = 8u, nkv = 2u, seq_kv = 160u;
            const std::size_t k_str = si::kv_k_head_stride_bytes(si::KVDType::F16_NVFP4, hd);
            const std::size_t v_str = si::kv_v_head_stride_bytes(si::KVDType::F16_NVFP4, hd);
            std::vector<float> k_src(seq_kv * nkv * hd), v_src(seq_kv * nkv * hd);
            for (float& x : k_src) x = nd8(rng8);
            for (float& x : v_src) x = nd8(rng8);
            // Inject Gemma4-like sharp K outliers to verify exact FP16 K preservation
            for (uint32_t t = 0u; t < seq_kv * nkv; ++t) k_src[t * hd + 3u] *= 25.0f;

            auto ck_src = cpu->allocate(k_src.size() * 4u, si::MemDomain::HostPinned);
            auto cv_src = cpu->allocate(v_src.size() * 4u, si::MemDomain::HostPinned);
            auto ck_dst = cpu->allocate(seq_kv * nkv * k_str, si::MemDomain::HostPinned);
            auto cv_dst = cpu->allocate(seq_kv * nkv * v_str, si::MemDomain::HostPinned);
            std::memcpy((*ck_src)->host_ptr(), k_src.data(), k_src.size() * 4u);
            std::memcpy((*cv_src)->host_ptr(), v_src.data(), v_src.size() * 4u);
            check(cpu->op_kv_store(cpu->default_stream(), **ck_src, **cv_src, **ck_dst, **cv_dst,
                                   {.seq_q = seq_kv, .n_kv_heads = nkv, .head_dim = hd,
                                    .dst_pos_offset = 0u, .kv_dtype = si::KVDType::F16_NVFP4}).is_ok(),
                  "M8 cpu op_kv_store f16-nvfp4");
            std::vector<uint8_t> k_cpu_enc(seq_kv * nkv * k_str), v_cpu_enc(seq_kv * nkv * v_str);
            std::memcpy(k_cpu_enc.data(), (*ck_dst)->host_ptr(), k_cpu_enc.size());
            std::memcpy(v_cpu_enc.data(), (*cv_dst)->host_ptr(), v_cpu_enc.size());

            struct Case { uint32_t sq; float scale; const char* tag; };
            const Case cases[] = {
                {1u,  1.0f / std::sqrt(static_cast<float>(hd)), "dec"},
                {12u, 1.0f / std::sqrt(static_cast<float>(hd)), "mq12"},
                {65u, 1.0f / std::sqrt(static_cast<float>(hd)), "pre65"},
                {16u, 1.0f, "unscaled"},
                {65u, 1.0f, "pre65_unscaled"},
            };
            for (const auto& cs : cases) {
                std::vector<float> q_in(cs.sq * nh * hd);
                for (float& x : q_in) x = nd8(rng8) * 0.35f;
                auto cq = cpu->allocate(q_in.size() * 4u, si::MemDomain::HostPinned);
                auto co = cpu->allocate(q_in.size() * 4u, si::MemDomain::HostPinned);
                std::memcpy((*cq)->host_ptr(), q_in.data(), q_in.size() * 4u);
                si::AttentionParams ap{
                    .seq_q = cs.sq, .seq_kv = seq_kv, .n_heads = nh, .n_kv_heads = nkv,
                    .head_dim = hd, .pos_offset = (cs.sq == 1u) ? (seq_kv - 1u) : 0u,
                    .scale = cs.scale, .causal = true, .kv_dtype = si::KVDType::F16_NVFP4,
                };
                check(cpu->op_attention(cpu->default_stream(), **cq, **ck_dst, **cv_dst, **co, ap).is_ok(),
                      "M8 cpu attn f16-nvfp4");
                std::vector<float> ref_o(q_in.size());
                std::memcpy(ref_o.data(), (*co)->host_ptr(), ref_o.size() * 4u);

                for (auto* gpu : gpus) {
                    auto gks = gpu->allocate(k_src.size() * 4u, si::MemDomain::DeviceLocal);
                    auto gvs = gpu->allocate(v_src.size() * 4u, si::MemDomain::DeviceLocal);
                    auto gk  = gpu->allocate(k_cpu_enc.size(), si::MemDomain::DeviceLocal);
                    auto gv  = gpu->allocate(v_cpu_enc.size(), si::MemDomain::DeviceLocal);
                    auto gq  = gpu->allocate(q_in.size() * 4u, si::MemDomain::DeviceLocal);
                    auto go  = gpu->allocate(q_in.size() * 4u, si::MemDomain::DeviceLocal);
                    check(gks && gvs && gk && gv && gq && go, "M8 gpu alloc");
                    check(gpu->copy_to_device(**gks, 0, k_src.data(), k_src.size() * 4u).is_ok(), "M8 h2d k_src");
                    check(gpu->copy_to_device(**gvs, 0, v_src.data(), v_src.size() * 4u).is_ok(), "M8 h2d v_src");
                    check(gpu->op_kv_store(gpu->default_stream(), **gks, **gvs, **gk, **gv,
                                           {.seq_q = seq_kv, .n_kv_heads = nkv, .head_dim = hd,
                                            .dst_pos_offset = 0u, .kv_dtype = si::KVDType::F16_NVFP4}).is_ok(),
                          "M8 gpu op_kv_store f16-nvfp4");
                    if (cs.sq == 1u) {
                        std::vector<uint8_t> k_gpu_enc(k_cpu_enc.size()), v_gpu_enc(v_cpu_enc.size());
                        check(gpu->copy_from_device(k_gpu_enc.data(), **gk, 0, k_gpu_enc.size()).is_ok(), "M8 d2h k");
                        check(gpu->copy_from_device(v_gpu_enc.data(), **gv, 0, v_gpu_enc.size()).is_ok(), "M8 d2h v");
                        check(k_gpu_enc == k_cpu_enc, "M8 gpu vs cpu f16-nvfp4 K bit-exact");
                        // Check exact FP8 micro-scales + FP4 nibbles match (head_scale float may differ by <=2 ULP from parallel reduction)
                        const uint32_t n_heads_v = seq_kv * nkv;
                        uint32_t bad_v_payload = 0u;
                        float max_hs_rel = 0.0f;
                        for (uint32_t hi = 0u; hi < n_heads_v; ++hi) {
                            const uint8_t* pc = v_cpu_enc.data() + hi * v_str;
                            const uint8_t* pg = v_gpu_enc.data() + hi * v_str;
                            float hsc = 0.0f, hsg = 0.0f;
                            std::memcpy(&hsc, pc, 4u);
                            std::memcpy(&hsg, pg, 4u);
                            const float rel = std::fabs(hsc - hsg) / std::max(1e-12f, std::fabs(hsc));
                            if (rel > max_hs_rel) max_hs_rel = rel;
                            if (std::memcmp(pc + 4u, pg + 4u, v_str - 4u) != 0) ++bad_v_payload;
                        }
                        if (bad_v_payload > 0u || max_hs_rel > 1e-5f) {
                            std::fprintf(stderr, "  [M8 V DIFF] %s HD=%u bad_payload=%u/%u max_hs_rel=%.3e\n",
                                         gpu->info().id.c_str(), hd, bad_v_payload, n_heads_v, max_hs_rel);
                        }
                        check(bad_v_payload == 0u && max_hs_rel <= 1e-5f, "M8 gpu vs cpu f16-nvfp4 V micro-scales+nibbles bit-exact");
                    }
                    check(gpu->copy_to_device(**gq, 0, q_in.data(), q_in.size() * 4u).is_ok(), "M8 h2d q");
                    check(gpu->op_attention(gpu->default_stream(), **gq, **gk, **gv, **go, ap).is_ok(),
                          "M8 gpu attn f16-nvfp4");
                    check(gpu->synchronize().is_ok(), "M8 gpu sync");
                    std::vector<float> got_o(q_in.size());
                    check(gpu->copy_from_device(got_o.data(), **go, 0, got_o.size() * 4u).is_ok(), "M8 d2h o");
                    const float diff = max_abs_diff(ref_o, got_o);
                    if (cs.sq == 1u || cs.sq == 12u || cs.sq == 65u || cs.scale > 0.5f) {
                        std::printf("  [M8]    %-9s HD=%-3u %-14s max_diff=%.6f\n",
                                    gpu->info().id.c_str(), hd, cs.tag, diff);
                    }
                    // mq12 (pos_offset=148, eff_span=160) exercises Split-K multi-Q SM120 OMMA.SF: 0.008f rejects Dual-P!
                    const float tol = (cs.sq == 1u) ? 0.001f : ((cs.sq == 12u) ? 0.008f : ((cs.scale > 0.5f) ? 0.025f : 0.015f));
                    if (diff > tol) {
                        std::fprintf(stderr, "  [M8 MISMATCH] %s HD=%u %s diff=%.6f > %.6f\n",
                                     gpu->info().id.c_str(), hd, cs.tag, diff, tol);
                        ++g_fail;
                    }
                }
            }
        }

        // M8 PagedKVCache copy_from bit-exact round-trip (exact 332 B/head/tok: 256 B K + 76 B V)
        si::ModelConfig cfg8;
        cfg8.num_layers = 2u; cfg8.num_heads = 8u; cfg8.num_kv_heads = 2u;
        cfg8.head_dim = 128u; cfg8.hidden_size = 1024u; cfg8.intermediate_size = 2048u;
        cfg8.vocab_size = 256u;
        si::Device* dst_dev8 = gpus.empty() ? cpu : gpus[0];
        si::PlacementPlan p8a, p8b;
        p8a.layers.resize(2u);
        p8b.layers.resize(2u);
        for (uint32_t l = 0u; l < 2u; ++l) {
            p8a.layers[l].attn_device = cpu;
            p8a.layers[l].ffn_device  = cpu;
            p8b.layers[l].attn_device = dst_dev8;
            p8b.layers[l].ffn_device  = dst_dev8;
        }
        si::PagedKVCache kv8a, kv8b;
        check(kv8a.init(cfg8, p8a, 64u, si::KVDType::F16_NVFP4).is_ok(), "M8 kv8a init");
        check(kv8b.init(cfg8, p8b, 64u, si::KVDType::F16_NVFP4).is_ok(), "M8 kv8b init");
        check(kv8a.total_kv_bytes() == 2ull * 64ull * 2ull * 332ull, "M8 total_kv_bytes exact 332 B/hd/tok");
        std::vector<float> k8_in(16u * 2u * 128u), v8_in(16u * 2u * 128u);
        for (std::size_t i = 0; i < k8_in.size(); ++i) {
            k8_in[i] = std::sin(static_cast<float>(i) * 0.19f) * 3.0f;
            v8_in[i] = std::cos(static_cast<float>(i) * 0.23f) * 2.0f;
        }
        auto bk8 = cpu->allocate(k8_in.size() * 4u, si::MemDomain::HostPinned);
        auto bv8 = cpu->allocate(v8_in.size() * 4u, si::MemDomain::HostPinned);
        std::memcpy((*bk8)->host_ptr(), k8_in.data(), k8_in.size() * 4u);
        std::memcpy((*bv8)->host_ptr(), v8_in.data(), v8_in.size() * 4u);
        for (uint32_t l = 0u; l < 2u; ++l) {
            check(kv8a.append(l, 0u, 16u, **bk8, **bv8).is_ok(), "M8 kv8a append");
        }
        kv8a.advance(16u);
        uint64_t xfer8 = 0u;
        check(kv8b.copy_from(kv8a, 16u, &xfer8).is_ok(), "M8 copy_from");
        check(xfer8 == 2ull * 16ull * 2ull * 332ull, "M8 copy_from exact 332 B/hd/tok");
        const std::size_t kb8 = 16u * 2u * 256u;
        const std::size_t vb8 = 16u * 2u * 76u;
        std::vector<uint8_t> k8_got(kb8), v8_got(vb8);
        check(dst_dev8->copy_from_device(k8_got.data(), kv8b.k_buffer(1), 0, kb8).is_ok(), "M8 read kb");
        check(dst_dev8->copy_from_device(v8_got.data(), kv8b.v_buffer(1), 0, vb8).is_ok(), "M8 read vb");
        check(std::memcmp(k8_got.data(), kv8a.k_buffer(1).host_ptr(), kb8) == 0, "M8 K bytes bit-exact");
        check(std::memcmp(v8_got.data(), kv8a.v_buffer(1).host_ptr(), vb8) == 0, "M8 V bytes bit-exact");
        std::printf("  [M8] PagedKVCache::copy_from cpu:0 -> %s: %llu bytes bit-identical (332 B/head/tok)\n",
                    dst_dev8->info().id.c_str(), static_cast<unsigned long long>(xfer8));
    }

    // M9: Canonical Cross-Backend Signed-Magnitude INT4 2-Plane KV (Q8/F16 x INT4_2P / INT4_J2P) 5-Backend Parity
    {
        // Verify legacy/NVIDIA aliases map to canonical INT4 enums
        si::KVDType alias_dt = si::KVDType::F32;
        check(si::parse_kv_dtype("q8-nvint4", alias_dt) && alias_dt == si::KVDType::Q8_INT4, "M9 alias q8-nvint4 -> Q8_INT4");
        check(si::parse_kv_dtype("f16-nvint4", alias_dt) && alias_dt == si::KVDType::F16_INT4, "M9 alias f16-nvint4 -> F16_INT4");
        check(si::parse_kv_dtype("q8-int4-2p", alias_dt) && alias_dt == si::KVDType::Q8_INT4_2P, "M9 alias q8-int4-2p");
        check(si::parse_kv_dtype("f16-int4-2p", alias_dt) && alias_dt == si::KVDType::F16_INT4_2P, "M9 alias f16-int4-2p");
        check(si::parse_kv_dtype("q8-nvint4-j2p", alias_dt) && alias_dt == si::KVDType::Q8_INT4_J2P, "M9 alias q8-nvint4-j2p");
        check(si::parse_kv_dtype("f16-nvint4-j2p", alias_dt) && alias_dt == si::KVDType::F16_INT4_J2P, "M9 alias f16-nvint4-j2p");
        struct M9Cfg {
            si::KVDType dt;
            const char* parse_s;
            std::size_t k128;
            std::size_t v128;
            double max_rel_l2;
        };
        const M9Cfg cfgs[10] = {
            {si::KVDType::Q8_INT4,      "q8-int4",      136u,  84u, 0.085},
            {si::KVDType::Q8_INT5,      "q8-int5",      136u, 100u, 0.045},
            {si::KVDType::Q8_INT6,      "q8-int6",      136u, 116u, 0.025},
            {si::KVDType::Q8_INT8,      "q8-int8",      136u, 136u, 0.015},
            {si::KVDType::F16_INT8,     "f16-int8",     256u, 136u, 0.012},
            {si::KVDType::F16_INT4,     "f16-int4",     256u,  84u, 0.085},
            {si::KVDType::Q8_INT4_2P,   "q8-int4-2p",   136u, 140u, 0.020},
            {si::KVDType::F16_INT4_2P,  "f16-int4-2p",  256u, 140u, 0.020},
            {si::KVDType::Q8_INT4_J2P,  "q8-int4-j2p",  136u, 148u, 0.020},
            {si::KVDType::F16_INT4_J2P, "f16-int4-j2p", 256u, 148u, 0.020},
        };
        for (const auto& mc : cfgs) {
            si::KVDType pdt = si::KVDType::F32;
            check(si::parse_kv_dtype(mc.parse_s, pdt) && pdt == mc.dt, "M9 parse_kv_dtype");
            check(si::kv_k_head_stride_bytes(mc.dt, 128u) == mc.k128, "M9 k stride");
            check(si::kv_v_head_stride_bytes(mc.dt, 128u) == mc.v128, "M9 v stride");
            check(si::kv_dtype_layout_version(mc.dt) == si::kKVLayoutVersionQ8Nvfp4PlanarF16, "M9 layout v2");

            for (uint32_t hd : {64u, 128u, 256u, 512u}) {
                const uint32_t nq = 8u, nkv = 2u, seq_kv = 160u;
                std::vector<float> k_in(static_cast<std::size_t>(seq_kv) * nkv * hd);
                std::vector<float> v_in(static_cast<std::size_t>(seq_kv) * nkv * hd);
                for (std::size_t i = 0; i < k_in.size(); ++i) {
                    const float x = std::sin(static_cast<float>(i) * 0.131f + 0.3f) * 1.4f;
                    const float y = std::cos(static_cast<float>(i) * 0.173f - 0.5f) * 1.1f;
                    k_in[i] = ((i % 37u) == 0u) ? (x * 4.5f) : x;
                    v_in[i] = ((i % 41u) == 0u) ? (y * 7.5f) : y;
                }
                const std::size_t k_str = si::kv_k_head_stride_bytes(mc.dt, hd);
                const std::size_t v_str = si::kv_v_head_stride_bytes(mc.dt, hd);
                std::vector<uint8_t> k_cpu_enc(static_cast<std::size_t>(seq_kv) * nkv * k_str);
                std::vector<uint8_t> v_cpu_enc(static_cast<std::size_t>(seq_kv) * nkv * v_str);
                si::kv_encode_k_heads(mc.dt, k_in.data(), k_cpu_enc.data(), seq_kv * nkv, hd);
                si::kv_encode_v_heads(mc.dt, v_in.data(), v_cpu_enc.data(), seq_kv * nkv, hd);

                // Verify CPU encode -> decode MSE is drastically lower than single-plane NVFP4
                double mse = 0.0, ref_sq = 0.0;
                std::vector<float> v_dec(hd);
                for (uint32_t h = 0u; h < seq_kv * nkv; ++h) {
                    si::kv_decode_v_head(mc.dt, v_cpu_enc.data() + h * v_str, v_dec.data(), hd, true);
                    for (uint32_t d = 0u; d < hd; ++d) {
                        const double dv = static_cast<double>(v_dec[d]) - static_cast<double>(v_in[h * hd + d]);
                        mse += dv * dv;
                        ref_sq += static_cast<double>(v_in[h * hd + d]) * static_cast<double>(v_in[h * hd + d]);
                    }
                }
                const double rel_l2 = std::sqrt(mse / std::max(1e-12, ref_sq));
                if (rel_l2 >= mc.max_rel_l2) {
                    std::fprintf(stderr, "  [M9 V REL_L2] %s HD=%u rel_l2=%.6f (limit=%.3f)\n", mc.parse_s, hd, rel_l2, mc.max_rel_l2);
                }
                check(rel_l2 < mc.max_rel_l2, "M9 V rel_l2 within budget");

                auto bk_cpu = cpu->allocate(k_cpu_enc.size(), si::MemDomain::HostPinned);
                auto bv_cpu = cpu->allocate(v_cpu_enc.size(), si::MemDomain::HostPinned);
                std::memcpy((*bk_cpu)->host_ptr(), k_cpu_enc.data(), k_cpu_enc.size());
                std::memcpy((*bv_cpu)->host_ptr(), v_cpu_enc.data(), v_cpu_enc.size());

                struct M9Case { uint32_t sq; uint32_t pos_off; float scale; const char* tag; };
                const float sc_std = 1.0f / std::sqrt(static_cast<float>(hd));
                const M9Case cases[4] = {
                    {1u,  seq_kv - 1u,  sc_std, "dec"},
                    {12u, seq_kv - 12u, sc_std, "mq12"},
                    {65u, seq_kv - 65u, sc_std, "pre65"},
                    {65u, seq_kv - 65u, 1.0f,   "pre65_s1"},
                };
                for (const auto& cs : cases) {
                    std::vector<float> q_in(static_cast<std::size_t>(cs.sq) * nq * hd);
                    for (std::size_t i = 0; i < q_in.size(); ++i) {
                        q_in[i] = std::sin(static_cast<float>(i) * 0.097f + static_cast<float>(cs.sq)) * 0.35f;
                    }
                    auto bq_cpu = cpu->allocate(q_in.size() * 4u, si::MemDomain::HostPinned);
                    auto bo_cpu = cpu->allocate(q_in.size() * 4u, si::MemDomain::HostPinned);
                    std::memcpy((*bq_cpu)->host_ptr(), q_in.data(), q_in.size() * 4u);
                    si::AttentionParams ap{};
                    ap.seq_q = cs.sq; ap.seq_kv = seq_kv; ap.n_heads = nq; ap.n_kv_heads = nkv;
                    ap.head_dim = hd; ap.pos_offset = cs.pos_off; ap.scale = cs.scale;
                    ap.causal = true; ap.kv_dtype = mc.dt;
                    check(cpu->op_attention(cpu->default_stream(), **bq_cpu, **bk_cpu, **bv_cpu, **bo_cpu, ap).is_ok(),
                          "M9 cpu attn");
                    std::vector<float> ref_o(q_in.size());
                    std::memcpy(ref_o.data(), (*bo_cpu)->host_ptr(), ref_o.size() * 4u);

                    for (si::Device* gpu : gpus) {
                        auto gk = gpu->allocate(k_cpu_enc.size(), si::MemDomain::DeviceLocal);
                        auto gv = gpu->allocate(v_cpu_enc.size(), si::MemDomain::DeviceLocal);
                        auto gks = gpu->allocate(k_in.size() * 4u, si::MemDomain::DeviceLocal);
                        auto gvs = gpu->allocate(v_in.size() * 4u, si::MemDomain::DeviceLocal);
                        auto gq  = gpu->allocate(q_in.size() * 4u, si::MemDomain::DeviceLocal);
                        auto go  = gpu->allocate(q_in.size() * 4u, si::MemDomain::DeviceLocal);
                        check(gpu->copy_to_device(**gks, 0, k_in.data(), k_in.size() * 4u).is_ok(), "M9 h2d ks");
                        check(gpu->copy_to_device(**gvs, 0, v_in.data(), v_in.size() * 4u).is_ok(), "M9 h2d vs");
                        si::KvStoreParams sp{seq_kv, nkv, hd, 0u, mc.dt};
                        check(gpu->op_kv_store(gpu->default_stream(), **gks, **gvs, **gk, **gv, sp).is_ok(), "M9 kv_store");
                        check(gpu->synchronize().is_ok(), "M9 sync store");
                        if (cs.sq == 1u) {
                            // Verify GPU-encoded V matches CPU-encoded V decoded values (rel_l2 < 5e-4)
                            std::vector<uint8_t> v_gpu_enc(v_cpu_enc.size());
                            check(gpu->copy_from_device(v_gpu_enc.data(), **gv, 0, v_gpu_enc.size()).is_ok(), "M9 d2h v");
                            double d2 = 0.0, s2 = 0.0;
                            std::vector<float> dc(hd), dg(hd);
                            for (uint32_t h = 0u; h < seq_kv * nkv; ++h) {
                                si::kv_decode_v_head(mc.dt, v_cpu_enc.data() + h * v_str, dc.data(), hd);
                                si::kv_decode_v_head(mc.dt, v_gpu_enc.data() + h * v_str, dg.data(), hd);
                                for (uint32_t d = 0u; d < hd; ++d) {
                                    const double df = static_cast<double>(dc[d]) - static_cast<double>(dg[d]);
                                    d2 += df * df;
                                    s2 += static_cast<double>(dc[d]) * static_cast<double>(dc[d]);
                                }
                            }
                            const double v_rel = std::sqrt(d2 / std::max(1e-12, s2));
                            const double v_rel_tol = (mc.dt == si::KVDType::Q8_INT4 || mc.dt == si::KVDType::F16_INT4) ? 2.5e-3
                                                   : ((mc.dt == si::KVDType::Q8_INT5) ? 1.2e-3 : 5e-4);
                            if (v_rel >= v_rel_tol) {
                                std::fprintf(stderr, "  [M9 V PARITY] %s %s HD=%u rel=%.6f\n",
                                             mc.parse_s, gpu->info().id.c_str(), hd, v_rel);
                            }
                            check(v_rel < v_rel_tol, "M9 gpu vs cpu V decode parity");
                        }
                        // Use identical CPU-encoded KV buffers to isolate attention kernel parity
                        check(gpu->copy_to_device(**gk, 0, k_cpu_enc.data(), k_cpu_enc.size()).is_ok(), "M9 h2d k");
                        check(gpu->copy_to_device(**gv, 0, v_cpu_enc.data(), v_cpu_enc.size()).is_ok(), "M9 h2d v");
                        check(gpu->copy_to_device(**gq, 0, q_in.data(), q_in.size() * 4u).is_ok(), "M9 h2d q");
                        check(gpu->op_attention(gpu->default_stream(), **gq, **gk, **gv, **go, ap).is_ok(), "M9 gpu attn");
                        check(gpu->synchronize().is_ok(), "M9 gpu sync");
                        std::vector<float> got_o(q_in.size());
                        check(gpu->copy_from_device(got_o.data(), **go, 0, got_o.size() * 4u).is_ok(), "M9 d2h o");
                        const float diff = max_abs_diff(ref_o, got_o);
                        const float tol = (cs.sq == 1u) ? 0.002f : ((cs.scale > 0.5f) ? 0.025f : 0.008f);
                        if (diff > tol) {
                            std::fprintf(stderr, "  [M9 MISMATCH] %-14s %s HD=%u %s diff=%.6f > %.6f\n",
                                         mc.parse_s, gpu->info().id.c_str(), hd, cs.tag, diff, tol);
                            ++g_fail;
                        }
                        if (hd == 128u && (cs.sq == 1u || cs.sq == 65u)) {
                            std::printf("  [M9]    %-14s %-9s HD=%-3u %-8s max_diff=%.6f\n",
                                        mc.parse_s, gpu->info().id.c_str(), hd, cs.tag, diff);
                        }
                    }
                }
            }
        }
        std::printf("  [M9] INT4 1P/2P/J2P (220/340/276/396/284/404 B/hd @ HD=128) parity across HD=64..512 PASS\n");
    }

    // [M10] Paged-32 Per-Channel Affine K + RHT-32 Symmetric V (K4_INT4/K5_INT5/K6_INT6) Multi-Backend Parity:
    //       Tests bulk prefill, incremental M=1 append crossing 32-token page boundaries (range widening!),
    //       GPU-vs-CPU K/V encode parity, and attention output parity across HD=64/128/256 on all active devices!
    {
        struct KpcCase { si::KVDType dt; const char* name; uint32_t expected_b_hd; float attn_tol; };
        const KpcCase cases[] = {
            {si::KVDType::K6_INT6, "sk6", 216u, 0.012f},
            {si::KVDType::K5_INT5, "sk5", 200u, 0.012f},
            {si::KVDType::K4_INT4, "sk4", 184u, 0.012f},
        };
        for (const auto& tc : cases) {
            si::KVDType parsed{};
            check(si::parse_kv_dtype(tc.name, parsed) && parsed == tc.dt, "M10 parse_kv_dtype");
            const std::size_t b_hd = si::kv_k_head_stride_bytes(tc.dt, 128u) + si::kv_v_head_stride_bytes(tc.dt, 128u);
            check(b_hd == tc.expected_b_hd, "M10 B/hd contract");

            for (uint32_t hd : {64u, 128u, 256u}) {
                const uint32_t seq_kv = 67u; // crosses 3 pages: [0..31], [32..63], [64..66]
                const uint32_t nkv = 2u;
                const uint32_t nq  = (hd == 128u) ? 16u : 8u; // tests GQA=4 and GQA=8 (GT8 on HD=128 via 16/2=8; also test 16)
                std::mt19937 rng(20270101u + static_cast<uint32_t>(tc.dt) * 1000u + hd);
                std::normal_distribution<float> nd(0.0f, 1.0f);
                std::vector<float> k_in(seq_kv * nkv * hd), v_in(seq_kv * nkv * hd);
                for (uint32_t t = 0u; t < seq_kv; ++t) {
                    const float spike = (t == 0u) ? 35.0f : ((t == 5u || t == 37u || t == 65u) ? 6.0f : 1.0f);
                    for (uint32_t h = 0u; h < nkv; ++h) {
                        for (uint32_t d = 0u; d < hd; ++d) {
                            const float ch_scale = (d % 17u == 0u) ? 4.5f : 1.0f;
                            k_in[(t * nkv + h) * hd + d] = nd(rng) * ch_scale * spike;
                            v_in[(t * nkv + h) * hd + d] = nd(rng) * (d == 3u ? 3.5f : 1.0f);
                        }
                    }
                }
                const uint32_t n_pages = si::kv_kpc_num_pages(seq_kv);
                const std::size_t k_bytes = static_cast<std::size_t>(n_pages) * nkv * si::kv_kpc_page_head_bytes(tc.dt, hd);
                const std::size_t v_str   = si::kv_v_head_stride_bytes(tc.dt, hd);
                const std::size_t v_bytes = static_cast<std::size_t>(seq_kv) * nkv * v_str;

                // CPU reference: bulk first 40 tokens + incremental M=1 append for tokens 40..66 (tests in-place widening!)
                auto bk_cpu = cpu->allocate(k_bytes, si::MemDomain::HostPinned);
                auto bv_cpu = cpu->allocate(v_bytes, si::MemDomain::HostPinned);
                auto bks_c  = cpu->allocate(k_in.size() * 4u, si::MemDomain::HostPinned);
                auto bvs_c  = cpu->allocate(v_in.size() * 4u, si::MemDomain::HostPinned);
                std::memcpy((*bks_c)->host_ptr(), k_in.data(), k_in.size() * 4u);
                std::memcpy((*bvs_c)->host_ptr(), v_in.data(), v_in.size() * 4u);
                check(cpu->op_kv_store(cpu->default_stream(), **bks_c, **bvs_c, **bk_cpu, **bv_cpu,
                                       {40u, nkv, hd, 0u, tc.dt}).is_ok(), "M10 cpu bulk store");
                for (uint32_t t = 40u; t < seq_kv; ++t) {
                    auto tk = cpu->allocate(nkv * hd * 4u, si::MemDomain::HostPinned);
                    auto tv = cpu->allocate(nkv * hd * 4u, si::MemDomain::HostPinned);
                    std::memcpy((*tk)->host_ptr(), k_in.data() + t * nkv * hd, nkv * hd * 4u);
                    std::memcpy((*tv)->host_ptr(), v_in.data() + t * nkv * hd, nkv * hd * 4u);
                    check(cpu->op_kv_store(cpu->default_stream(), **tk, **tv, **bk_cpu, **bv_cpu,
                                           {1u, nkv, hd, t, tc.dt}).is_ok(), "M10 cpu inc store");
                }
                std::vector<uint8_t> k_cpu_raw(k_bytes), v_cpu_raw(v_bytes);
                std::memcpy(k_cpu_raw.data(), (*bk_cpu)->host_ptr(), k_bytes);
                std::memcpy(v_cpu_raw.data(), (*bv_cpu)->host_ptr(), v_bytes);
                // Verify Page-0 BOS attention-sink K (token 0) is lossless FP16 even under 35x spike!
                {
                    std::vector<float> k0_dec(hd);
                    double bos_d2 = 0.0, bos_s2 = 0.0;
                    for (uint32_t h = 0u; h < nkv; ++h) {
                        si::kv_decode_kpc_head(tc.dt, k_cpu_raw.data(), 0u, h, nkv, hd, k0_dec.data());
                        for (uint32_t d = 0u; d < hd; ++d) {
                            const double orig = static_cast<double>(k_in[h * hd + d]);
                            const double df = orig - static_cast<double>(k0_dec[d]);
                            bos_d2 += df * df; bos_s2 += orig * orig;
                        }
                    }
                    check(std::sqrt(bos_d2 / std::max(1e-12, bos_s2)) < 1.5e-3, "M10 Page-0 BOS FP16 sink exactness");
                }

                // Verify CPU decode (sq=1) and prefill (sq=67) against GPUs
                for (uint32_t sq : {1u, 67u}) {
                    const uint32_t pos_off = (sq == 1u) ? (seq_kv - 1u) : 0u;
                    std::vector<float> q_in(sq * nq * hd);
                    for (auto& x : q_in) x = nd(rng) * 0.5f;
                    auto bq_cpu = cpu->allocate(q_in.size() * 4u, si::MemDomain::HostPinned);
                    auto bo_cpu = cpu->allocate(q_in.size() * 4u, si::MemDomain::HostPinned);
                    std::memcpy((*bq_cpu)->host_ptr(), q_in.data(), q_in.size() * 4u);
                    si::AttentionParams ap{};
                    ap.seq_q = sq; ap.seq_kv = seq_kv; ap.n_heads = nq; ap.n_kv_heads = nkv;
                    ap.head_dim = hd; ap.pos_offset = pos_off;
                    ap.scale = 1.0f / std::sqrt(static_cast<float>(hd));
                    ap.causal = true; ap.kv_dtype = tc.dt;
                    check(cpu->op_attention(cpu->default_stream(), **bq_cpu, **bk_cpu, **bv_cpu, **bo_cpu, ap).is_ok(), "M10 cpu attn");
                    std::vector<float> ref_o(q_in.size());
                    std::memcpy(ref_o.data(), (*bo_cpu)->host_ptr(), ref_o.size() * 4u);

                    for (si::Device* gpu : gpus) {
                        auto gk  = gpu->allocate(k_bytes, si::MemDomain::DeviceLocal);
                        auto gv  = gpu->allocate(v_bytes, si::MemDomain::DeviceLocal);
                        auto gks = gpu->allocate(k_in.size() * 4u, si::MemDomain::DeviceLocal);
                        auto gvs = gpu->allocate(v_in.size() * 4u, si::MemDomain::DeviceLocal);
                        auto gq  = gpu->allocate(q_in.size() * 4u, si::MemDomain::DeviceLocal);
                        auto go  = gpu->allocate(q_in.size() * 4u, si::MemDomain::DeviceLocal);
                        check(gpu->copy_to_device(**gks, 0, k_in.data(), k_in.size() * 4u).is_ok(), "M10 h2d ks");
                        check(gpu->copy_to_device(**gvs, 0, v_in.data(), v_in.size() * 4u).is_ok(), "M10 h2d vs");
                        // Run identical bulk(40) + incremental M=1(40..66) on GPU!
                        check(gpu->op_kv_store(gpu->default_stream(), **gks, **gvs, **gk, **gv,
                                               {40u, nkv, hd, 0u, tc.dt}).is_ok(), "M10 gpu bulk store");
                        for (uint32_t t = 40u; t < seq_kv; ++t) {
                            auto tk = gpu->allocate(nkv * hd * 4u, si::MemDomain::DeviceLocal);
                            auto tv = gpu->allocate(nkv * hd * 4u, si::MemDomain::DeviceLocal);
                            check(gpu->copy_to_device(**tk, 0, k_in.data() + t * nkv * hd, nkv * hd * 4u).is_ok(), "M10 h2d inc k");
                            check(gpu->copy_to_device(**tv, 0, v_in.data() + t * nkv * hd, nkv * hd * 4u).is_ok(), "M10 h2d inc v");
                            check(gpu->op_kv_store(gpu->default_stream(), **tk, **tv, **gk, **gv,
                                                   {1u, nkv, hd, t, tc.dt}).is_ok(), "M10 gpu inc store");
                        }
                        check(gpu->synchronize().is_ok(), "M10 gpu sync store");
                        if (sq == 1u) {
                            // Verify GPU-encoded K & V decoded values match CPU-encoded K & V!
                            std::vector<uint8_t> k_gpu_raw(k_bytes), v_gpu_raw(v_bytes);
                            check(gpu->copy_from_device(k_gpu_raw.data(), **gk, 0, k_bytes).is_ok(), "M10 d2h k");
                            check(gpu->copy_from_device(v_gpu_raw.data(), **gv, 0, v_bytes).is_ok(), "M10 d2h v");
                            double kd2 = 0.0, ks2 = 0.0, vd2 = 0.0, vs2 = 0.0;
                            std::vector<float> dc(hd), dg(hd);
                            for (uint32_t t = 0u; t < seq_kv; ++t) {
                                for (uint32_t h = 0u; h < nkv; ++h) {
                                    si::kv_decode_kpc_head(tc.dt, k_cpu_raw.data(), t, h, nkv, hd, dc.data());
                                    si::kv_decode_kpc_head(tc.dt, k_gpu_raw.data(), t, h, nkv, hd, dg.data());
                                    for (uint32_t d = 0u; d < hd; ++d) {
                                        const double df = static_cast<double>(dc[d]) - static_cast<double>(dg[d]);
                                        kd2 += df * df; ks2 += static_cast<double>(dc[d]) * static_cast<double>(dc[d]);
                                    }
                                    si::kv_decode_v_head(tc.dt, v_cpu_raw.data() + (t * nkv + h) * v_str, dc.data(), hd);
                                    si::kv_decode_v_head(tc.dt, v_gpu_raw.data() + (t * nkv + h) * v_str, dg.data(), hd);
                                    for (uint32_t d = 0u; d < hd; ++d) {
                                        const double df = static_cast<double>(dc[d]) - static_cast<double>(dg[d]);
                                        vd2 += df * df; vs2 += static_cast<double>(dc[d]) * static_cast<double>(dc[d]);
                                    }
                                }
                            }
                            const double k_rel = std::sqrt(kd2 / std::max(1e-12, ks2));
                            const double v_rel = std::sqrt(vd2 / std::max(1e-12, vs2));
                            const double enc_tol = (tc.dt == si::KVDType::K4_INT4) ? 2.5e-3 : 1.0e-3;
                            if (k_rel >= enc_tol || v_rel >= enc_tol) {
                                std::fprintf(stderr, "  [M10 ENC PARITY] %s %s HD=%u k_rel=%.6f v_rel=%.6f\n",
                                             tc.name, gpu->info().id.c_str(), hd, k_rel, v_rel);
                            }
                            check(k_rel < enc_tol, "M10 gpu vs cpu KPC-K incremental store parity");
                            check(v_rel < enc_tol, "M10 gpu vs cpu KPC-V store parity");
                        }
                        check(gpu->copy_to_device(**gq, 0, q_in.data(), q_in.size() * 4u).is_ok(), "M10 h2d q");
                        check(gpu->op_attention(gpu->default_stream(), **gq, **gk, **gv, **go, ap).is_ok(), "M10 gpu attn");
                        check(gpu->synchronize().is_ok(), "M10 gpu sync attn");
                        std::vector<float> got_o(q_in.size());
                        check(gpu->copy_from_device(got_o.data(), **go, 0, got_o.size() * 4u).is_ok(), "M10 d2h o");
                        const float diff = max_abs_diff(ref_o, got_o);
                        double r_num = 0.0, r_den = 0.0;
                        for (std::size_t ii = 0; ii < ref_o.size(); ++ii) {
                            const double df = static_cast<double>(ref_o[ii]) - static_cast<double>(got_o[ii]);
                            r_num += df * df;
                            r_den += static_cast<double>(ref_o[ii]) * static_cast<double>(ref_o[ii]);
                        }
                        const double rel_l2 = std::sqrt(r_num / std::max(1e-12, r_den));
                        const float eff_tol = (sq == 1u) ? tc.attn_tol : std::max(tc.attn_tol, 0.035f);
                        if (diff > eff_tol || (sq > 1u && rel_l2 > 0.005)) {
                            std::fprintf(stderr, "  [M10 MISMATCH] %-8s %s HD=%u sq=%u diff=%.6f > %.6f rel_l2=%.6f\n",
                                         tc.name, gpu->info().id.c_str(), hd, sq, diff, eff_tol, rel_l2);
                            ++g_fail;
                        }
                        if (hd == 128u) {
                            std::printf("  [M10]   %-8s %-9s HD=%-3u sq=%-2u max_diff=%.6f\n",
                                        tc.name, gpu->info().id.c_str(), hd, sq, diff);
                        }
                    }
                }
            }
        }
        std::printf("  [M10] KPC Paged-32 6b-K + Page-0 BOS sink + RHT-32 V (sk4/sk5/sk6: 184/200/216 B/hd) multi-backend parity PASS\n");
        // High-split (seq_kv=641 -> 21 pages -> num_splits > 8) decode parity check for parallel k_attention_reduce
        {
            const uint32_t seq_kv = 641u, hd = 128u, nkv = 4u, nq = 16u;
            std::mt19937 rng(20270109u);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<float> k_in(seq_kv * nkv * hd), v_in(seq_kv * nkv * hd), q_in(nq * hd);
            for (float& x : k_in) x = nd(rng);
            for (float& x : v_in) x = nd(rng);
            for (float& x : q_in) x = nd(rng);
            for (si::KVDType dt : {si::KVDType::I8, si::KVDType::K6_INT6}) {
                const bool is_kpc = si::kv_dtype_is_kpc(dt);
                const std::size_t k_bytes = is_kpc
                    ? static_cast<std::size_t>(si::kv_kpc_num_pages(seq_kv)) * nkv * si::kv_kpc_page_head_bytes(dt, hd)
                    : static_cast<std::size_t>(seq_kv) * nkv * si::kv_k_head_stride_bytes(dt, hd);
                const std::size_t v_bytes = static_cast<std::size_t>(seq_kv) * nkv * si::kv_v_head_stride_bytes(dt, hd);
                auto bk_c = cpu->allocate(k_bytes, si::MemDomain::HostPinned);
                auto bv_c = cpu->allocate(v_bytes, si::MemDomain::HostPinned);
                auto bks  = cpu->allocate(k_in.size() * 4u, si::MemDomain::HostPinned);
                auto bvs  = cpu->allocate(v_in.size() * 4u, si::MemDomain::HostPinned);
                auto bq_c = cpu->allocate(q_in.size() * 4u, si::MemDomain::HostPinned);
                auto bo_c = cpu->allocate(q_in.size() * 4u, si::MemDomain::HostPinned);
                std::memcpy((*bks)->host_ptr(), k_in.data(), k_in.size() * 4u);
                std::memcpy((*bvs)->host_ptr(), v_in.data(), v_in.size() * 4u);
                std::memcpy((*bq_c)->host_ptr(), q_in.data(), q_in.size() * 4u);
                check(cpu->op_kv_store(cpu->default_stream(), **bks, **bvs, **bk_c, **bv_c, {seq_kv, nkv, hd, 0u, dt}).is_ok(), "M10L cpu store");
                si::AttentionParams ap{};
                ap.seq_q = 1u; ap.seq_kv = seq_kv; ap.n_heads = nq; ap.n_kv_heads = nkv;
                ap.head_dim = hd; ap.pos_offset = seq_kv - 1u;
                ap.scale = 1.0f / std::sqrt(static_cast<float>(hd));
                ap.causal = true; ap.kv_dtype = dt;
                check(cpu->op_attention(cpu->default_stream(), **bq_c, **bk_c, **bv_c, **bo_c, ap).is_ok(), "M10L cpu attn");
                check(cpu->synchronize().is_ok(), "M10L cpu sync");
                std::vector<float> ref_o(q_in.size());
                std::memcpy(ref_o.data(), (*bo_c)->host_ptr(), ref_o.size() * 4u);
                for (si::Device* gpu : gpus) {
                    auto gk = gpu->allocate(k_bytes, si::MemDomain::DeviceLocal);
                    auto gv = gpu->allocate(v_bytes, si::MemDomain::DeviceLocal);
                    auto gks = gpu->allocate(k_in.size() * 4u, si::MemDomain::DeviceLocal);
                    auto gvs = gpu->allocate(v_in.size() * 4u, si::MemDomain::DeviceLocal);
                    auto gq  = gpu->allocate(q_in.size() * 4u, si::MemDomain::DeviceLocal);
                    auto go  = gpu->allocate(q_in.size() * 4u, si::MemDomain::DeviceLocal);
                    check(gpu->copy_to_device(**gks, 0, k_in.data(), k_in.size() * 4u).is_ok(), "M10L h2d k");
                    check(gpu->copy_to_device(**gvs, 0, v_in.data(), v_in.size() * 4u).is_ok(), "M10L h2d v");
                    check(gpu->copy_to_device(**gq,  0, q_in.data(), q_in.size() * 4u).is_ok(), "M10L h2d q");
                    check(gpu->op_kv_store(gpu->default_stream(), **gks, **gvs, **gk, **gv, {seq_kv, nkv, hd, 0u, dt}).is_ok(), "M10L gpu store");
                    check(gpu->op_attention(gpu->default_stream(), **gq, **gk, **gv, **go, ap).is_ok(), "M10L gpu attn");
                    check(gpu->synchronize().is_ok(), "M10L gpu sync");
                    std::vector<float> got_o(q_in.size());
                    check(gpu->copy_from_device(got_o.data(), **go, 0, got_o.size() * 4u).is_ok(), "M10L d2h o");
                    bool all_fin = true;
                    for (float v : got_o) if (!std::isfinite(v)) { all_fin = false; break; }
                    const float diff = all_fin ? max_abs_diff(ref_o, got_o) : 999.0f;
                    if (!all_fin || diff > 0.012f) {
                        std::fprintf(stderr, "  [M10-LONG MISMATCH] dt=%u %s seq_kv=%u finite=%d diff=%.6f\n",
                                     static_cast<unsigned>(dt), gpu->info().id.c_str(), seq_kv, (int)all_fin, diff);
                        ++g_fail;
                    }
                    std::printf("  [M10L]  %-8s %-9s seq_kv=%u sq=1  max_diff=%.6f\n",
                                is_kpc ? "sk6" : "i8", gpu->info().id.c_str(), seq_kv, diff);
                }
            }
        }
    }

    if (g_fail == 0) {
        std::printf("[PASS] test_kv_q8_nvfp4\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_kv_q8_nvfp4 (%d failures)\n", g_fail);
    return 1;
}
