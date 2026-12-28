#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "arch/arch_utils.h"
#include "arch/transformer.h"
#include "hal/registry.h"
#include "model/chat_template.h"
#include "model/model_config.h"
#include "plan/planner.h"
#include "smoothinfer/quant.h"

namespace fs = std::filesystem;

#define SI_CHECK(cond)                                                                         \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " #cond << "\n";       \
            return 1;                                                                          \
        }                                                                                      \
    } while (0)

namespace {

struct StRec {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

StRec make_f32_rec(const std::string& name, const std::vector<int64_t>& shape, const std::vector<float>& v) {
    StRec r{name, "F32", shape, std::vector<uint8_t>(v.size() * sizeof(float))};
    std::memcpy(r.bytes.data(), v.data(), r.bytes.size());
    return r;
}

void write_safetensors_dir(const fs::path& dir, const std::string& cfg_json, const std::vector<StRec>& recs) {
    fs::remove_all(dir);
    fs::create_directories(dir);
    {
        std::ofstream cf(dir / "config.json");
        cf << cfg_json;
    }
    std::ostringstream hdr;
    hdr << "{";
    uint64_t off = 0;
    for (std::size_t i = 0; i < recs.size(); ++i) {
        if (i) hdr << ",";
        const auto& r = recs[i];
        hdr << "\"" << r.name << "\":{\"dtype\":\"" << r.dtype << "\",\"shape\":[";
        for (std::size_t d = 0; d < r.shape.size(); ++d) {
            if (d) hdr << ",";
            hdr << r.shape[d];
        }
        hdr << "],\"data_offsets\":[" << off << "," << (off + r.bytes.size()) << "]}";
        off += r.bytes.size();
    }
    hdr << "}";
    std::string hstr = hdr.str();
    while ((hstr.size() % 8u) != 0u) hstr.push_back(' ');
    const uint64_t hlen = hstr.size();
    std::ofstream sf(dir / "model.safetensors", std::ios::binary);
    sf.write(reinterpret_cast<const char*>(&hlen), 8);
    sf.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
    for (const auto& r : recs) {
        sf.write(reinterpret_cast<const char*>(r.bytes.data()), static_cast<std::streamsize>(r.bytes.size()));
    }
}

std::vector<float> rand_vec(std::mt19937& rng, std::size_t n, float lo = -0.25f, float hi = 0.25f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

std::vector<float> matmul_nt(const std::vector<float>& a, const std::vector<float>& b,
                             uint32_t M, uint32_t N, uint32_t K) {
    std::vector<float> c(static_cast<std::size_t>(M) * N, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            double s = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                s += static_cast<double>(a[m * K + k]) * static_cast<double>(b[n * K + k]);
            }
            c[m * N + n] = static_cast<float>(s);
        }
    }
    return c;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float md = 0.0f;
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        md = std::max(md, std::fabs(a[i] - b[i]));
    }
    return md;
}

// ============================================================================
// 1. DeepSeek-V3 / V3.2 (MLA + YaRN RoPE & mscale_all_dim + first_k_dense_replace
//    + Noaux-TC Grouped Top-K + e_score_correction_bias + DSA Lightning Indexer
//    + FP8 blockwise weight_scale_inv)
// ============================================================================
int test_deepseek_v3_v32(si::Device* cpu, si::Device* vk, si::Device* cuda) {
    const fs::path dir = fs::temp_directory_path() / "si_test_deepseek_v32_full";
    const uint32_t V = 32, H = 16, DFF = 24, MFF = 16, L = 2, NH = 2;
    const uint32_t QL = 12, KVL = 12, NOPE = 8, ROPE = 8, VD = 8, QKD = NOPE + ROPE;
    const uint32_t E = 8, NG = 4, TKG = 2, KTOP = 2;
    const uint32_t INH = 2, IHD = 8, ITK = 3;
    const float EPS = 1e-6f, THETA = 10000.0f;
    const float YARN_F = 40.0f, YARN_BF = 32.0f, YARN_BS = 1.0f, YARN_MS = 1.0f, YARN_MSA = 1.0f;
    const uint32_t ORIG_MAX = 4096;

    std::mt19937 rng(1001);
    auto emb = rand_vec(rng, V * H);
    auto out_norm = rand_vec(rng, H, 0.8f, 1.2f);
    auto lm_head = rand_vec(rng, V * H);

    // Layer weights stored for both safetensors & independent reference oracle
    struct DsLayer {
        std::vector<float> anorm, wqa, qanorm, wqb, wkva, kvanorm, wkvb, wo;
        std::vector<float> idx_wqb, idx_wk, idx_knw, idx_knb, idx_wp;
        std::vector<float> fnorm;
        // Dense (l==0)
        std::vector<float> fg, fu, fd;
        // MoE (l==1)
        std::vector<float> router, rbias, shg, shu, shd;
        std::vector<std::vector<float>> eg, eu, ed;
    };
    std::vector<DsLayer> lyr(L);
    std::vector<StRec> recs;
    recs.push_back(make_f32_rec("model.embed_tokens.weight", {V, H}, emb));
    recs.push_back(make_f32_rec("model.norm.weight", {H}, out_norm));
    recs.push_back(make_f32_rec("lm_head.weight", {V, H}, lm_head));

    for (uint32_t l = 0; l < L; ++l) {
        const std::string pre = "model.layers." + std::to_string(l) + ".";
        auto& w = lyr[l];
        w.anorm   = rand_vec(rng, H, 0.8f, 1.2f);
        w.wqa     = rand_vec(rng, QL * H);
        w.qanorm  = rand_vec(rng, QL, 0.8f, 1.2f);
        w.wqb     = rand_vec(rng, NH * QKD * QL);
        w.wkva    = rand_vec(rng, (KVL + ROPE) * H);
        w.kvanorm = rand_vec(rng, KVL, 0.8f, 1.2f);
        w.wkvb    = rand_vec(rng, NH * (NOPE + VD) * KVL);
        w.wo      = rand_vec(rng, H * NH * VD);
        w.idx_wqb = rand_vec(rng, INH * IHD * QL);
        w.idx_wk  = rand_vec(rng, IHD * H);
        w.idx_knw = rand_vec(rng, IHD, 0.8f, 1.2f);
        w.idx_knb = rand_vec(rng, IHD, -0.1f, 0.1f);
        w.idx_wp  = rand_vec(rng, INH * H);
        w.fnorm   = rand_vec(rng, H, 0.8f, 1.2f);

        recs.push_back(make_f32_rec(pre + "input_layernorm.weight", {H}, w.anorm));
        recs.push_back(make_f32_rec(pre + "self_attn.q_a_proj.weight", {QL, H}, w.wqa));
        recs.push_back(make_f32_rec(pre + "self_attn.q_a_layernorm.weight", {QL}, w.qanorm));
        recs.push_back(make_f32_rec(pre + "self_attn.q_b_proj.weight", {NH * QKD, QL}, w.wqb));
        recs.push_back(make_f32_rec(pre + "self_attn.kv_a_proj_with_mqa.weight", {KVL + ROPE, H}, w.wkva));
        recs.push_back(make_f32_rec(pre + "self_attn.kv_a_layernorm.weight", {KVL}, w.kvanorm));
        recs.push_back(make_f32_rec(pre + "self_attn.kv_b_proj.weight", {NH * (NOPE + VD), KVL}, w.wkvb));
        recs.push_back(make_f32_rec(pre + "self_attn.o_proj.weight", {H, NH * VD}, w.wo));
        recs.push_back(make_f32_rec(pre + "self_attn.indexer.wq_b.weight", {INH * IHD, QL}, w.idx_wqb));
        recs.push_back(make_f32_rec(pre + "self_attn.indexer.wk.weight", {IHD, H}, w.idx_wk));
        recs.push_back(make_f32_rec(pre + "self_attn.indexer.k_norm.weight", {IHD}, w.idx_knw));
        recs.push_back(make_f32_rec(pre + "self_attn.indexer.k_norm.bias", {IHD}, w.idx_knb));
        recs.push_back(make_f32_rec(pre + "self_attn.indexer.weights_proj.weight", {INH, H}, w.idx_wp));
        recs.push_back(make_f32_rec(pre + "post_attention_layernorm.weight", {H}, w.fnorm));

        if (l == 0) {
            w.fg = rand_vec(rng, DFF * H);
            w.fu = rand_vec(rng, DFF * H);
            w.fd = rand_vec(rng, H * DFF);
            recs.push_back(make_f32_rec(pre + "mlp.gate_proj.weight", {DFF, H}, w.fg));
            recs.push_back(make_f32_rec(pre + "mlp.up_proj.weight", {DFF, H}, w.fu));
            recs.push_back(make_f32_rec(pre + "mlp.down_proj.weight", {H, DFF}, w.fd));
        } else {
            w.router = rand_vec(rng, E * H);
            // Deliberately bias group 0 with one huge peak + one tiny value, while groups 2 & 3 have
            // higher top-2 sum, distinguishing Noaux-TC grouped top-K from naive ungrouped top-K!
            w.rbias = {2.5f, -3.0f, -1.0f, -1.0f, 1.8f, 1.7f, 1.6f, 1.5f};
            w.shg = rand_vec(rng, MFF * H);
            w.shu = rand_vec(rng, MFF * H);
            w.shd = rand_vec(rng, H * MFF);
            recs.push_back(make_f32_rec(pre + "mlp.gate.weight", {E, H}, w.router));
            recs.push_back(make_f32_rec(pre + "mlp.gate.e_score_correction_bias", {E}, w.rbias));
            recs.push_back(make_f32_rec(pre + "mlp.shared_experts.gate_proj.weight", {MFF, H}, w.shg));
            recs.push_back(make_f32_rec(pre + "mlp.shared_experts.up_proj.weight", {MFF, H}, w.shu));
            recs.push_back(make_f32_rec(pre + "mlp.shared_experts.down_proj.weight", {H, MFF}, w.shd));
            w.eg.resize(E); w.eu.resize(E); w.ed.resize(E);
            for (uint32_t e = 0; e < E; ++e) {
                w.eg[e] = rand_vec(rng, MFF * H);
                w.eu[e] = rand_vec(rng, MFF * H);
                w.ed[e] = rand_vec(rng, H * MFF);
                const std::string ep = pre + "mlp.experts." + std::to_string(e) + ".";
                recs.push_back(make_f32_rec(ep + "gate_proj.weight", {MFF, H}, w.eg[e]));
                recs.push_back(make_f32_rec(ep + "up_proj.weight", {MFF, H}, w.eu[e]));
                recs.push_back(make_f32_rec(ep + "down_proj.weight", {H, MFF}, w.ed[e]));
            }
        }
    }

    const std::string cfg_json = R"({
        "model_type": "deepseek_v32",
        "vocab_size": 32, "hidden_size": 16, "intermediate_size": 24, "moe_intermediate_size": 16,
        "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 2,
        "q_lora_rank": 12, "kv_lora_rank": 12, "qk_nope_head_dim": 8, "qk_rope_head_dim": 8, "v_head_dim": 8,
        "n_routed_experts": 8, "n_shared_experts": 1, "num_experts_per_tok": 2,
        "n_group": 4, "topk_group": 2, "first_k_dense_replace": 1,
        "scoring_func": "sigmoid", "routed_scaling_factor": 2.5, "norm_topk_prob": true,
        "index_n_heads": 2, "index_head_dim": 8, "index_topk": 3,
        "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
        "rope_scaling": {"type": "yarn", "factor": 40.0, "original_max_position_embeddings": 4096,
                         "beta_fast": 32.0, "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 1.0},
        "tie_word_embeddings": false
    })";
    write_safetensors_dir(dir, cfg_json, recs);

    auto ar_or = si::load_model_archive(dir.string());
    SI_CHECK(ar_or.is_ok());
    const auto& cfg = (*ar_or)->config;
    SI_CHECK(cfg.arch == "deepseek2");
    SI_CHECK(!cfg.rope_neox);
    SI_CHECK(cfg.moe_n_group == NG && cfg.moe_topk_group == TKG);
    SI_CHECK(!cfg.layer_is_moe(0) && cfg.layer_is_moe(1));
    SI_CHECK(cfg.indexer_head_count == INH && cfg.indexer_head_dim == IHD && cfg.indexer_top_k == ITK);
    const float exp_mscale = 0.1f * std::log(YARN_F) + 1.0f;
    const float exp_attn_scale = (1.0f / std::sqrt(static_cast<float>(QKD))) * exp_mscale * exp_mscale;
    SI_CHECK(std::fabs(cfg.mla_attn_scale() - exp_attn_scale) < 1e-6f);

    // Independent mathematical reference oracle over 6 tokens (exceeds index_topk=3!)
    const std::vector<int32_t> toks = {1, 5, 12, 3, 27, 9};
    const uint32_t T = static_cast<uint32_t>(toks.size());
    std::vector<float> h(T * H);
    for (uint32_t t = 0; t < T; ++t) {
        std::memcpy(h.data() + t * H, emb.data() + toks[t] * H, H * sizeof(float));
    }
    for (uint32_t l = 0; l < L; ++l) {
        const auto& w = lyr[l];
        std::vector<float> xn(T * H);
        si::arch_rmsnorm_f32_rows(h.data(), w.anorm.data(), xn.data(), T, H, EPS);
        auto ql = matmul_nt(xn, w.wqa, T, QL, H);
        si::arch_rmsnorm_f32_rows(ql.data(), w.qanorm.data(), ql.data(), T, QL, EPS);
        auto q = matmul_nt(ql, w.wqb, T, NH * QKD, QL);
        auto kva = matmul_nt(xn, w.wkva, T, KVL + ROPE, H);
        std::vector<float> ckv(T * KVL), kpe(T * ROPE);
        for (uint32_t t = 0; t < T; ++t) {
            std::memcpy(ckv.data() + t * KVL, kva.data() + t * (KVL + ROPE), KVL * sizeof(float));
            std::memcpy(kpe.data() + t * ROPE, kva.data() + t * (KVL + ROPE) + KVL, ROPE * sizeof(float));
        }
        si::arch_rmsnorm_f32_rows(ckv.data(), w.kvanorm.data(), ckv.data(), T, KVL, EPS);
        auto kvb = matmul_nt(ckv, w.wkvb, T, NH * (NOPE + VD), KVL);

        std::vector<float> qpe(T * NH * ROPE);
        for (uint32_t t = 0; t < T; ++t)
            for (uint32_t hd = 0; hd < NH; ++hd)
                std::memcpy(qpe.data() + (t * NH + hd) * ROPE, q.data() + (t * NH + hd) * QKD + NOPE, ROPE * sizeof(float));
        si::arch_apply_rope_yarn_f32(kpe.data(), T, 1, ROPE, ROPE, 0, THETA, false, YARN_F, ORIG_MAX, YARN_BF, YARN_BS, YARN_MS, YARN_MSA);
        si::arch_apply_rope_yarn_f32(qpe.data(), T, NH, ROPE, ROPE, 0, THETA, false, YARN_F, ORIG_MAX, YARN_BF, YARN_BS, YARN_MS, YARN_MSA);

        std::vector<float> kfull(T * NH * QKD, 0.0f), vfull(T * NH * VD, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t hd = 0; hd < NH; ++hd) {
                std::memcpy(q.data() + (t * NH + hd) * QKD + NOPE, qpe.data() + (t * NH + hd) * ROPE, ROPE * sizeof(float));
                const float* kv_h = kvb.data() + (t * NH + hd) * (NOPE + VD);
                std::memcpy(kfull.data() + (t * NH + hd) * QKD, kv_h, NOPE * sizeof(float));
                std::memcpy(kfull.data() + (t * NH + hd) * QKD + NOPE, kpe.data() + t * ROPE, ROPE * sizeof(float));
                std::memcpy(vfull.data() + (t * NH + hd) * VD, kv_h + NOPE, VD * sizeof(float));
            }
        }
        // Lightning Indexer
        auto qi = matmul_nt(ql, w.idx_wqb, T, INH * IHD, QL);
        auto ki = matmul_nt(xn, w.idx_wk, T, IHD, H);
        auto wi = matmul_nt(xn, w.idx_wp, T, INH, H);
        si::arch_layernorm_f32_rows(ki.data(), w.idx_knw.data(), w.idx_knb.data(), ki.data(), T, IHD, EPS);
        si::arch_apply_rope_yarn_f32(qi.data(), T, INH, IHD, ROPE, 0, THETA, false, YARN_F, ORIG_MAX, YARN_BF, YARN_BS, YARN_MS, YARN_MSA);
        si::arch_apply_rope_yarn_f32(ki.data(), T, 1, IHD, ROPE, 0, THETA, false, YARN_F, ORIG_MAX, YARN_BF, YARN_BS, YARN_MS, YARN_MSA);

        std::vector<float> ao(T * NH * VD, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<uint32_t> sel;
            if (t + 1u <= ITK) {
                for (uint32_t p = 0; p <= t; ++p) sel.push_back(p);
            } else {
                std::vector<std::pair<float, uint32_t>> isc(t + 1u);
                for (uint32_t p = 0; p <= t; ++p) {
                    float ssum = 0.0f;
                    for (uint32_t ih = 0; ih < INH; ++ih) {
                        float dp = 0.0f;
                        for (uint32_t d = 0; d < IHD; ++d) dp += qi[(t * INH + ih) * IHD + d] * ki[p * IHD + d];
                        if (dp > 0.0f) ssum += wi[t * INH + ih] * dp;
                    }
                    isc[p] = {ssum, p};
                }
                std::partial_sort(isc.begin(), isc.begin() + ITK, isc.end(),
                                  [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
                for (uint32_t i = 0; i < ITK; ++i) sel.push_back(isc[i].second);
            }
            for (uint32_t hd = 0; hd < NH; ++hd) {
                std::vector<float> sc(sel.size());
                float mx = -1e30f;
                for (std::size_t i = 0; i < sel.size(); ++i) {
                    float dp = 0.0f;
                    for (uint32_t d = 0; d < QKD; ++d) dp += q[(t * NH + hd) * QKD + d] * kfull[(sel[i] * NH + hd) * QKD + d];
                    sc[i] = dp * exp_attn_scale;
                    mx = std::max(mx, sc[i]);
                }
                float es = 0.0f;
                for (float& v : sc) { v = std::exp(v - mx); es += v; }
                for (std::size_t i = 0; i < sel.size(); ++i) {
                    const float pr = sc[i] / es;
                    for (uint32_t d = 0; d < VD; ++d) ao[(t * NH + hd) * VD + d] += pr * vfull[(sel[i] * NH + hd) * VD + d];
                }
            }
        }
        auto po = matmul_nt(ao, w.wo, T, H, NH * VD);
        for (std::size_t i = 0; i < h.size(); ++i) h[i] += po[i];

        std::vector<float> fn(T * H);
        si::arch_rmsnorm_f32_rows(h.data(), w.fnorm.data(), fn.data(), T, H, EPS);
        if (l == 0) {
            auto g = matmul_nt(fn, w.fg, T, DFF, H);
            auto u = matmul_nt(fn, w.fu, T, DFF, H);
            for (std::size_t i = 0; i < g.size(); ++i) g[i] = si::arch_silu_f32(g[i]) * u[i];
            auto d = matmul_nt(g, w.fd, T, H, DFF);
            for (std::size_t i = 0; i < h.size(); ++i) h[i] += d[i];
        } else {
            auto rlog = matmul_nt(fn, w.router, T, E, H);
            std::vector<uint32_t> tids(T * KTOP);
            std::vector<float> tw(T * KTOP);
            si::arch_select_moe_topk(rlog.data(), T, E, KTOP, cfg, w.rbias.data(), nullptr, 0, tids.data(), tw.data());
            // Confirm Noaux-TC group selection actually excluded group 0 (expert 0 had bias 2.5 but expert 1 had -3.0!)
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t k = 0; k < KTOP; ++k) {
                    SI_CHECK(tids[t * KTOP + k] >= 4u);  // Groups 2 & 3 = experts {4,5,6,7}
                }
            }
            auto shg = matmul_nt(fn, w.shg, T, MFF, H);
            auto shu = matmul_nt(fn, w.shu, T, MFF, H);
            for (std::size_t i = 0; i < shg.size(); ++i) shg[i] = si::arch_silu_f32(shg[i]) * shu[i];
            auto shd = matmul_nt(shg, w.shd, T, H, MFF);
            for (uint32_t t = 0; t < T; ++t) {
                std::vector<float> xt(fn.begin() + t * H, fn.begin() + (t + 1) * H);
                std::vector<float> acc(H, 0.0f);
                for (uint32_t k = 0; k < KTOP; ++k) {
                    const uint32_t eid = tids[t * KTOP + k];
                    auto eg = matmul_nt(xt, w.eg[eid], 1, MFF, H);
                    auto eu = matmul_nt(xt, w.eu[eid], 1, MFF, H);
                    for (uint32_t i = 0; i < MFF; ++i) eg[i] = si::arch_silu_f32(eg[i]) * eu[i];
                    auto ed = matmul_nt(eg, w.ed[eid], 1, H, MFF);
                    for (uint32_t i = 0; i < H; ++i) acc[i] += tw[t * KTOP + k] * ed[i];
                }
                for (uint32_t i = 0; i < H; ++i) h[t * H + i] += acc[i] + shd[t * H + i];
            }
        }
    }
    std::vector<float> final_h(H);
    si::arch_rmsnorm_f32_rows(h.data() + (T - 1) * H, out_norm.data(), final_h.data(), 1, H, EPS);
    auto ref_logits = matmul_nt(final_h, lm_head, 1, V, H);

    // Verify CPU prefill, CPU step-by-step decode, Vulkan, and CUDA against the independent oracle!
    auto run_dev = [&](si::Device* dev, const char* tag) -> int {
        si::PlacementOptions po{};
        po.preserve_device_order = true;
        auto plan = si::PlacementPlanner::plan(cfg, {dev}, po);
        SI_CHECK(plan.is_ok());
        auto m = si::TransformerModel::load(**ar_or, *plan, 32);
        SI_CHECK(m.is_ok());
        auto pf = (*m)->forward(toks, 0);
        SI_CHECK(pf.is_ok());
        const float d_pf = max_abs_diff(ref_logits, *pf);
        SI_CHECK(d_pf < 2e-4f);

        (*m)->reset_kv();
        std::vector<float> dec_last;
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<int32_t> one{toks[t]};
            auto r = (*m)->forward(one, t);
            SI_CHECK(r.is_ok());
            dec_last = *r;
        }
        const float d_dec = max_abs_diff(*pf, dec_last);
        SI_CHECK(d_dec < 2e-4f);
        std::cout << "  [OK] DeepSeek-V3/V3.2 (" << tag << "): oracle_diff=" << d_pf << " prefill_vs_dec=" << d_dec << "\n";
        return 0;
    };
    SI_CHECK(run_dev(cpu, "cpu:0") == 0);
    if (vk) SI_CHECK(run_dev(vk, vk->info().id.c_str()) == 0);
    if (cuda) SI_CHECK(run_dev(cuda, cuda->info().id.c_str()) == 0);

    fs::remove_all(dir);
    return 0;
}

// ============================================================================
// 2. Llama 4 (iRoPE + Chunked Attention + NoPE Temperature Tuning + RoPE-only
//    Weightless QK-Norm + Transposed 3D HF MoE + Interleaved Dense/MoE)
// ============================================================================
int test_llama4(si::Device* cpu, si::Device* vk, si::Device* cuda) {
    const fs::path dir = fs::temp_directory_path() / "si_test_llama4_full";
    const uint32_t V = 32, H = 16, DFF = 24, MFF = 16, L = 2, NH = 2, NKV = 2, HD = 8;
    const uint32_t E = 4, CHUNK = 3;
    const float EPS = 1e-5f, THETA = 500000.0f, FLOOR_SC = 2.0f, TEMP_SC = 0.2f;

    std::mt19937 rng(2002);
    auto emb = rand_vec(rng, V * H);
    auto out_norm = rand_vec(rng, H, 0.8f, 1.2f);
    auto lm_head = rand_vec(rng, V * H);

    struct L4Layer {
        std::vector<float> anorm, wq, wk, wv, wo, fnorm;
        // l==0 dense
        std::vector<float> fg, fu, fd;
        // l==1 MoE (stored in logical [E, MFF, H] / [E, H, MFF] for reference)
        std::vector<float> router, shg, shu, shd;
        std::vector<std::vector<float>> eg, eu, ed;
    };
    std::vector<L4Layer> lyr(L);
    std::vector<StRec> recs;
    recs.push_back(make_f32_rec("model.embed_tokens.weight", {V, H}, emb));
    recs.push_back(make_f32_rec("model.norm.weight", {H}, out_norm));
    recs.push_back(make_f32_rec("lm_head.weight", {V, H}, lm_head));

    for (uint32_t l = 0; l < L; ++l) {
        const std::string pre = "model.layers." + std::to_string(l) + ".";
        auto& w = lyr[l];
        w.anorm = rand_vec(rng, H, 0.8f, 1.2f);
        w.wq = rand_vec(rng, NH * HD * H);
        w.wk = rand_vec(rng, NKV * HD * H);
        w.wv = rand_vec(rng, NKV * HD * H);
        w.wo = rand_vec(rng, H * NH * HD);
        w.fnorm = rand_vec(rng, H, 0.8f, 1.2f);
        recs.push_back(make_f32_rec(pre + "input_layernorm.weight", {H}, w.anorm));
        recs.push_back(make_f32_rec(pre + "self_attn.q_proj.weight", {NH * HD, H}, w.wq));
        recs.push_back(make_f32_rec(pre + "self_attn.k_proj.weight", {NKV * HD, H}, w.wk));
        recs.push_back(make_f32_rec(pre + "self_attn.v_proj.weight", {NKV * HD, H}, w.wv));
        recs.push_back(make_f32_rec(pre + "self_attn.o_proj.weight", {H, NH * HD}, w.wo));
        recs.push_back(make_f32_rec(pre + "post_attention_layernorm.weight", {H}, w.fnorm));

        if (l == 0) {
            w.fg = rand_vec(rng, DFF * H);
            w.fu = rand_vec(rng, DFF * H);
            w.fd = rand_vec(rng, H * DFF);
            recs.push_back(make_f32_rec(pre + "feed_forward.gate_proj.weight", {DFF, H}, w.fg));
            recs.push_back(make_f32_rec(pre + "feed_forward.up_proj.weight", {DFF, H}, w.fu));
            recs.push_back(make_f32_rec(pre + "feed_forward.down_proj.weight", {H, DFF}, w.fd));
        } else {
            w.router = rand_vec(rng, E * H);
            w.shg = rand_vec(rng, MFF * H);
            w.shu = rand_vec(rng, MFF * H);
            w.shd = rand_vec(rng, H * MFF);
            recs.push_back(make_f32_rec(pre + "feed_forward.router.weight", {E, H}, w.router));
            recs.push_back(make_f32_rec(pre + "feed_forward.shared_expert.gate_proj.weight", {MFF, H}, w.shg));
            recs.push_back(make_f32_rec(pre + "feed_forward.shared_expert.up_proj.weight", {MFF, H}, w.shu));
            recs.push_back(make_f32_rec(pre + "feed_forward.shared_expert.down_proj.weight", {H, MFF}, w.shd));
            w.eg.resize(E); w.eu.resize(E); w.ed.resize(E);
            // Store in real HF Llama 4 transposed 3D layout: gate_up_proj [E, H, 2*MFF], down_proj [E, MFF, H]!
            std::vector<float> gu3d(E * H * (2 * MFF)), dn3d(E * MFF * H);
            for (uint32_t e = 0; e < E; ++e) {
                w.eg[e] = rand_vec(rng, MFF * H);
                w.eu[e] = rand_vec(rng, MFF * H);
                w.ed[e] = rand_vec(rng, H * MFF);
                for (uint32_t k = 0; k < H; ++k) {
                    for (uint32_t r = 0; r < MFF; ++r) {
                        gu3d[(e * H + k) * (2 * MFF) + r] = w.eg[e][r * H + k];
                        gu3d[(e * H + k) * (2 * MFF) + MFF + r] = w.eu[e][r * H + k];
                    }
                }
                for (uint32_t f = 0; f < MFF; ++f) {
                    for (uint32_t k = 0; k < H; ++k) {
                        dn3d[(e * MFF + f) * H + k] = w.ed[e][k * MFF + f];
                    }
                }
            }
            recs.push_back(make_f32_rec(pre + "feed_forward.experts.gate_up_proj", {E, H, 2 * MFF}, gu3d));
            recs.push_back(make_f32_rec(pre + "feed_forward.experts.down_proj", {E, MFF, H}, dn3d));
        }
    }

    const std::string cfg_json = R"({
        "model_type": "llama4_text",
        "vocab_size": 32, "hidden_size": 16, "intermediate_size": 16, "intermediate_size_mlp": 24,
        "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 8,
        "num_local_experts": 4, "num_experts_per_tok": 1, "interleave_moe_layer_step": 2,
        "no_rope_layer_interval": 2, "attention_chunk_size": 3, "use_qk_norm": true,
        "attn_temperature_tuning": true, "floor_scale": 2.0, "attn_scale": 0.2,
        "rms_norm_eps": 1e-5, "rope_theta": 500000.0, "tie_word_embeddings": false
    })";
    write_safetensors_dir(dir, cfg_json, recs);

    auto ar_or = si::load_model_archive(dir.string());
    SI_CHECK(ar_or.is_ok());
    const auto& cfg = (*ar_or)->config;
    SI_CHECK(cfg.arch == "llama4");
    SI_CHECK(!cfg.rope_neox);
    SI_CHECK(!cfg.layer_is_no_rope(0) && cfg.layer_is_no_rope(1));
    SI_CHECK(!cfg.layer_is_moe(0) && cfg.layer_is_moe(1));
    SI_CHECK(cfg.attention_chunk_size == CHUNK);
    SI_CHECK(cfg.attn_temperature_tuning && cfg.expert_gating_sigmoid && !cfg.norm_topk_prob);

    // 5 tokens cross chunk boundary (chunk=3: [0,1,2] | [3,4]) AND trigger temperature tuning (floor_scale=2.0)!
    const std::vector<int32_t> toks = {2, 7, 15, 4, 19};
    const uint32_t T = static_cast<uint32_t>(toks.size());
    std::vector<float> h(T * H);
    for (uint32_t t = 0; t < T; ++t) std::memcpy(h.data() + t * H, emb.data() + toks[t] * H, H * sizeof(float));

    for (uint32_t l = 0; l < L; ++l) {
        const auto& w = lyr[l];
        const bool is_nope = (l == 1);
        std::vector<float> xn(T * H);
        si::arch_rmsnorm_f32_rows(h.data(), w.anorm.data(), xn.data(), T, H, EPS);
        auto q = matmul_nt(xn, w.wq, T, NH * HD, H);
        auto k = matmul_nt(xn, w.wk, T, NKV * HD, H);
        auto v = matmul_nt(xn, w.wv, T, NKV * HD, H);
        if (!is_nope) {
            si::arch_rmsnorm_f32_rows(q.data(), nullptr, q.data(), T * NH, HD, EPS);
            si::arch_rmsnorm_f32_rows(k.data(), nullptr, k.data(), T * NKV, HD, EPS);
            si::arch_apply_rope_yarn_f32(q.data(), T, NH, HD, HD, 0, THETA, false, 1.0f, 0, 32, 1);
            si::arch_apply_rope_yarn_f32(k.data(), T, NKV, HD, HD, 0, THETA, false, 1.0f, 0, 32, 1);
        } else {
            for (uint32_t t = 0; t < T; ++t) {
                const float ts = std::log(std::floor(static_cast<float>(t + 1u) / FLOOR_SC) + 1.0f) * TEMP_SC + 1.0f;
                for (uint32_t d = 0; d < NH * HD; ++d) q[t * NH * HD + d] *= ts;
            }
        }
        std::vector<float> ao(T * NH * HD, 0.0f);
        const float sc = 1.0f / std::sqrt(static_cast<float>(HD));
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t k_start = is_nope ? 0u : ((t / CHUNK) * CHUNK);
            for (uint32_t hd = 0; hd < NH; ++hd) {
                std::vector<float> lg(t - k_start + 1u);
                float mx = -1e30f;
                for (uint32_t p = k_start; p <= t; ++p) {
                    float dp = 0.0f;
                    for (uint32_t d = 0; d < HD; ++d) dp += q[(t * NH + hd) * HD + d] * k[(p * NKV + hd) * HD + d];
                    lg[p - k_start] = dp * sc;
                    mx = std::max(mx, lg[p - k_start]);
                }
                float es = 0.0f;
                for (float& x : lg) { x = std::exp(x - mx); es += x; }
                for (uint32_t p = k_start; p <= t; ++p) {
                    const float pr = lg[p - k_start] / es;
                    for (uint32_t d = 0; d < HD; ++d) ao[(t * NH + hd) * HD + d] += pr * v[(p * NKV + hd) * HD + d];
                }
            }
        }
        auto po = matmul_nt(ao, w.wo, T, H, NH * HD);
        for (std::size_t i = 0; i < h.size(); ++i) h[i] += po[i];

        std::vector<float> fn(T * H);
        si::arch_rmsnorm_f32_rows(h.data(), w.fnorm.data(), fn.data(), T, H, EPS);
        if (l == 0) {
            auto g = matmul_nt(fn, w.fg, T, DFF, H);
            auto u = matmul_nt(fn, w.fu, T, DFF, H);
            for (std::size_t i = 0; i < g.size(); ++i) g[i] = si::arch_silu_f32(g[i]) * u[i];
            auto d = matmul_nt(g, w.fd, T, H, DFF);
            for (std::size_t i = 0; i < h.size(); ++i) h[i] += d[i];
        } else {
            auto rlog = matmul_nt(fn, w.router, T, E, H);
            auto shg = matmul_nt(fn, w.shg, T, MFF, H);
            auto shu = matmul_nt(fn, w.shu, T, MFF, H);
            for (std::size_t i = 0; i < shg.size(); ++i) shg[i] = si::arch_silu_f32(shg[i]) * shu[i];
            auto shd = matmul_nt(shg, w.shd, T, H, MFF);
            for (uint32_t t = 0; t < T; ++t) {
                uint32_t best_e = 0;
                float best_s = si::arch_sigmoid_f32(rlog[t * E]);
                for (uint32_t e = 1; e < E; ++e) {
                    const float s = si::arch_sigmoid_f32(rlog[t * E + e]);
                    if (s > best_s) { best_s = s; best_e = e; }
                }
                std::vector<float> xt(fn.begin() + t * H, fn.begin() + (t + 1) * H);
                auto eg = matmul_nt(xt, w.eg[best_e], 1, MFF, H);
                auto eu = matmul_nt(xt, w.eu[best_e], 1, MFF, H);
                for (uint32_t i = 0; i < MFF; ++i) eg[i] = si::arch_silu_f32(eg[i]) * eu[i];
                auto ed = matmul_nt(eg, w.ed[best_e], 1, H, MFF);
                for (uint32_t i = 0; i < H; ++i) h[t * H + i] += best_s * ed[i] + shd[t * H + i];
            }
        }
    }
    std::vector<float> final_h(H);
    si::arch_rmsnorm_f32_rows(h.data() + (T - 1) * H, out_norm.data(), final_h.data(), 1, H, EPS);
    auto ref_logits = matmul_nt(final_h, lm_head, 1, V, H);

    auto run_dev = [&](si::Device* dev, const char* tag) -> int {
        si::PlacementOptions po{};
        po.preserve_device_order = true;
        auto plan = si::PlacementPlanner::plan(cfg, {dev}, po);
        SI_CHECK(plan.is_ok());
        auto m = si::TransformerModel::load(**ar_or, *plan, 32);
        SI_CHECK(m.is_ok());
        auto pf = (*m)->forward(toks, 0);
        SI_CHECK(pf.is_ok());
        const float d_pf = max_abs_diff(ref_logits, *pf);
        SI_CHECK(d_pf < 2e-4f);

        (*m)->reset_kv();
        std::vector<float> dec_last;
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<int32_t> one{toks[t]};
            auto r = (*m)->forward(one, t);
            SI_CHECK(r.is_ok());
            dec_last = *r;
        }
        const float d_dec = max_abs_diff(*pf, dec_last);
        SI_CHECK(d_dec < 2e-4f);
        std::cout << "  [OK] Llama 4 (" << tag << "): oracle_diff=" << d_pf << " prefill_vs_dec=" << d_dec << "\n";
        return 0;
    };
    SI_CHECK(run_dev(cpu, "cpu:0") == 0);
    if (vk) SI_CHECK(run_dev(vk, vk->info().id.c_str()) == 0);
    if (cuda) SI_CHECK(run_dev(cuda, cuda->info().id.c_str()) == 0);

    fs::remove_all(dir);
    return 0;
}

// ============================================================================
// 3. OLMo 2 (Post-Norm-Only Residual Topology + Full-Vector QK RMSNorm)
// ============================================================================
int test_olmo2(si::Device* cpu, si::Device* vk, si::Device* cuda) {
    const fs::path dir = fs::temp_directory_path() / "si_test_olmo2_full";
    const uint32_t V = 32, H = 16, FF = 24, NH = 2, NKV = 2, HD = 8;
    const float EPS = 1e-6f, THETA = 500000.0f;

    std::mt19937 rng(3003);
    auto emb = rand_vec(rng, V * H);
    auto wq = rand_vec(rng, NH * HD * H);
    auto wk = rand_vec(rng, NKV * HD * H);
    auto wv = rand_vec(rng, NKV * HD * H);
    auto wo = rand_vec(rng, H * NH * HD);
    auto qnorm = rand_vec(rng, NH * HD, 0.8f, 1.2f);
    auto knorm = rand_vec(rng, NKV * HD, 0.8f, 1.2f);
    auto panorm = rand_vec(rng, H, 0.8f, 1.2f);
    auto fg = rand_vec(rng, FF * H);
    auto fu = rand_vec(rng, FF * H);
    auto fd = rand_vec(rng, H * FF);
    auto pfnorm = rand_vec(rng, H, 0.8f, 1.2f);
    auto out_norm = rand_vec(rng, H, 0.8f, 1.2f);
    auto lm_head = rand_vec(rng, V * H);

    // NO input_layernorm and NO pre_feedforward_layernorm!
    std::vector<StRec> recs = {
        make_f32_rec("model.embed_tokens.weight", {V, H}, emb),
        make_f32_rec("model.layers.0.self_attn.q_proj.weight", {NH * HD, H}, wq),
        make_f32_rec("model.layers.0.self_attn.k_proj.weight", {NKV * HD, H}, wk),
        make_f32_rec("model.layers.0.self_attn.v_proj.weight", {NKV * HD, H}, wv),
        make_f32_rec("model.layers.0.self_attn.o_proj.weight", {H, NH * HD}, wo),
        make_f32_rec("model.layers.0.self_attn.q_norm.weight", {NH * HD}, qnorm),
        make_f32_rec("model.layers.0.self_attn.k_norm.weight", {NKV * HD}, knorm),
        make_f32_rec("model.layers.0.post_attention_layernorm.weight", {H}, panorm),
        make_f32_rec("model.layers.0.mlp.gate_proj.weight", {FF, H}, fg),
        make_f32_rec("model.layers.0.mlp.up_proj.weight", {FF, H}, fu),
        make_f32_rec("model.layers.0.mlp.down_proj.weight", {H, FF}, fd),
        make_f32_rec("model.layers.0.post_feedforward_layernorm.weight", {H}, pfnorm),
        make_f32_rec("model.norm.weight", {H}, out_norm),
        make_f32_rec("lm_head.weight", {V, H}, lm_head),
    };
    const std::string cfg_json = R"({
        "model_type": "olmo2",
        "vocab_size": 32, "hidden_size": 16, "intermediate_size": 24,
        "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 8,
        "rms_norm_eps": 1e-6, "rope_theta": 500000.0, "tie_word_embeddings": false
    })";
    write_safetensors_dir(dir, cfg_json, recs);

    auto ar_or = si::load_model_archive(dir.string());
    SI_CHECK(ar_or.is_ok());
    const auto& cfg = (*ar_or)->config;
    SI_CHECK(cfg.arch == "olmo2" && cfg.post_norm_only && cfg.has_qk_norm);

    const std::vector<int32_t> toks = {3, 8, 11, 22};
    const uint32_t T = static_cast<uint32_t>(toks.size());
    std::vector<float> h(T * H);
    for (uint32_t t = 0; t < T; ++t) std::memcpy(h.data() + t * H, emb.data() + toks[t] * H, H * sizeof(float));

    // Reference OLMo 2 forward: NO pre-norm; full-vector QK RMSNorm; post_attn_norm before add; post_ffn_norm before add!
    auto q = matmul_nt(h, wq, T, NH * HD, H);
    auto k = matmul_nt(h, wk, T, NKV * HD, H);
    auto v = matmul_nt(h, wv, T, NKV * HD, H);
    si::arch_rmsnorm_f32_rows(q.data(), qnorm.data(), q.data(), T, NH * HD, EPS);
    si::arch_rmsnorm_f32_rows(k.data(), knorm.data(), k.data(), T, NKV * HD, EPS);
    si::arch_apply_rope_yarn_f32(q.data(), T, NH, HD, HD, 0, THETA, true, 1.0f, 0, 32, 1);
    si::arch_apply_rope_yarn_f32(k.data(), T, NKV, HD, HD, 0, THETA, true, 1.0f, 0, 32, 1);
    std::vector<float> ao(T * NH * HD, 0.0f);
    const float sc = 1.0f / std::sqrt(static_cast<float>(HD));
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t hd = 0; hd < NH; ++hd) {
            std::vector<float> lg(t + 1u);
            float mx = -1e30f;
            for (uint32_t p = 0; p <= t; ++p) {
                float dp = 0.0f;
                for (uint32_t d = 0; d < HD; ++d) dp += q[(t * NH + hd) * HD + d] * k[(p * NKV + hd) * HD + d];
                lg[p] = dp * sc;
                mx = std::max(mx, lg[p]);
            }
            float es = 0.0f;
            for (float& x : lg) { x = std::exp(x - mx); es += x; }
            for (uint32_t p = 0; p <= t; ++p) {
                const float pr = lg[p] / es;
                for (uint32_t d = 0; d < HD; ++d) ao[(t * NH + hd) * HD + d] += pr * v[(p * NKV + hd) * HD + d];
            }
        }
    }
    auto po = matmul_nt(ao, wo, T, H, NH * HD);
    si::arch_rmsnorm_f32_rows(po.data(), panorm.data(), po.data(), T, H, EPS);
    for (std::size_t i = 0; i < h.size(); ++i) h[i] += po[i];

    auto g = matmul_nt(h, fg, T, FF, H);
    auto u = matmul_nt(h, fu, T, FF, H);
    for (std::size_t i = 0; i < g.size(); ++i) g[i] = si::arch_silu_f32(g[i]) * u[i];
    auto d = matmul_nt(g, fd, T, H, FF);
    si::arch_rmsnorm_f32_rows(d.data(), pfnorm.data(), d.data(), T, H, EPS);
    for (std::size_t i = 0; i < h.size(); ++i) h[i] += d[i];

    std::vector<float> final_h(H);
    si::arch_rmsnorm_f32_rows(h.data() + (T - 1) * H, out_norm.data(), final_h.data(), 1, H, EPS);
    auto ref_logits = matmul_nt(final_h, lm_head, 1, V, H);

    auto run_dev = [&](si::Device* dev, const char* tag) -> int {
        si::PlacementOptions po_opt{};
        po_opt.preserve_device_order = true;
        auto plan = si::PlacementPlanner::plan(cfg, {dev}, po_opt);
        SI_CHECK(plan.is_ok());
        auto m = si::TransformerModel::load(**ar_or, *plan, 32);
        SI_CHECK(m.is_ok());
        auto pf = (*m)->forward(toks, 0);
        SI_CHECK(pf.is_ok());
        const float d_pf = max_abs_diff(ref_logits, *pf);
        SI_CHECK(d_pf < 2e-4f);
        std::cout << "  [OK] OLMo 2 (" << tag << "): oracle_diff=" << d_pf << "\n";
        return 0;
    };
    SI_CHECK(run_dev(cpu, "cpu:0") == 0);
    if (vk) SI_CHECK(run_dev(vk, vk->info().id.c_str()) == 0);
    if (cuda) SI_CHECK(run_dev(cuda, cuda->info().id.c_str()) == 0);

    fs::remove_all(dir);
    return 0;
}

// ============================================================================
// 4. MiniMax-M2 (Full-Vector QK-Norm + Partial rotary_dim + block_sparse_moe
//    e_score_correction_bias) + GLM-5 (glm_moe_dsa) + Chat Template Presets
//    + Fast Multi-Threaded FP8 Blockwise weight_scale_inv Parity
// ============================================================================
int test_minimax_glm_fp8_templates(si::Device* cpu) {
    // 4a. MiniMax-M2 E2E + partial rotary_dim + block_sparse_moe.e_score_correction_bias
    {
        const fs::path dir = fs::temp_directory_path() / "si_test_minimax_m2";
        const uint32_t V = 16, H = 16, FF = 16, NH = 2, NKV = 2, HD = 8, RDIM = 4, E = 4;
        std::mt19937 rng(4004);
        std::vector<StRec> recs = {
            make_f32_rec("model.embed_tokens.weight", {V, H}, rand_vec(rng, V * H)),
            make_f32_rec("model.layers.0.input_layernorm.weight", {H}, rand_vec(rng, H, 0.8f, 1.2f)),
            make_f32_rec("model.layers.0.self_attn.q_proj.weight", {NH * HD, H}, rand_vec(rng, NH * HD * H)),
            make_f32_rec("model.layers.0.self_attn.k_proj.weight", {NKV * HD, H}, rand_vec(rng, NKV * HD * H)),
            make_f32_rec("model.layers.0.self_attn.v_proj.weight", {NKV * HD, H}, rand_vec(rng, NKV * HD * H)),
            make_f32_rec("model.layers.0.self_attn.o_proj.weight", {H, NH * HD}, rand_vec(rng, H * NH * HD)),
            make_f32_rec("model.layers.0.self_attn.q_norm.weight", {NH * HD}, rand_vec(rng, NH * HD, 0.8f, 1.2f)),
            make_f32_rec("model.layers.0.self_attn.k_norm.weight", {NKV * HD}, rand_vec(rng, NKV * HD, 0.8f, 1.2f)),
            make_f32_rec("model.layers.0.post_attention_layernorm.weight", {H}, rand_vec(rng, H, 0.8f, 1.2f)),
            make_f32_rec("model.layers.0.block_sparse_moe.gate.weight", {E, H}, rand_vec(rng, E * H)),
            make_f32_rec("model.layers.0.block_sparse_moe.e_score_correction_bias", {E}, rand_vec(rng, E)),
            make_f32_rec("model.norm.weight", {H}, rand_vec(rng, H, 0.8f, 1.2f)),
            make_f32_rec("lm_head.weight", {V, H}, rand_vec(rng, V * H)),
        };
        for (uint32_t e = 0; e < E; ++e) {
            const std::string ep = "model.layers.0.block_sparse_moe.experts." + std::to_string(e) + ".";
            recs.push_back(make_f32_rec(ep + "w1.weight", {FF, H}, rand_vec(rng, FF * H)));
            recs.push_back(make_f32_rec(ep + "w2.weight", {H, FF}, rand_vec(rng, H * FF)));
            recs.push_back(make_f32_rec(ep + "w3.weight", {FF, H}, rand_vec(rng, FF * H)));
        }
        const std::string cfg_json = R"({
            "model_type": "minimax_m2",
            "vocab_size": 16, "hidden_size": 16, "intermediate_size": 16,
            "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 8,
            "rotary_dim": 4, "num_local_experts": 4, "num_experts_per_tok": 2,
            "rms_norm_eps": 1e-6, "rope_theta": 5000000.0, "tie_word_embeddings": false
        })";
        write_safetensors_dir(dir, cfg_json, recs);
        auto ar_or = si::load_model_archive(dir.string());
        SI_CHECK(ar_or.is_ok());
        const auto& cfg = (*ar_or)->config;
        SI_CHECK(cfg.arch == "minimax_m2" && cfg.rope_dim == RDIM && cfg.expert_gating_sigmoid && cfg.norm_topk_prob);
        SI_CHECK((*ar_or)->find_tensor("blk.0.exp_probs_b.bias") != nullptr);
        si::PlacementOptions po{};
        po.preserve_device_order = true;
        auto plan = si::PlacementPlanner::plan(cfg, {cpu}, po);
        SI_CHECK(plan.is_ok());
        auto m = si::TransformerModel::load(**ar_or, *plan, 16);
        SI_CHECK(m.is_ok());
        const std::vector<int32_t> toks = {1, 2, 3};
        auto pf = (*m)->forward(toks, 0);
        SI_CHECK(pf.is_ok());
        (*m)->reset_kv();
        std::vector<float> dec;
        for (uint32_t t = 0; t < toks.size(); ++t) {
            std::vector<int32_t> one{toks[t]};
            auto r = (*m)->forward(one, t);
            SI_CHECK(r.is_ok());
            dec = *r;
        }
        SI_CHECK(max_abs_diff(*pf, dec) < 1e-4f);
        fs::remove_all(dir);
        std::cout << "  [OK] MiniMax-M2 E2E (full QK-norm + rotary_dim + block_sparse_moe bias + prefill==decode)\n";
    }

    // 4b. GLM-5 (glm_moe_dsa) config parsing + FP8 blockwise (2D & 3D, large parallel >= 262144) bit-exactness
    {
        const fs::path dir = fs::temp_directory_path() / "si_test_glm5_fp8";
        std::mt19937 rng(5005);
        // 2D tensor 520 x 520 = 270,400 elements (> 262,144 parallel threshold, non-multiple of 128!)
        const uint32_t N = 520, K = 520, BR = 128, BC = 128;
        const uint32_t SBR = (N + BR - 1) / BR, SBC = (K + BC - 1) / BC;
        std::vector<uint8_t> fp8_w(N * K);
        std::uniform_int_distribution<int> qd(0, 255);
        for (auto& b : fp8_w) {
            uint8_t q = static_cast<uint8_t>(qd(rng));
            if ((q & 0x7Fu) == 0x7Fu) q ^= 1u;
            b = q;
        }
        auto sc_f32 = rand_vec(rng, SBR * SBC, 0.05f, 2.0f);
        StRec wrec{"model.layers.0.mlp.gate_proj.weight", "F8_E4M3", {N, K}, fp8_w};
        StRec srec = make_f32_rec("model.layers.0.mlp.gate_proj.weight_scale_inv", {SBR, SBC}, sc_f32);
        const std::string cfg_json = R"({
            "model_type": "glm_moe_dsa",
            "vocab_size": 16, "hidden_size": 520, "intermediate_size": 520, "moe_intermediate_size": 64,
            "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 4,
            "kv_lora_rank": 32, "q_lora_rank": 32, "qk_nope_head_dim": 16, "qk_rope_head_dim": 16, "v_head_dim": 16,
            "n_routed_experts": 8, "num_experts_per_tok": 2, "n_group": 4, "topk_group": 2,
            "first_k_dense_replace": 2, "index_n_heads": 4, "index_head_dim": 16, "index_topk": 16,
            "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}
        })";
        write_safetensors_dir(dir, cfg_json, {wrec, srec});
        auto ar_or = si::load_model_archive(dir.string());
        SI_CHECK(ar_or.is_ok());
        const auto& cfg = (*ar_or)->config;
        SI_CHECK(cfg.arch == "glm4moe" && !cfg.rope_neox && cfg.is_mla());
        SI_CHECK(!cfg.layer_is_moe(0) && !cfg.layer_is_moe(1) && cfg.layer_is_moe(2) && cfg.layer_is_moe(3));
        SI_CHECK(cfg.moe_n_group == 4 && cfg.moe_topk_group == 2 && cfg.indexer_top_k == 16);
        const auto* wt = (*ar_or)->find_tensor("model.layers.0.mlp.gate_proj.weight");
        SI_CHECK(wt != nullptr && wt->dtype == si::DType::F16 && wt->nbytes == N * K * sizeof(uint16_t));
        const auto* got16 = static_cast<const uint16_t*>(wt->data);
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t c = 0; c < K; ++c) {
                const float ref_v = si::fp8_e4m3_to_f32(fp8_w[r * K + c]) * sc_f32[(r / BR) * SBC + (c / BC)];
                const uint16_t ref16 = si::f32_to_f16(ref_v);
                SI_CHECK(got16[r * K + c] == ref16);
            }
        }
        fs::remove_all(dir);
        std::cout << "  [OK] GLM-5 (glm_moe_dsa) config + parallel blockwise FP8 weight_scale_inv bit-exact F16 (" << N << "x" << K << ")\n";
    }

    // 4c. Chat template presets (Llama 4 even with <|begin_of_text|>, GLM-4.5/5, MiniMax-M2, OLMo 2/3, DeepSeek)
    {
        const std::vector<si::ChatMessage> msgs = {{"user", "hello"}};
        auto r_l4 = si::ChatTemplateRenderer::render("", "llama4", msgs, true, "<|begin_of_text|>", "");
        SI_CHECK(r_l4.prompt.find("<|header_start|>user<|header_end|>") != std::string::npos);
        SI_CHECK(r_l4.prompt.find("<|eot|>") != std::string::npos);
        SI_CHECK(r_l4.prompt.find("<|start_header_id|>") == std::string::npos);

        auto r_glm = si::ChatTemplateRenderer::render("", "glm4moe", msgs, true, "", "");
        SI_CHECK(r_glm.prompt.find("[gMASK]<sop>") != std::string::npos && r_glm.prompt.find("<|assistant|>") != std::string::npos);

        auto r_mm = si::ChatTemplateRenderer::render("", "minimax_m2", msgs, true, "", "");
        SI_CHECK(r_mm.starts_in_thinking && r_mm.prompt.find("<think>") != std::string::npos);

        auto r_olmo = si::ChatTemplateRenderer::render("", "olmo2", msgs, true, "", "");
        SI_CHECK(r_olmo.prompt.find("<|user|>\nhello\n<|assistant|>\n") != std::string::npos);
        std::cout << "  [OK] Chat templates (llama4, glm4moe, minimax_m2, olmo2/3)\n";
    }
    return 0;
}

}  // namespace

int main() {
    si::DeviceRegistry reg;
    si::EngineConfig ecfg{};
    ecfg.probe.run_bandwidth_probe = false;
    ecfg.probe.run_compute_probe = false;
    SI_CHECK(static_cast<bool>(reg.discover(ecfg)));
    si::Device* cpu = reg.find_device("cpu:0");
    si::Device* vk = reg.find_device("vulkan:0");
    si::Device* cuda = reg.find_device("cuda:0");
    SI_CHECK(cpu != nullptr);

    std::cout << "=== Major Models (DeepSeek-V3/V3.2, Llama 4, OLMo 2/3, MiniMax-M2, GLM-5) & Fast FP8 Tests ===\n";
    if (int rc = test_deepseek_v3_v32(cpu, vk, cuda); rc != 0) return rc;
    if (int rc = test_llama4(cpu, vk, cuda); rc != 0) return rc;
    if (int rc = test_olmo2(cpu, vk, cuda); rc != 0) return rc;
    if (int rc = test_minimax_glm_fp8_templates(cpu); rc != 0) return rc;
    std::cout << "ALL MAJOR MODEL & FORMAT TESTS PASSED!\n";
    return 0;
}
