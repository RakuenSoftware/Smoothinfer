#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "arch/arch_utils.h"
#include "arch/transformer.h"
#include "model/chat_template.h"
#include "model/model_config.h"
#include "hal/registry.h"
#include "plan/planner.h"
#include "runtime/gdn.h"
#include "smoothinfer/hal.h"
#include "smoothinfer/quant.h"

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " << (msg) << "\n";       \
            ++g_failures;                                                                          \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

struct MiniStTensor {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

struct MiniStWriter {
    std::vector<MiniStTensor> tensors;

    void add_f32(const std::string& name, std::vector<int64_t> shape, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * sizeof(float));
        if (!b.empty()) std::memcpy(b.data(), vals.data(), b.size());
        tensors.push_back({name, "F32", std::move(shape), std::move(b)});
    }
    void add_raw(const std::string& name, const std::string& dtype, std::vector<int64_t> shape,
                 const std::vector<uint8_t>& raw) {
        tensors.push_back({name, dtype, std::move(shape), raw});
    }

    bool write(const fs::path& dir, const std::string& config_json) const {
        std::error_code ec;
        fs::create_directories(dir, ec);
        {
            std::ofstream cf(dir / "config.json");
            if (!cf) return false;
            cf << config_json;
        }
        std::ostringstream hdr;
        hdr << "{";
        uint64_t off = 0;
        for (std::size_t i = 0; i < tensors.size(); ++i) {
            if (i > 0) hdr << ",";
            const auto& t = tensors[i];
            hdr << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
            for (std::size_t j = 0; j < t.shape.size(); ++j) {
                if (j > 0) hdr << ",";
                hdr << t.shape[j];
            }
            hdr << "],\"data_offsets\":[" << off << "," << (off + t.bytes.size()) << "]}";
            off += t.bytes.size();
        }
        hdr << "}";
        std::string hstr = hdr.str();
        while ((hstr.size() & 7u) != 0u) hstr.push_back(' ');
        const uint64_t hlen = hstr.size();
        std::ofstream sf(dir / "model.safetensors", std::ios::binary);
        if (!sf) return false;
        sf.write(reinterpret_cast<const char*>(&hlen), 8);
        sf.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
        for (const auto& t : tensors) {
            if (!t.bytes.empty()) sf.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
        }
        return sf.good();
    }
};

std::vector<float> det_vec(std::size_t n, uint32_t seed, float scale = 0.25f) {
    std::vector<float> out(n);
    uint64_t x = 0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(seed) * 0xbf58476d1ce4e5b9ULL);
    for (std::size_t i = 0; i < n; ++i) {
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        const uint32_t u = static_cast<uint32_t>((x * 2685821657736338717ULL) >> 40);
        out[i] = (static_cast<float>(u) / static_cast<float>(1u << 24) * 2.0f - 1.0f) * scale;
    }
    return out;
}

std::vector<float> ref_linear(const std::vector<float>& x, const std::vector<float>& w,
                              uint32_t M, uint32_t N, uint32_t K) {
    std::vector<float> y(static_cast<std::size_t>(M) * N, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                acc += static_cast<double>(x[m * K + k]) * static_cast<double>(w[n * K + k]);
            }
            y[m * N + n] = static_cast<float>(acc);
        }
    }
    return y;
}

std::vector<float> ref_rmsnorm(const std::vector<float>& x, const std::vector<float>& w,
                               uint32_t rows, uint32_t cols, float eps, bool add_one = false) {
    std::vector<float> y(x.size());
    for (uint32_t r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (uint32_t c = 0; c < cols; ++c) ss += static_cast<double>(x[r * cols + c]) * x[r * cols + c];
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / cols) + eps);
        for (uint32_t c = 0; c < cols; ++c) {
            const float sc = w.empty() ? 1.0f : (add_one ? (1.0f + w[c]) : w[c]);
            y[r * cols + c] = x[r * cols + c] * inv * sc;
        }
    }
    return y;
}

std::vector<float> ref_situ(const std::vector<float>& g, const std::vector<float>& u, float b1, float b2) {
    std::vector<float> y(g.size());
    for (std::size_t i = 0; i < g.size(); ++i) {
        const float gc = b1 * std::tanh(g[i] / b1) * si::arch_sigmoid_f32(g[i]);
        const float uc = b2 * std::tanh(u[i] / b2);
        y[i] = gc * uc;
    }
    return y;
}

std::vector<float> ref_swiglu(const std::vector<float>& g, const std::vector<float>& u) {
    std::vector<float> y(g.size());
    for (std::size_t i = 0; i < g.size(); ++i) {
        y[i] = g[i] * si::arch_sigmoid_f32(g[i]) * u[i];
    }
    return y;
}

std::vector<float> ref_swigluoai(const std::vector<float>& g, const std::vector<float>& u, float alpha, float lim) {
    std::vector<float> y(g.size());
    si::arch_swigluoai_mul_f32(g.data(), u.data(), y.data(), g.size(), alpha, lim);
    return y;
}

float max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9f;
    float mx = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
    return mx;
}

si::PlacementPlan single_dev_plan(const si::ModelConfig& cfg, si::Device* dev) {
    si::PlacementPlan plan;
    plan.embed_device = dev;
    plan.lm_head_device = dev;
    plan.layers.resize(cfg.num_layers);
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        plan.layers[l].attn_device = dev;
        plan.layers[l].ffn_device = dev;
    }
    return plan;
}

// ============================================================================
// 1. Kimi-K3 E2E (KDA channel-wise decay + Gated MLA o_gate + Stable LatentMoE
//    + SiTU-GLU beta1=4,beta2=25 + Block AttnRes)
// ============================================================================
bool test_kimi_k3_e2e(const std::vector<si::Device*>& devs) {
    const uint32_t V = 16, H = 16, nh = 2, hd = 8, nope = 4, rope = 4, vd = 4;
    const uint32_t qlr = 6, kvlr = 4, nk = 2, nv = 2, hk = 4, hv = 4, cw = 4;
    const uint32_t frank = 4, grank = 4;
    const uint32_t dense_ff = 12, moe_lat = 8, moe_ff = 10, sh_ff = 8, E = 4, K = 2;
    const float eps = 1e-6f, b1 = 4.0f, b2 = 25.0f;

    MiniStWriter stw;
    auto emb = det_vec(V * H, 101, 0.4f);
    auto out_norm = det_vec(H, 102, 0.2f); for (auto& v : out_norm) v += 1.0f;
    auto lm_head = det_vec(V * H, 103, 0.3f);
    auto out_ar_q = det_vec(H, 104, 0.3f);
    auto out_ar_n = det_vec(H, 105, 0.1f); for (auto& v : out_ar_n) v += 1.0f;
    stw.add_f32("model.embed_tokens.weight", {V, H}, emb);
    stw.add_f32("model.norm.weight", {H}, out_norm);
    stw.add_f32("lm_head.weight", {V, H}, lm_head);
    stw.add_f32("model.output_attn_res.proj.weight", {H}, out_ar_q);
    stw.add_f32("model.output_attn_res.norm.weight", {H}, out_ar_n);

    // Layer 0: KDA + Dense SiTU-GLU + Block AttnRes
    auto l0_an = det_vec(H, 110, 0.1f); for (auto& v : l0_an) v += 1.0f;
    auto l0_fn = det_vec(H, 111, 0.1f); for (auto& v : l0_fn) v += 1.0f;
    auto l0_arq = det_vec(H, 112, 0.25f);
    auto l0_frq = det_vec(H, 113, 0.25f);
    auto l0_q = det_vec(nk * hk * H, 114);
    auto l0_k = det_vec(nk * hk * H, 115);
    auto l0_v = det_vec(nv * hv * H, 116);
    auto l0_fa = det_vec(frank * H, 117);
    auto l0_fb = det_vec(nv * hk * frank, 118);
    auto l0_ga = det_vec(grank * H, 119);
    auto l0_gb = det_vec(nv * hv * grank, 120);
    auto l0_b = det_vec(nv * H, 121);
    auto l0_o = det_vec(H * nv * hv, 122);
    auto l0_qc = det_vec(nk * hk * cw, 123);
    auto l0_kc = det_vec(nk * hk * cw, 124);
    auto l0_vc = det_vec(nv * hv * cw, 125);
    auto l0_alog = det_vec(nv, 126, 0.2f);
    auto l0_dt = det_vec(nv * hk, 127, 0.2f);
    auto l0_onorm = det_vec(hv, 128, 0.1f); for (auto& v : l0_onorm) v += 1.0f;
    auto l0_fg = det_vec(dense_ff * H, 129);
    auto l0_fu = det_vec(dense_ff * H, 130);
    auto l0_fd = det_vec(H * dense_ff, 131);

    stw.add_f32("model.layers.0.input_layernorm.weight", {H}, l0_an);
    stw.add_f32("model.layers.0.post_attention_layernorm.weight", {H}, l0_fn);
    stw.add_f32("model.layers.0.attn_res.proj.weight", {H}, l0_arq);
    stw.add_f32("model.layers.0.ffn_res.proj.weight", {H}, l0_frq);
    stw.add_f32("model.layers.0.linear_attn.q_proj.weight", {nk * hk, H}, l0_q);
    stw.add_f32("model.layers.0.linear_attn.k_proj.weight", {nk * hk, H}, l0_k);
    stw.add_f32("model.layers.0.linear_attn.v_proj.weight", {nv * hv, H}, l0_v);
    stw.add_f32("model.layers.0.linear_attn.f_a_proj.weight", {frank, H}, l0_fa);
    stw.add_f32("model.layers.0.linear_attn.f_b_proj.weight", {nv * hk, frank}, l0_fb);
    stw.add_f32("model.layers.0.linear_attn.g_a_proj.weight", {grank, H}, l0_ga);
    stw.add_f32("model.layers.0.linear_attn.g_b_proj.weight", {nv * hv, grank}, l0_gb);
    stw.add_f32("model.layers.0.linear_attn.b_proj.weight", {nv, H}, l0_b);
    stw.add_f32("model.layers.0.linear_attn.o_proj.weight", {H, nv * hv}, l0_o);
    stw.add_f32("model.layers.0.linear_attn.q_conv1d.weight", {nk * hk, 1, cw}, l0_qc);
    stw.add_f32("model.layers.0.linear_attn.k_conv1d.weight", {nk * hk, 1, cw}, l0_kc);
    stw.add_f32("model.layers.0.linear_attn.v_conv1d.weight", {nv * hv, 1, cw}, l0_vc);
    stw.add_f32("model.layers.0.linear_attn.A_log", {nv}, l0_alog);
    stw.add_f32("model.layers.0.linear_attn.dt_bias", {nv * hk}, l0_dt);
    stw.add_f32("model.layers.0.linear_attn.o_norm.weight", {hv}, l0_onorm);
    stw.add_f32("model.layers.0.mlp.gate_proj.weight", {dense_ff, H}, l0_fg);
    stw.add_f32("model.layers.0.mlp.up_proj.weight", {dense_ff, H}, l0_fu);
    stw.add_f32("model.layers.0.mlp.down_proj.weight", {H, dense_ff}, l0_fd);

    // Layer 1: Gated MLA (o_gate) + Stable LatentMoE (fc1_latent/fc2_latent, SiTU-GLU) + Block AttnRes
    auto l1_an = det_vec(H, 140, 0.1f); for (auto& v : l1_an) v += 1.0f;
    auto l1_fn = det_vec(H, 141, 0.1f); for (auto& v : l1_fn) v += 1.0f;
    auto l1_arq = det_vec(H, 142, 0.25f);
    auto l1_frq = det_vec(H, 143, 0.25f);
    auto l1_wqa = det_vec(qlr * H, 144);
    auto l1_qan = det_vec(qlr, 145, 0.1f); for (auto& v : l1_qan) v += 1.0f;
    auto l1_wqb = det_vec(nh * hd * qlr, 146);
    auto l1_wkva = det_vec((kvlr + rope) * H, 147);
    auto l1_kvan = det_vec(kvlr, 148, 0.1f); for (auto& v : l1_kvan) v += 1.0f;
    auto l1_wkvb = det_vec(nh * (nope + vd) * kvlr, 149);
    auto l1_ogate = det_vec(nh * vd * H, 150);
    auto l1_wo = det_vec(H * nh * vd, 151);
    auto l1_rtr = det_vec(E * H, 152);
    auto l1_ebias = det_vec(E, 153, 0.1f);
    auto l1_lat_dn = det_vec(moe_lat * H, 154);
    auto l1_lat_up = det_vec(H * moe_lat, 155);
    std::vector<std::vector<float>> e_g(E), e_u(E), e_d(E);
    for (uint32_t e = 0; e < E; ++e) {
        e_g[e] = det_vec(moe_ff * moe_lat, 160 + e * 3);
        e_u[e] = det_vec(moe_ff * moe_lat, 161 + e * 3);
        e_d[e] = det_vec(moe_lat * moe_ff, 162 + e * 3);
        const std::string ep = "model.layers.1.mlp.experts." + std::to_string(e) + ".";
        stw.add_f32(ep + "gate_proj.weight", {moe_ff, moe_lat}, e_g[e]);
        stw.add_f32(ep + "up_proj.weight", {moe_ff, moe_lat}, e_u[e]);
        stw.add_f32(ep + "down_proj.weight", {moe_lat, moe_ff}, e_d[e]);
    }
    auto sh_g = det_vec(sh_ff * H, 180);
    auto sh_u = det_vec(sh_ff * H, 181);
    auto sh_d = det_vec(H * sh_ff, 182);

    stw.add_f32("model.layers.1.input_layernorm.weight", {H}, l1_an);
    stw.add_f32("model.layers.1.post_attention_layernorm.weight", {H}, l1_fn);
    stw.add_f32("model.layers.1.attn_res.proj.weight", {H}, l1_arq);
    stw.add_f32("model.layers.1.ffn_res.proj.weight", {H}, l1_frq);
    stw.add_f32("model.layers.1.self_attn.q_a_proj.weight", {qlr, H}, l1_wqa);
    stw.add_f32("model.layers.1.self_attn.q_a_layernorm.weight", {qlr}, l1_qan);
    stw.add_f32("model.layers.1.self_attn.q_b_proj.weight", {nh * hd, qlr}, l1_wqb);
    stw.add_f32("model.layers.1.self_attn.kv_a_proj_with_mqa.weight", {kvlr + rope, H}, l1_wkva);
    stw.add_f32("model.layers.1.self_attn.kv_a_layernorm.weight", {kvlr}, l1_kvan);
    stw.add_f32("model.layers.1.self_attn.kv_b_proj.weight", {nh * (nope + vd), kvlr}, l1_wkvb);
    stw.add_f32("model.layers.1.self_attn.o_gate.weight", {nh * vd, H}, l1_ogate);
    stw.add_f32("model.layers.1.self_attn.o_proj.weight", {H, nh * vd}, l1_wo);
    stw.add_f32("model.layers.1.mlp.gate.weight", {E, H}, l1_rtr);
    stw.add_f32("model.layers.1.mlp.gate.e_score_correction_bias", {E}, l1_ebias);
    stw.add_f32("model.layers.1.mlp.fc1_latent.weight", {moe_lat, H}, l1_lat_dn);
    stw.add_f32("model.layers.1.mlp.fc2_latent.weight", {H, moe_lat}, l1_lat_up);
    stw.add_f32("model.layers.1.mlp.shared_experts.gate_proj.weight", {sh_ff, H}, sh_g);
    stw.add_f32("model.layers.1.mlp.shared_experts.up_proj.weight", {sh_ff, H}, sh_u);
    stw.add_f32("model.layers.1.mlp.shared_experts.down_proj.weight", {H, sh_ff}, sh_d);

    const std::string cfg_json = R"({
      "model_type": "kimi_k3",
      "vocab_size": 16, "hidden_size": 16, "intermediate_size": 12,
      "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 2,
      "head_dim": 8, "qk_nope_head_dim": 4, "qk_rope_head_dim": 4, "v_head_dim": 4,
      "q_lora_rank": 6, "kv_lora_rank": 4,
      "linear_conv_kernel_dim": 4, "linear_num_key_heads": 2, "linear_num_value_heads": 2,
      "linear_key_head_dim": 4, "linear_value_head_dim": 4,
      "layer_types": ["kda", "mla"],
      "num_local_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 10,
      "shared_expert_intermediate_size": 8, "moe_latent_size": 8, "first_k_dense_replace": 1,
      "hidden_act": "situ", "activation_situ_beta": 4.0, "activation_situ_linear_beta": 25.0,
      "attn_res_block_size": 1, "mla_use_output_gate": true,
      "scoring_func": "sigmoid", "norm_topk_prob": true, "rms_norm_eps": 1e-6, "rope_theta": 10000.0
    })";

    const fs::path dir = fs::temp_directory_path() / "si_test_kimi_k3";
    CHECK(stw.write(dir, cfg_json), "write kimi_k3 checkpoint");
    auto arch_or = si::load_model_archive(dir.string());
    CHECK(arch_or.is_ok(), "load kimi_k3 archive");
    const auto& cfg = (*arch_or)->config;
    CHECK(cfg.arch == "kimi_k3" && cfg.gdn_channel_wise_decay && cfg.attn_res_block_size == 1 &&
          cfg.effective_ffn_act() == si::ModelConfig::FfnActKind::SiTU && cfg.moe_latent_size == 8,
          "kimi_k3 config fields");

    // Independent mathematical reference oracle for tokens [1, 4, 9, 2]
    const std::vector<int32_t> toks = {1, 4, 9, 2};
    const uint32_t T = static_cast<uint32_t>(toks.size());
    std::vector<float> h0(T * H);
    for (uint32_t t = 0; t < T; ++t) std::memcpy(h0.data() + t * H, emb.data() + toks[t] * H, H * sizeof(float));

    std::vector<std::vector<float>> ar_blks;
    ar_blks.push_back(h0);
    auto ar_mix = [&](const std::vector<float>& q, const std::vector<float>& nw) {
        std::vector<const float*> ptrs;
        for (const auto& b : ar_blks) ptrs.push_back(b.data());
        std::vector<float> out(T * H);
        si::arch_block_attn_res_mix_f32(ptrs.data(), static_cast<uint32_t>(ptrs.size()),
                                        q.data(), nw.empty() ? nullptr : nw.data(), out.data(), T, H, eps);
        return out;
    };

    // Layer 0 Attn: Block AttnRes -> RMSNorm -> KDA
    auto h = ar_mix(l0_arq, {});
    auto xn = ref_rmsnorm(h, l0_an, T, H, eps);
    auto q0 = ref_linear(xn, l0_q, T, nk * hk, H);
    auto k0 = ref_linear(xn, l0_k, T, nk * hk, H);
    auto v0 = ref_linear(xn, l0_v, T, nv * hv, H);
    const uint32_t conv_d = 2 * nk * hk + nv * hv;
    std::vector<float> qkv0(T * conv_d);
    for (uint32_t t = 0; t < T; ++t) {
        std::memcpy(qkv0.data() + t * conv_d, q0.data() + t * nk * hk, nk * hk * sizeof(float));
        std::memcpy(qkv0.data() + t * conv_d + nk * hk, k0.data() + t * nk * hk, nk * hk * sizeof(float));
        std::memcpy(qkv0.data() + t * conv_d + 2 * nk * hk, v0.data() + t * nv * hv, nv * hv * sizeof(float));
    }
    auto fa0 = ref_linear(xn, l0_fa, T, frank, H);
    auto alpha0 = ref_linear(fa0, l0_fb, T, nv * hk, frank);
    auto ga0 = ref_linear(xn, l0_ga, T, grank, H);
    auto z0 = ref_linear(ga0, l0_gb, T, nv * hv, grank);
    auto beta0 = ref_linear(xn, l0_b, T, nv, H);
    std::vector<float> conv_w;
    conv_w.insert(conv_w.end(), l0_qc.begin(), l0_qc.end());
    conv_w.insert(conv_w.end(), l0_kc.begin(), l0_kc.end());
    conv_w.insert(conv_w.end(), l0_vc.begin(), l0_vc.end());
    si::GdnLayerState gst;
    gst.init(conv_d, cw, nk, nv, hk, hv);
    si::GdnStepInputs gin{};
    gin.seq_len = T; gin.qkv = qkv0.data(); gin.conv_weight = conv_w.data();
    gin.alpha = alpha0.data(); gin.a_log = l0_alog.data(); gin.dt_bias = l0_dt.data();
    gin.beta_in = beta0.data(); gin.z_gate = z0.data(); gin.norm_weight = l0_onorm.data();
    gin.norm_eps = eps; gin.channel_wise_decay = true; gin.dt_bias_per_channel = true;
    std::vector<float> gdn_o(T * nv * hv);
    si::gdn_step_sequential_f32(gst, gin, gdn_o.data());
    auto y0a = ref_linear(gdn_o, l0_o, T, H, nv * hv);
    ar_blks.push_back(y0a);

    // Layer 0 FFN: Block AttnRes -> RMSNorm -> Dense SiTU-GLU
    h = ar_mix(l0_frq, {});
    xn = ref_rmsnorm(h, l0_fn, T, H, eps);
    auto g0f = ref_linear(xn, l0_fg, T, dense_ff, H);
    auto u0f = ref_linear(xn, l0_fu, T, dense_ff, H);
    auto a0f = ref_situ(g0f, u0f, b1, b2);
    auto y0f = ref_linear(a0f, l0_fd, T, H, dense_ff);
    ar_blks.push_back(y0f);

    // Layer 1 Attn: Block AttnRes -> RMSNorm -> Gated MLA
    h = ar_mix(l1_arq, {});
    xn = ref_rmsnorm(h, l1_an, T, H, eps);
    auto ql = ref_rmsnorm(ref_linear(xn, l1_wqa, T, qlr, H), l1_qan, T, qlr, eps);
    auto q1 = ref_linear(ql, l1_wqb, T, nh * hd, qlr);
    auto kva1 = ref_linear(xn, l1_wkva, T, kvlr + rope, H);
    std::vector<float> ckv1(T * kvlr), kpe1(T * rope);
    for (uint32_t t = 0; t < T; ++t) {
        std::memcpy(ckv1.data() + t * kvlr, kva1.data() + t * (kvlr + rope), kvlr * sizeof(float));
        std::memcpy(kpe1.data() + t * rope, kva1.data() + t * (kvlr + rope) + kvlr, rope * sizeof(float));
    }
    auto kvb1 = ref_linear(ref_rmsnorm(ckv1, l1_kvan, T, kvlr, eps), l1_wkvb, T, nh * (nope + vd), kvlr);
    std::vector<float> qpe1(T * nh * rope);
    for (uint32_t t = 0; t < T; ++t)
        for (uint32_t hi = 0; hi < nh; ++hi)
            std::memcpy(qpe1.data() + (t * nh + hi) * rope, q1.data() + (t * nh + hi) * hd + nope, rope * sizeof(float));
    si::arch_apply_rope_yarn_f32(qpe1.data(), T, nh, rope, rope, 0, 10000.0f, false, 1.0f, 0, 32.0f, 1.0f, 1.0f, 0.0f);
    si::arch_apply_rope_yarn_f32(kpe1.data(), T, 1, rope, rope, 0, 10000.0f, false, 1.0f, 0, 32.0f, 1.0f, 1.0f, 0.0f);
    std::vector<float> k1(T * nh * hd, 0.0f), v1(T * nh * vd, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t hi = 0; hi < nh; ++hi) {
            const std::size_t idx = t * nh + hi;
            std::memcpy(q1.data() + idx * hd + nope, qpe1.data() + idx * rope, rope * sizeof(float));
            std::memcpy(k1.data() + idx * hd, kvb1.data() + idx * (nope + vd), nope * sizeof(float));
            std::memcpy(k1.data() + idx * hd + nope, kpe1.data() + t * rope, rope * sizeof(float));
            std::memcpy(v1.data() + idx * vd, kvb1.data() + idx * (nope + vd) + nope, vd * sizeof(float));
        }
    }
    const float sc1 = cfg.mla_attn_scale();
    std::vector<float> ao1(T * nh * vd, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t hi = 0; hi < nh; ++hi) {
            std::vector<float> lg(t + 1);
            float mx = -1e30f;
            for (uint32_t p = 0; p <= t; ++p) {
                float dp = 0.0f;
                for (uint32_t d = 0; d < hd; ++d) dp += q1[(t * nh + hi) * hd + d] * k1[(p * nh + hi) * hd + d];
                lg[p] = dp * sc1;
                mx = std::max(mx, lg[p]);
            }
            float es = 0.0f;
            for (uint32_t p = 0; p <= t; ++p) { lg[p] = std::exp(lg[p] - mx); es += lg[p]; }
            for (uint32_t p = 0; p <= t; ++p) {
                const float pr = lg[p] / es;
                for (uint32_t d = 0; d < vd; ++d) ao1[(t * nh + hi) * vd + d] += pr * v1[(p * nh + hi) * vd + d];
            }
        }
    }
    auto og1 = ref_linear(xn, l1_ogate, T, nh * vd, H);
    for (std::size_t i = 0; i < ao1.size(); ++i) ao1[i] *= si::arch_sigmoid_f32(og1[i]);
    auto y1a = ref_linear(ao1, l1_wo, T, H, nh * vd);
    ar_blks.push_back(y1a);

    // Layer 1 FFN: Block AttnRes -> RMSNorm -> Stable LatentMoE (SiTU) + shared expert (SiTU)
    h = ar_mix(l1_frq, {});
    xn = ref_rmsnorm(h, l1_fn, T, H, eps);
    auto rl = ref_linear(xn, l1_rtr, T, E, H);
    std::vector<uint32_t> tids(T * K); std::vector<float> tw(T * K);
    si::arch_select_moe_topk(rl.data(), T, E, K, cfg, l1_ebias.data(), nullptr, 0, tids.data(), tw.data());
    auto lat_in = ref_linear(xn, l1_lat_dn, T, moe_lat, H);
    std::vector<float> lat_out(T * moe_lat, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        std::vector<float> xt(lat_in.begin() + t * moe_lat, lat_in.begin() + (t + 1) * moe_lat);
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t eid = tids[t * K + k];
            auto eg = ref_linear(xt, e_g[eid], 1, moe_ff, moe_lat);
            auto eu = ref_linear(xt, e_u[eid], 1, moe_ff, moe_lat);
            auto ea = ref_situ(eg, eu, b1, b2);
            auto ed = ref_linear(ea, e_d[eid], 1, moe_lat, moe_ff);
            for (uint32_t d = 0; d < moe_lat; ++d) lat_out[t * moe_lat + d] += tw[t * K + k] * ed[d];
        }
    }
    auto y1f = ref_linear(lat_out, l1_lat_up, T, H, moe_lat);
    auto sh_act = ref_situ(ref_linear(xn, sh_g, T, sh_ff, H), ref_linear(xn, sh_u, T, sh_ff, H), b1, b2);
    auto sh_out = ref_linear(sh_act, sh_d, T, H, sh_ff);
    for (std::size_t i = 0; i < y1f.size(); ++i) y1f[i] += sh_out[i];
    ar_blks.push_back(y1f);

    // Output Block AttnRes -> Final RMSNorm -> LM head (last token)
    h = ar_mix(out_ar_q, out_ar_n);
    std::vector<float> last_h(h.begin() + (T - 1) * H, h.end());
    auto ref_logits = ref_linear(ref_rmsnorm(last_h, out_norm, 1, H, eps), lm_head, 1, V, H);

    for (si::Device* dev : devs) {
        auto plan = single_dev_plan(cfg, dev);
        auto m_or = si::TransformerModel::load(**arch_or, plan, 32, si::KVDType::F32);
        CHECK(m_or.is_ok(), "load kimi_k3 model on " + dev->info().id + ": " + m_or.status().message());
        auto& m = **m_or;
        auto pref_or = m.forward(toks, 0);
        CHECK(pref_or.is_ok(), "kimi_k3 prefill on " + dev->info().id + ": " + pref_or.status().message());
        const float odiff = max_diff(*pref_or, ref_logits);
        m.reset_kv();
        std::vector<float> dec_last;
        for (uint32_t t = 0; t < T; ++t) {
            int32_t one = toks[t];
            auto d_or = m.forward({&one, 1}, t);
            CHECK(d_or.is_ok(), "kimi_k3 decode on " + dev->info().id + ": " + d_or.status().message());
            dec_last = *d_or;
        }
        const float pdiff = max_diff(*pref_or, dec_last);
        std::cout << "  [OK] Kimi-K3 (" << dev->info().id << "): oracle_diff=" << odiff
                  << " prefill_vs_dec=" << pdiff << "\n";
        CHECK(odiff < 5e-4f, "kimi_k3 oracle mismatch on " + dev->info().id);
        CHECK(pdiff < 5e-4f, "kimi_k3 prefill_vs_dec mismatch on " + dev->info().id);
    }
    fs::remove_all(dir);
    return true;
}

// ============================================================================
// 2. GLM-5.4 Loop Transformer E2E (3 physical layers -> 4 apps: 1 prelude +
//    1 looped x2 with separate KV slots + IndexShare across passes + 1 coda)
// ============================================================================
bool test_glm54_loop_e2e(const std::vector<si::Device*>& devs) {
    const uint32_t V = 16, H = 16, nh = 2, hd = 8, nope = 4, rope = 4, vd = 4;
    const uint32_t qlr = 6, kvlr = 4, inh = 2, ihd = 4, itk = 2, FF = 12;
    const float eps = 1e-6f;

    MiniStWriter stw;
    auto emb = det_vec(V * H, 201, 0.35f);
    auto out_norm = det_vec(H, 202, 0.1f); for (auto& v : out_norm) v += 1.0f;
    auto lm_head = det_vec(V * H, 203, 0.25f);
    stw.add_f32("model.embed_tokens.weight", {V, H}, emb);
    stw.add_f32("model.norm.weight", {H}, out_norm);
    stw.add_f32("lm_head.weight", {V, H}, lm_head);

    struct MlaL {
        std::vector<float> an, fn, wqa, qan, wqb, wkva, kvan, wkvb, wo, fg, fu, fd;
        std::vector<float> iqb, ik, iwp, ikn, ikb;
        bool has_idx = false;
    };
    std::vector<MlaL> L(3);
    for (uint32_t l = 0; l < 3; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        uint32_t sd = 210 + l * 30;
        L[l].an = det_vec(H, sd++, 0.1f); for (auto& v : L[l].an) v += 1.0f;
        L[l].fn = det_vec(H, sd++, 0.1f); for (auto& v : L[l].fn) v += 1.0f;
        L[l].wqa = det_vec(qlr * H, sd++);
        L[l].qan = det_vec(qlr, sd++, 0.1f); for (auto& v : L[l].qan) v += 1.0f;
        L[l].wqb = det_vec(nh * hd * qlr, sd++);
        L[l].wkva = det_vec((kvlr + rope) * H, sd++);
        L[l].kvan = det_vec(kvlr, sd++, 0.1f); for (auto& v : L[l].kvan) v += 1.0f;
        L[l].wkvb = det_vec(nh * (nope + vd) * kvlr, sd++);
        L[l].wo = det_vec(H * nh * vd, sd++);
        L[l].fg = det_vec(FF * H, sd++);
        L[l].fu = det_vec(FF * H, sd++);
        L[l].fd = det_vec(H * FF, sd++);
        stw.add_f32(p + "input_layernorm.weight", {H}, L[l].an);
        stw.add_f32(p + "post_attention_layernorm.weight", {H}, L[l].fn);
        stw.add_f32(p + "self_attn.q_a_proj.weight", {qlr, H}, L[l].wqa);
        stw.add_f32(p + "self_attn.q_a_layernorm.weight", {qlr}, L[l].qan);
        stw.add_f32(p + "self_attn.q_b_proj.weight", {nh * hd, qlr}, L[l].wqb);
        stw.add_f32(p + "self_attn.kv_a_proj_with_mqa.weight", {kvlr + rope, H}, L[l].wkva);
        stw.add_f32(p + "self_attn.kv_a_layernorm.weight", {kvlr}, L[l].kvan);
        stw.add_f32(p + "self_attn.kv_b_proj.weight", {nh * (nope + vd), kvlr}, L[l].wkvb);
        stw.add_f32(p + "self_attn.o_proj.weight", {H, nh * vd}, L[l].wo);
        stw.add_f32(p + "mlp.gate_proj.weight", {FF, H}, L[l].fg);
        stw.add_f32(p + "mlp.up_proj.weight", {FF, H}, L[l].fu);
        stw.add_f32(p + "mlp.down_proj.weight", {H, FF}, L[l].fd);
        if (l == 1) {
            L[l].has_idx = true;
            L[l].iqb = det_vec(inh * ihd * qlr, sd++);
            L[l].ik  = det_vec(ihd * H, sd++);
            L[l].iwp = det_vec(inh * H, sd++);
            L[l].ikn = det_vec(ihd, sd++, 0.1f); for (auto& v : L[l].ikn) v += 1.0f;
            L[l].ikb = det_vec(ihd, sd++, 0.05f);
            stw.add_f32(p + "self_attn.indexer.wq_b.weight", {inh * ihd, qlr}, L[l].iqb);
            stw.add_f32(p + "self_attn.indexer.wk.weight", {ihd, H}, L[l].ik);
            stw.add_f32(p + "self_attn.indexer.weights_proj.weight", {inh, H}, L[l].iwp);
            stw.add_f32(p + "self_attn.indexer.k_norm.weight", {ihd}, L[l].ikn);
            stw.add_f32(p + "self_attn.indexer.k_norm.bias", {ihd}, L[l].ikb);
        }
    }

    const std::string cfg_json = R"({
      "model_type": "glm_loop",
      "vocab_size": 16, "hidden_size": 16, "intermediate_size": 12,
      "num_hidden_layers": 3, "num_prelude_layers": 1, "num_loop_layers": 1, "num_loops": 2,
      "num_attention_heads": 2, "num_key_value_heads": 2,
      "head_dim": 8, "qk_nope_head_dim": 4, "qk_rope_head_dim": 4, "v_head_dim": 4,
      "q_lora_rank": 6, "kv_lora_rank": 4,
      "index_n_heads": 2, "index_head_dim": 4, "index_topk": 2, "index_share": true,
      "rms_norm_eps": 1e-6, "rope_theta": 10000.0
    })";

    const fs::path dir = fs::temp_directory_path() / "si_test_glm54_loop";
    CHECK(stw.write(dir, cfg_json), "write glm_loop checkpoint");
    auto arch_or = si::load_model_archive(dir.string());
    CHECK(arch_or.is_ok(), "load glm_loop archive");
    const auto& cfg = (*arch_or)->config;
    CHECK(cfg.arch == "glm_loop" && cfg.has_loop() && cfg.num_layer_apps() == 4 && cfg.index_share_across_loops,
          "glm_loop config");

    // Reference oracle for 4 layer apps: [0, 1 (pass0), 1 (pass1 reusing pass0 indices), 2]
    const std::vector<int32_t> toks = {2, 5, 1, 7, 3};
    const uint32_t T = static_cast<uint32_t>(toks.size());
    std::vector<float> h(T * H);
    for (uint32_t t = 0; t < T; ++t) std::memcpy(h.data() + t * H, emb.data() + toks[t] * H, H * sizeof(float));

    const uint32_t app_map[4] = {0, 1, 1, 2};
    std::vector<std::vector<uint32_t>> pass0_sel;
    const float sc = cfg.mla_attn_scale();
    for (uint32_t app = 0; app < 4; ++app) {
        const auto& lw = L[app_map[app]];
        auto xn = ref_rmsnorm(h, lw.an, T, H, eps);
        auto ql = ref_rmsnorm(ref_linear(xn, lw.wqa, T, qlr, H), lw.qan, T, qlr, eps);
        auto q = ref_linear(ql, lw.wqb, T, nh * hd, qlr);
        auto kva = ref_linear(xn, lw.wkva, T, kvlr + rope, H);
        std::vector<float> ckv(T * kvlr), kpe(T * rope);
        for (uint32_t t = 0; t < T; ++t) {
            std::memcpy(ckv.data() + t * kvlr, kva.data() + t * (kvlr + rope), kvlr * sizeof(float));
            std::memcpy(kpe.data() + t * rope, kva.data() + t * (kvlr + rope) + kvlr, rope * sizeof(float));
        }
        auto kvb = ref_linear(ref_rmsnorm(ckv, lw.kvan, T, kvlr, eps), lw.wkvb, T, nh * (nope + vd), kvlr);
        std::vector<float> qpe(T * nh * rope);
        for (uint32_t t = 0; t < T; ++t)
            for (uint32_t hi = 0; hi < nh; ++hi)
                std::memcpy(qpe.data() + (t * nh + hi) * rope, q.data() + (t * nh + hi) * hd + nope, rope * sizeof(float));
        si::arch_apply_rope_yarn_f32(qpe.data(), T, nh, rope, rope, 0, 10000.0f, false, 1.0f, 0, 32.0f, 1.0f, 1.0f, 0.0f);
        si::arch_apply_rope_yarn_f32(kpe.data(), T, 1, rope, rope, 0, 10000.0f, false, 1.0f, 0, 32.0f, 1.0f, 1.0f, 0.0f);
        std::vector<float> k(T * nh * hd, 0.0f), v(T * nh * vd, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t hi = 0; hi < nh; ++hi) {
                const std::size_t idx = t * nh + hi;
                std::memcpy(q.data() + idx * hd + nope, qpe.data() + idx * rope, rope * sizeof(float));
                std::memcpy(k.data() + idx * hd, kvb.data() + idx * (nope + vd), nope * sizeof(float));
                std::memcpy(k.data() + idx * hd + nope, kpe.data() + t * rope, rope * sizeof(float));
                std::memcpy(v.data() + idx * vd, kvb.data() + idx * (nope + vd) + nope, vd * sizeof(float));
            }
        }
        std::vector<std::vector<uint32_t>> cur_sel(T);
        if (app == 1) {
            auto qi = ref_linear(ql, lw.iqb, T, inh * ihd, qlr);
            auto ki = ref_linear(xn, lw.ik, T, ihd, H);
            auto wi = ref_linear(xn, lw.iwp, T, inh, H);
            si::arch_layernorm_f32_rows(ki.data(), lw.ikn.data(), lw.ikb.data(), ki.data(), T, ihd, eps);
            si::arch_apply_rope_yarn_f32(qi.data(), T, inh, ihd, ihd, 0, 10000.0f, false, 1.0f, 0, 32.0f, 1.0f, 1.0f, 0.0f);
            si::arch_apply_rope_yarn_f32(ki.data(), T, 1, ihd, ihd, 0, 10000.0f, false, 1.0f, 0, 32.0f, 1.0f, 1.0f, 0.0f);
            for (uint32_t t = 0; t < T; ++t) {
                si::arch_dsa_select_tokens_f32(qi.data() + t * inh * ihd, wi.data() + t * inh, ki.data(),
                                               t, inh, ihd, itk, 0, 0, 0, cur_sel[t]);
            }
            pass0_sel = cur_sel;
        } else if (app == 2) {
            cur_sel = pass0_sel; // IndexShare across loop passes!
        } else {
            for (uint32_t t = 0; t < T; ++t) { cur_sel[t].resize(t + 1); for (uint32_t p = 0; p <= t; ++p) cur_sel[t][p] = p; }
        }
        std::vector<float> ao(T * nh * vd, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            const auto& sel = cur_sel[t];
            for (uint32_t hi = 0; hi < nh; ++hi) {
                std::vector<float> lg(sel.size());
                float mx = -1e30f;
                for (std::size_t si = 0; si < sel.size(); ++si) {
                    float dp = 0.0f;
                    for (uint32_t d = 0; d < hd; ++d) dp += q[(t * nh + hi) * hd + d] * k[(sel[si] * nh + hi) * hd + d];
                    lg[si] = dp * sc;
                    mx = std::max(mx, lg[si]);
                }
                float es = 0.0f;
                for (std::size_t si = 0; si < sel.size(); ++si) { lg[si] = std::exp(lg[si] - mx); es += lg[si]; }
                for (std::size_t si = 0; si < sel.size(); ++si) {
                    const float pr = lg[si] / es;
                    for (uint32_t d = 0; d < vd; ++d) ao[(t * nh + hi) * vd + d] += pr * v[(sel[si] * nh + hi) * vd + d];
                }
            }
        }
        auto po = ref_linear(ao, lw.wo, T, H, nh * vd);
        for (std::size_t i = 0; i < h.size(); ++i) h[i] += po[i];
        auto fn = ref_rmsnorm(h, lw.fn, T, H, eps);
        auto fo = ref_linear(ref_swiglu(ref_linear(fn, lw.fg, T, FF, H), ref_linear(fn, lw.fu, T, FF, H)), lw.fd, T, H, FF);
        for (std::size_t i = 0; i < h.size(); ++i) h[i] += fo[i];
    }
    std::vector<float> last_h(h.begin() + (T - 1) * H, h.end());
    auto ref_logits = ref_linear(ref_rmsnorm(last_h, out_norm, 1, H, eps), lm_head, 1, V, H);

    for (si::Device* dev : devs) {
        auto plan = single_dev_plan(cfg, dev);
        auto m_or = si::TransformerModel::load(**arch_or, plan, 32, si::KVDType::F32);
        CHECK(m_or.is_ok(), "load glm_loop on " + dev->info().id + ": " + m_or.status().message());
        auto& m = **m_or;
        auto pref_or = m.forward(toks, 0);
        CHECK(pref_or.is_ok(), "glm_loop prefill on " + dev->info().id);
        const float odiff = max_diff(*pref_or, ref_logits);
        m.reset_kv();
        std::vector<float> dec_last;
        for (uint32_t t = 0; t < T; ++t) {
            int32_t one = toks[t];
            auto d_or = m.forward({&one, 1}, t);
            CHECK(d_or.is_ok(), "glm_loop decode on " + dev->info().id);
            dec_last = *d_or;
        }
        const float pdiff = max_diff(*pref_or, dec_last);
        std::cout << "  [OK] GLM-5.4 Loop (" << dev->info().id << "): oracle_diff=" << odiff
                  << " prefill_vs_dec=" << pdiff << "\n";
        CHECK(odiff < 5e-4f, "glm_loop oracle mismatch");
        CHECK(pdiff < 5e-4f, "glm_loop prefill_vs_dec mismatch");
    }
    fs::remove_all(dir);
    return true;
}

// ============================================================================
// 3. DeepSeek-V4.1 E2E (Single-Pass Sinkhorn-Knopp mHC + CSA2 kv_source_layers
//    + index_source_layers + window_size + hierarchical block indexer + sqrtsoftplus MoE)
// ============================================================================
bool test_deepseek_v41_e2e(const std::vector<si::Device*>& devs) {
    const uint32_t V = 16, H = 16, HC = 2, S = HC * H, nh = 2, hd = 8, nope = 4, rope = 4, vd = 4;
    const uint32_t qlr = 6, kvlr = 4, inh = 2, ihd = 4, itk = 1, win = 2, cbs = 2, ctb = 1;
    const uint32_t E = 4, K = 2, moe_ff = 8, sh_ff = 8;
    const float eps = 1e-6f;

    MiniStWriter stw;
    auto emb = det_vec(V * H, 301, 0.35f);
    auto out_norm = det_vec(H, 302, 0.1f); for (auto& v : out_norm) v += 1.0f;
    auto lm_head = det_vec(V * H, 303, 0.25f);
    stw.add_f32("model.embed_tokens.weight", {V, H}, emb);
    stw.add_f32("model.norm.weight", {H}, out_norm);
    stw.add_f32("lm_head.weight", {V, H}, lm_head);

    struct MhcW { std::vector<float> rms, pp, po, pr, bp, bo, br; float ap, ao, ar; };
    auto make_mhc = [&](const std::string& pfx, uint32_t sd) -> MhcW {
        MhcW w;
        w.rms = det_vec(S, sd++, 0.1f); for (auto& v : w.rms) v += 1.0f;
        w.pp = det_vec(HC * S, sd++); w.po = det_vec(HC * S, sd++); w.pr = det_vec(HC * HC * S, sd++);
        w.bp = det_vec(HC, sd++, 0.1f); w.bo = det_vec(HC, sd++, 0.1f); w.br = det_vec(HC * HC, sd++, 0.2f);
        w.ap = 0.05f; w.ao = 0.05f; w.ar = 0.05f;
        stw.add_f32(pfx + ".rms.weight", {S}, w.rms);
        stw.add_f32(pfx + ".phi_pre.weight", {HC, S}, w.pp);
        stw.add_f32(pfx + ".phi_post.weight", {HC, S}, w.po);
        stw.add_f32(pfx + ".phi_res.weight", {HC * HC, S}, w.pr);
        stw.add_f32(pfx + ".b_pre", {HC}, w.bp);
        stw.add_f32(pfx + ".b_post", {HC}, w.bo);
        stw.add_f32(pfx + ".b_res", {HC * HC}, w.br);
        stw.add_f32(pfx + ".alpha_pre", {1}, {w.ap});
        stw.add_f32(pfx + ".alpha_post", {1}, {w.ao});
        stw.add_f32(pfx + ".alpha_res", {1}, {w.ar});
        return w;
    };

    struct L41 {
        MhcW ma, mf;
        std::vector<float> an, fn, wqa, qan, wqb, wkva, kvan, wkvb, wo;
        std::vector<float> iqb, ik, iwp, ikn, ikb;
        std::vector<float> rtr, ebias, sh_g, sh_u, sh_d;
        std::vector<std::vector<float>> eg, eu, ed;
    };
    std::vector<L41> L(2);
    for (uint32_t l = 0; l < 2; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        uint32_t sd = 310 + l * 60;
        L[l].ma = make_mhc(p + "mhc_attn", sd); sd += 10;
        L[l].mf = make_mhc(p + "mhc_ffn", sd);  sd += 10;
        L[l].an = det_vec(H, sd++, 0.1f); for (auto& v : L[l].an) v += 1.0f;
        L[l].fn = det_vec(H, sd++, 0.1f); for (auto& v : L[l].fn) v += 1.0f;
        L[l].wqa = det_vec(qlr * H, sd++);
        L[l].qan = det_vec(qlr, sd++, 0.1f); for (auto& v : L[l].qan) v += 1.0f;
        L[l].wqb = det_vec(nh * hd * qlr, sd++);
        L[l].wo = det_vec(H * nh * vd, sd++);
        stw.add_f32(p + "input_layernorm.weight", {H}, L[l].an);
        stw.add_f32(p + "post_attention_layernorm.weight", {H}, L[l].fn);
        stw.add_f32(p + "self_attn.q_a_proj.weight", {qlr, H}, L[l].wqa);
        stw.add_f32(p + "self_attn.q_a_layernorm.weight", {qlr}, L[l].qan);
        stw.add_f32(p + "self_attn.q_b_proj.weight", {nh * hd, qlr}, L[l].wqb);
        stw.add_f32(p + "self_attn.o_proj.weight", {H, nh * vd}, L[l].wo);
        if (l == 0) {
            // Only layer 0 owns KV & DSA indexer! Layer 1 shares both via kv_source_layers=[0] & index_source_layers=[0]!
            L[l].wkva = det_vec((kvlr + rope) * H, sd++);
            L[l].kvan = det_vec(kvlr, sd++, 0.1f); for (auto& v : L[l].kvan) v += 1.0f;
            L[l].wkvb = det_vec(nh * (nope + vd) * kvlr, sd++);
            L[l].iqb = det_vec(inh * ihd * qlr, sd++);
            L[l].ik  = det_vec(ihd * H, sd++);
            L[l].iwp = det_vec(inh * H, sd++);
            L[l].ikn = det_vec(ihd, sd++, 0.1f); for (auto& v : L[l].ikn) v += 1.0f;
            L[l].ikb = det_vec(ihd, sd++, 0.05f);
            stw.add_f32(p + "self_attn.kv_a_proj_with_mqa.weight", {kvlr + rope, H}, L[l].wkva);
            stw.add_f32(p + "self_attn.kv_a_layernorm.weight", {kvlr}, L[l].kvan);
            stw.add_f32(p + "self_attn.kv_b_proj.weight", {nh * (nope + vd), kvlr}, L[l].wkvb);
            stw.add_f32(p + "self_attn.indexer.wq_b.weight", {inh * ihd, qlr}, L[l].iqb);
            stw.add_f32(p + "self_attn.indexer.wk.weight", {ihd, H}, L[l].ik);
            stw.add_f32(p + "self_attn.indexer.weights_proj.weight", {inh, H}, L[l].iwp);
            stw.add_f32(p + "self_attn.indexer.k_norm.weight", {ihd}, L[l].ikn);
            stw.add_f32(p + "self_attn.indexer.k_norm.bias", {ihd}, L[l].ikb);
        }
        L[l].rtr = det_vec(E * H, sd++);
        L[l].ebias = det_vec(E, sd++, 0.1f);
        stw.add_f32(p + "mlp.gate.weight", {E, H}, L[l].rtr);
        stw.add_f32(p + "mlp.gate.e_score_correction_bias", {E}, L[l].ebias);
        L[l].eg.resize(E); L[l].eu.resize(E); L[l].ed.resize(E);
        for (uint32_t e = 0; e < E; ++e) {
            L[l].eg[e] = det_vec(moe_ff * H, sd++);
            L[l].eu[e] = det_vec(moe_ff * H, sd++);
            L[l].ed[e] = det_vec(H * moe_ff, sd++);
            const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
            stw.add_f32(ep + "gate_proj.weight", {moe_ff, H}, L[l].eg[e]);
            stw.add_f32(ep + "up_proj.weight", {moe_ff, H}, L[l].eu[e]);
            stw.add_f32(ep + "down_proj.weight", {H, moe_ff}, L[l].ed[e]);
        }
        L[l].sh_g = det_vec(sh_ff * H, sd++);
        L[l].sh_u = det_vec(sh_ff * H, sd++);
        L[l].sh_d = det_vec(H * sh_ff, sd++);
        stw.add_f32(p + "mlp.shared_experts.gate_proj.weight", {sh_ff, H}, L[l].sh_g);
        stw.add_f32(p + "mlp.shared_experts.up_proj.weight", {sh_ff, H}, L[l].sh_u);
        stw.add_f32(p + "mlp.shared_experts.down_proj.weight", {H, sh_ff}, L[l].sh_d);
    }

    const std::string cfg_json = R"({
      "model_type": "deepseek_v41",
      "vocab_size": 16, "dim": 16, "n_layers": 2, "n_heads": 2, "head_dim": 8,
      "rope_head_dim": 4, "q_lora_rank": 6, "kv_lora_rank": 4, "v_head_dim": 4,
      "hc_mult": 2,
      "window_size": 2, "kv_source_layers": [0], "index_source_layers": [0],
      "index_n_heads": 2, "index_head_dim": 4, "index_topk": 1,
      "candidate_block_size": 2, "candidate_topk_blocks": 1,
      "n_routed_experts": 4, "n_activated_experts": 2, "n_group": 2, "topk_group": 1,
      "moe_inter_dim": 8, "n_shared_experts": 1, "score_func": "sqrtsoftplus",
      "original_seq_len": 8, "rope_factor": 2.0, "rope_theta": 10000.0, "rms_norm_eps": 1e-6
    })";

    const fs::path dir = fs::temp_directory_path() / "si_test_deepseek_v41";
    CHECK(stw.write(dir, cfg_json), "write deepseek_v41 checkpoint");
    auto arch_or = si::load_model_archive(dir.string());
    CHECK(arch_or.is_ok(), "load deepseek_v41 archive");
    const auto& cfg = (*arch_or)->config;
    CHECK(cfg.arch == "deepseek_v41" && cfg.is_mhc() && cfg.hc_count == 2 &&
          cfg.effective_moe_gating() == si::ModelConfig::MoEGatingFunc::SqrtSoftplus &&
          cfg.layer_kv_src(1) == 0 && cfg.layer_index_src(1) == 0 && cfg.indexer_local_window == 2,
          "deepseek_v41 config fields");

    // Independent mathematical oracle for 6 tokens (triggers hierarchical candidate_block_size=2 + window_size=2!)
    const std::vector<int32_t> toks = {1, 3, 5, 2, 7, 4};
    const uint32_t T = static_cast<uint32_t>(toks.size());
    std::vector<float> xs(T * S);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t c = 0; c < HC; ++c) {
            std::memcpy(xs.data() + (t * HC + c) * H, emb.data() + toks[t] * H, H * sizeof(float));
        }
    }
    std::vector<float> shared_k, shared_v;
    std::vector<std::vector<uint32_t>> shared_sel(T);
    const float sc = cfg.mla_attn_scale();

    for (uint32_t l = 0; l < 2; ++l) {
        const auto& lw = L[l];
        std::vector<float> xin(T * H), hpost(T * HC), hres(T * HC * HC);
        si::arch_mhc_pre_f32(xs.data(), T, HC, H, lw.ma.rms.data(), eps,
                             lw.ma.pp.data(), lw.ma.po.data(), lw.ma.pr.data(),
                             lw.ma.ap, lw.ma.ao, lw.ma.ar,
                             lw.ma.bp.data(), lw.ma.bo.data(), lw.ma.br.data(),
                             xin.data(), hpost.data(), hres.data());
        auto xn = ref_rmsnorm(xin, lw.an, T, H, eps);
        auto ql = ref_rmsnorm(ref_linear(xn, lw.wqa, T, qlr, H), lw.qan, T, qlr, eps);
        auto q = ref_linear(ql, lw.wqb, T, nh * hd, qlr);
        std::vector<float> qpe(T * nh * rope);
        for (uint32_t t = 0; t < T; ++t)
            for (uint32_t hi = 0; hi < nh; ++hi)
                std::memcpy(qpe.data() + (t * nh + hi) * rope, q.data() + (t * nh + hi) * hd + nope, rope * sizeof(float));
        si::arch_apply_rope_yarn_f32(qpe.data(), T, nh, rope, rope, 0, 10000.0f, false, 2.0f, 8, 32.0f, 1.0f, 1.0f, 0.0f);
        for (uint32_t t = 0; t < T; ++t)
            for (uint32_t hi = 0; hi < nh; ++hi)
                std::memcpy(q.data() + (t * nh + hi) * hd + nope, qpe.data() + (t * nh + hi) * rope, rope * sizeof(float));
        if (l == 0) {
            auto kva = ref_linear(xn, lw.wkva, T, kvlr + rope, H);
            std::vector<float> ckv(T * kvlr), kpe(T * rope);
            for (uint32_t t = 0; t < T; ++t) {
                std::memcpy(ckv.data() + t * kvlr, kva.data() + t * (kvlr + rope), kvlr * sizeof(float));
                std::memcpy(kpe.data() + t * rope, kva.data() + t * (kvlr + rope) + kvlr, rope * sizeof(float));
            }
            auto kvb = ref_linear(ref_rmsnorm(ckv, lw.kvan, T, kvlr, eps), lw.wkvb, T, nh * (nope + vd), kvlr);
            si::arch_apply_rope_yarn_f32(kpe.data(), T, 1, rope, rope, 0, 10000.0f, false, 2.0f, 8, 32.0f, 1.0f, 1.0f, 0.0f);
            shared_k.assign(T * nh * hd, 0.0f);
            shared_v.assign(T * nh * vd, 0.0f);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t hi = 0; hi < nh; ++hi) {
                    const std::size_t idx = t * nh + hi;
                    std::memcpy(shared_k.data() + idx * hd, kvb.data() + idx * (nope + vd), nope * sizeof(float));
                    std::memcpy(shared_k.data() + idx * hd + nope, kpe.data() + t * rope, rope * sizeof(float));
                    std::memcpy(shared_v.data() + idx * vd, kvb.data() + idx * (nope + vd) + nope, vd * sizeof(float));
                }
            }
            auto qi = ref_linear(ql, lw.iqb, T, inh * ihd, qlr);
            auto ki = ref_linear(xn, lw.ik, T, ihd, H);
            auto wi = ref_linear(xn, lw.iwp, T, inh, H);
            si::arch_layernorm_f32_rows(ki.data(), lw.ikn.data(), lw.ikb.data(), ki.data(), T, ihd, eps);
            si::arch_apply_rope_yarn_f32(qi.data(), T, inh, ihd, ihd, 0, 10000.0f, false, 2.0f, 8, 32.0f, 1.0f, 1.0f, 0.0f);
            si::arch_apply_rope_yarn_f32(ki.data(), T, 1, ihd, ihd, 0, 10000.0f, false, 2.0f, 8, 32.0f, 1.0f, 1.0f, 0.0f);
            for (uint32_t t = 0; t < T; ++t) {
                si::arch_dsa_select_tokens_f32(qi.data() + t * inh * ihd, wi.data() + t * inh, ki.data(),
                                               t, inh, ihd, itk, win, cbs, ctb, shared_sel[t]);
            }
        }
        std::vector<float> ao(T * nh * vd, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            const auto& sel = shared_sel[t];
            for (uint32_t hi = 0; hi < nh; ++hi) {
                std::vector<float> lg(sel.size());
                float mx = -1e30f;
                for (std::size_t si = 0; si < sel.size(); ++si) {
                    float dp = 0.0f;
                    for (uint32_t d = 0; d < hd; ++d) dp += q[(t * nh + hi) * hd + d] * shared_k[(sel[si] * nh + hi) * hd + d];
                    lg[si] = dp * sc;
                    mx = std::max(mx, lg[si]);
                }
                float es = 0.0f;
                for (std::size_t si = 0; si < sel.size(); ++si) { lg[si] = std::exp(lg[si] - mx); es += lg[si]; }
                for (std::size_t si = 0; si < sel.size(); ++si) {
                    const float pr = lg[si] / es;
                    for (uint32_t d = 0; d < vd; ++d) ao[(t * nh + hi) * vd + d] += pr * shared_v[(sel[si] * nh + hi) * vd + d];
                }
            }
        }
        auto po = ref_linear(ao, lw.wo, T, H, nh * vd);
        si::arch_mhc_post_res_f32(xs.data(), po.data(), hpost.data(), hres.data(), T, HC, H);

        // FFN mHC + sqrtsoftplus grouped MoE + shared expert
        si::arch_mhc_pre_f32(xs.data(), T, HC, H, lw.mf.rms.data(), eps,
                             lw.mf.pp.data(), lw.mf.po.data(), lw.mf.pr.data(),
                             lw.mf.ap, lw.mf.ao, lw.mf.ar,
                             lw.mf.bp.data(), lw.mf.bo.data(), lw.mf.br.data(),
                             xin.data(), hpost.data(), hres.data());
        auto fn = ref_rmsnorm(xin, lw.fn, T, H, eps);
        auto rl = ref_linear(fn, lw.rtr, T, E, H);
        std::vector<uint32_t> tids(T * K); std::vector<float> tw(T * K);
        si::arch_select_moe_topk(rl.data(), T, E, K, cfg, lw.ebias.data(), nullptr, 0, tids.data(), tw.data());
        std::vector<float> fo(T * H, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<float> xt(fn.begin() + t * H, fn.begin() + (t + 1) * H);
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t eid = tids[t * K + k];
                auto ea = ref_swiglu(ref_linear(xt, lw.eg[eid], 1, moe_ff, H), ref_linear(xt, lw.eu[eid], 1, moe_ff, H));
                auto ed = ref_linear(ea, lw.ed[eid], 1, H, moe_ff);
                for (uint32_t d = 0; d < H; ++d) fo[t * H + d] += tw[t * K + k] * ed[d];
            }
        }
        auto sho = ref_linear(ref_swiglu(ref_linear(fn, lw.sh_g, T, sh_ff, H), ref_linear(fn, lw.sh_u, T, sh_ff, H)), lw.sh_d, T, H, sh_ff);
        for (std::size_t i = 0; i < fo.size(); ++i) fo[i] += sho[i];
        si::arch_mhc_post_res_f32(xs.data(), fo.data(), hpost.data(), hres.data(), T, HC, H);
    }
    std::vector<float> last_h(H, 0.0f);
    for (uint32_t c = 0; c < HC; ++c)
        for (uint32_t d = 0; d < H; ++d)
            last_h[d] += xs[((T - 1) * HC + c) * H + d] / static_cast<float>(HC);
    auto ref_logits = ref_linear(ref_rmsnorm(last_h, out_norm, 1, H, eps), lm_head, 1, V, H);

    for (si::Device* dev : devs) {
        auto plan = single_dev_plan(cfg, dev);
        auto m_or = si::TransformerModel::load(**arch_or, plan, 32, si::KVDType::F32);
        CHECK(m_or.is_ok(), "load deepseek_v41 on " + dev->info().id + ": " + m_or.status().message());
        auto& m = **m_or;
        auto pref_or = m.forward(toks, 0);
        CHECK(pref_or.is_ok(), "deepseek_v41 prefill on " + dev->info().id);
        const float odiff = max_diff(*pref_or, ref_logits);
        m.reset_kv();
        std::vector<float> dec_last;
        for (uint32_t t = 0; t < T; ++t) {
            int32_t one = toks[t];
            auto d_or = m.forward({&one, 1}, t);
            CHECK(d_or.is_ok(), "deepseek_v41 decode on " + dev->info().id);
            dec_last = *d_or;
        }
        const float pdiff = max_diff(*pref_or, dec_last);
        std::cout << "  [OK] DeepSeek-V4.1 (" << dev->info().id << "): oracle_diff=" << odiff
                  << " prefill_vs_dec=" << pdiff << "\n";
        CHECK(odiff < 5e-4f, "deepseek_v41 oracle mismatch");
        CHECK(pdiff < 5e-4f, "deepseek_v41 prefill_vs_dec mismatch");
    }
    fs::remove_all(dir);
    return true;
}

// ============================================================================
// 4. MiniMax-M3 / MiniMax-M4 (MSA / MSA2 block-sparse GQA + Gemma (1+w) norm
//    + SwiGLU-OAI + per-head QK-norm + partial RoPE + sigmoid MoE)
// ============================================================================
bool test_minimax_m3_m4_e2e(const std::vector<si::Device*>& devs) {
    const uint32_t V = 16, H = 16, nh = 2, nkv = 2, hd = 8, rdim = 4;
    const uint32_t inh = 2, ihd = 4, bsz = 2, topk_b = 1, init_b = 1, loc_b = 1;
    const uint32_t E = 4, K = 2, moe_ff = 8, sh_ff = 8;
    const float eps = 1e-6f, alpha = 1.702f, lim = 7.0f;

    MiniStWriter stw;
    auto emb = det_vec(V * H, 401, 0.35f);
    auto out_norm = det_vec(H, 402, 0.15f);
    auto lm_head = det_vec(V * H, 403, 0.25f);
    stw.add_f32("model.embed_tokens.weight", {V, H}, emb);
    stw.add_f32("model.norm.weight", {H}, out_norm);
    stw.add_f32("lm_head.weight", {V, H}, lm_head);

    auto an = det_vec(H, 410, 0.15f);
    auto fn = det_vec(H, 411, 0.15f);
    auto wq = det_vec(nh * hd * H, 412);
    auto wk = det_vec(nkv * hd * H, 413);
    auto wv = det_vec(nkv * hd * H, 414);
    auto wo = det_vec(H * nh * hd, 415);
    auto qn = det_vec(hd, 416, 0.1f); for (auto& v : qn) v += 1.0f;
    auto kn = det_vec(hd, 417, 0.1f); for (auto& v : kn) v += 1.0f;
    auto iq = det_vec(inh * ihd * H, 418);
    auto ik = det_vec(inh * ihd * H, 419);
    auto rtr = det_vec(E * H, 420);
    auto ebias = det_vec(E, 421, 0.1f);
    std::vector<std::vector<float>> eg(E), eu(E), ed(E);
    for (uint32_t e = 0; e < E; ++e) {
        eg[e] = det_vec(moe_ff * H, 430 + e * 3);
        eu[e] = det_vec(moe_ff * H, 431 + e * 3);
        ed[e] = det_vec(H * moe_ff, 432 + e * 3);
        const std::string ep = "model.layers.0.block_sparse_moe.experts." + std::to_string(e) + ".";
        stw.add_f32(ep + "w1.weight", {moe_ff, H}, eg[e]);
        stw.add_f32(ep + "w3.weight", {moe_ff, H}, eu[e]);
        stw.add_f32(ep + "w2.weight", {H, moe_ff}, ed[e]);
    }
    auto shg = det_vec(sh_ff * H, 450), shu = det_vec(sh_ff * H, 451), shd = det_vec(H * sh_ff, 452);

    stw.add_f32("model.layers.0.input_layernorm.weight", {H}, an);
    stw.add_f32("model.layers.0.post_attention_layernorm.weight", {H}, fn);
    stw.add_f32("model.layers.0.self_attn.q_proj.weight", {nh * hd, H}, wq);
    stw.add_f32("model.layers.0.self_attn.k_proj.weight", {nkv * hd, H}, wk);
    stw.add_f32("model.layers.0.self_attn.v_proj.weight", {nkv * hd, H}, wv);
    stw.add_f32("model.layers.0.self_attn.o_proj.weight", {H, nh * hd}, wo);
    stw.add_f32("model.layers.0.self_attn.q_norm.weight", {hd}, qn);
    stw.add_f32("model.layers.0.self_attn.k_norm.weight", {hd}, kn);
    stw.add_f32("model.layers.0.self_attn.indexer.q_proj.weight", {inh * ihd, H}, iq);
    stw.add_f32("model.layers.0.self_attn.indexer.k_proj.weight", {inh * ihd, H}, ik);
    stw.add_f32("model.layers.0.block_sparse_moe.gate.weight", {E, H}, rtr);
    stw.add_f32("model.layers.0.block_sparse_moe.e_score_correction_bias", {E}, ebias);
    stw.add_f32("model.layers.0.block_sparse_moe.shared_expert.w1.weight", {sh_ff, H}, shg);
    stw.add_f32("model.layers.0.block_sparse_moe.shared_expert.w3.weight", {sh_ff, H}, shu);
    stw.add_f32("model.layers.0.block_sparse_moe.shared_expert.w2.weight", {H, sh_ff}, shd);

    const std::string cfg_json = R"({
      "model_type": "minimax_m4",
      "text_config": {
        "model_type": "minimax_m4",
        "vocab_size": 16, "hidden_size": 16, "intermediate_size": 8,
        "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 8,
        "rotary_dim": 4, "rope_theta": 5000000.0, "rms_norm_eps": 1e-6,
        "use_gemma_norm": true, "use_qk_norm": true,
        "hidden_act": "swigluoai", "swiglu_alpha": 1.702, "swiglu_limit": 7.0,
        "num_local_experts": 4, "num_experts_per_tok": 2, "shared_intermediate_size": 8,
        "scoring_func": "sigmoid", "use_routing_bias": true,
        "index_block_size": 2, "index_topk_blocks": 1, "index_local_blocks": 1, "index_init_blocks": 1,
        "indexer_num_heads": 2, "indexer_head_dim": 4, "index_lookahead": 2
      }
    })";

    const fs::path dir = fs::temp_directory_path() / "si_test_minimax_m4";
    CHECK(stw.write(dir, cfg_json), "write minimax_m4 checkpoint");
    auto arch_or = si::load_model_archive(dir.string());
    CHECK(arch_or.is_ok(), "load minimax_m4 archive");
    const auto& cfg = (*arch_or)->config;
    CHECK(cfg.arch == "minimax_m4" && cfg.rms_norm_add_one && cfg.final_norm_add_one &&
          cfg.effective_ffn_act() == si::ModelConfig::FfnActKind::SwiGLUOAI &&
          cfg.msa_block_size == 2 && cfg.msa_topk_blocks == 1 && cfg.msa_lookahead == 2,
          "minimax_m4 config fields");

    // 8 tokens => 4 blocks of 2 > topk(1)+init(1)+local(1)=3, exercising MSA2 block selection!
    const std::vector<int32_t> toks = {0, 3, 6, 9, 2, 5, 8, 1};
    const uint32_t T = static_cast<uint32_t>(toks.size());
    std::vector<float> h(T * H);
    for (uint32_t t = 0; t < T; ++t) std::memcpy(h.data() + t * H, emb.data() + toks[t] * H, H * sizeof(float));

    auto xn = ref_rmsnorm(h, an, T, H, eps, /*add_one=*/true);
    auto q = ref_linear(xn, wq, T, nh * hd, H);
    auto k = ref_linear(xn, wk, T, nkv * hd, H);
    auto v = ref_linear(xn, wv, T, nkv * hd, H);
    q = ref_rmsnorm(q, qn, T * nh, hd, eps, false);
    k = ref_rmsnorm(k, kn, T * nkv, hd, eps, false);
    si::arch_apply_rope_yarn_f32(q.data(), T, nh, hd, rdim, 0, 5000000.0f, true, 1.0f, 0, 32.0f, 1.0f, 1.0f, 0.0f);
    si::arch_apply_rope_yarn_f32(k.data(), T, nkv, hd, rdim, 0, 5000000.0f, true, 1.0f, 0, 32.0f, 1.0f, 1.0f, 0.0f);
    auto qi = ref_linear(xn, iq, T, inh * ihd, H);
    auto ki = ref_linear(xn, ik, T, inh * ihd, H);

    const float ascale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::vector<float> ao(T * nh * hd, 0.0f);
    std::vector<uint32_t> sel;
    for (uint32_t t = 0; t < T; ++t) {
        si::arch_msa_select_blocks_f32(qi.data() + t * inh * ihd, ki.data(), t, inh, ihd,
                                       bsz, topk_b, init_b, loc_b, sel);
        for (uint32_t hi = 0; hi < nh; ++hi) {
            std::vector<float> lg(sel.size());
            float mx = -1e30f;
            for (std::size_t si = 0; si < sel.size(); ++si) {
                float dp = 0.0f;
                for (uint32_t d = 0; d < hd; ++d) dp += q[(t * nh + hi) * hd + d] * k[(sel[si] * nkv + hi) * hd + d];
                lg[si] = dp * ascale;
                mx = std::max(mx, lg[si]);
            }
            float es = 0.0f;
            for (std::size_t si = 0; si < sel.size(); ++si) { lg[si] = std::exp(lg[si] - mx); es += lg[si]; }
            for (std::size_t si = 0; si < sel.size(); ++si) {
                const float pr = lg[si] / es;
                for (uint32_t d = 0; d < hd; ++d) ao[(t * nh + hi) * hd + d] += pr * v[(sel[si] * nkv + hi) * hd + d];
            }
        }
    }
    auto po = ref_linear(ao, wo, T, H, nh * hd);
    for (std::size_t i = 0; i < h.size(); ++i) h[i] += po[i];

    auto fn_h = ref_rmsnorm(h, fn, T, H, eps, /*add_one=*/true);
    auto rl = ref_linear(fn_h, rtr, T, E, H);
    std::vector<uint32_t> tids(T * K); std::vector<float> tw(T * K);
    si::arch_select_moe_topk(rl.data(), T, E, K, cfg, ebias.data(), nullptr, 0, tids.data(), tw.data());
    std::vector<float> fo(T * H, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        std::vector<float> xt(fn_h.begin() + t * H, fn_h.begin() + (t + 1) * H);
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t eid = tids[t * K + k];
            auto ea = ref_swigluoai(ref_linear(xt, eg[eid], 1, moe_ff, H), ref_linear(xt, eu[eid], 1, moe_ff, H), alpha, lim);
            auto ed_o = ref_linear(ea, ed[eid], 1, H, moe_ff);
            for (uint32_t d = 0; d < H; ++d) fo[t * H + d] += tw[t * K + k] * ed_o[d];
        }
    }
    auto sha = ref_swigluoai(ref_linear(fn_h, shg, T, sh_ff, H), ref_linear(fn_h, shu, T, sh_ff, H), alpha, lim);
    auto sho = ref_linear(sha, shd, T, H, sh_ff);
    for (std::size_t i = 0; i < h.size(); ++i) h[i] += fo[i] + sho[i];
    std::vector<float> last_h(h.begin() + (T - 1) * H, h.end());
    auto ref_logits = ref_linear(ref_rmsnorm(last_h, out_norm, 1, H, eps, /*add_one=*/true), lm_head, 1, V, H);

    for (si::Device* dev : devs) {
        auto plan = single_dev_plan(cfg, dev);
        auto m_or = si::TransformerModel::load(**arch_or, plan, 32, si::KVDType::F32);
        CHECK(m_or.is_ok(), "load minimax_m4 on " + dev->info().id + ": " + m_or.status().message());
        auto& m = **m_or;
        auto pref_or = m.forward(toks, 0);
        CHECK(pref_or.is_ok(), "minimax_m4 prefill on " + dev->info().id);
        const float odiff = max_diff(*pref_or, ref_logits);
        m.reset_kv();
        std::vector<float> dec_last;
        for (uint32_t t = 0; t < T; ++t) {
            int32_t one = toks[t];
            auto d_or = m.forward({&one, 1}, t);
            CHECK(d_or.is_ok(), "minimax_m4 decode on " + dev->info().id);
            dec_last = *d_or;
        }
        const float pdiff = max_diff(*pref_or, dec_last);
        std::cout << "  [OK] MiniMax-M4 MSA2 (" << dev->info().id << "): oracle_diff=" << odiff
                  << " prefill_vs_dec=" << pdiff << "\n";
        CHECK(odiff < 5e-4f, "minimax_m4 oracle mismatch");
        CHECK(pdiff < 5e-4f, "minimax_m4 prefill_vs_dec mismatch");
    }
    fs::remove_all(dir);
    return true;
}

// ============================================================================

// ============================================================================

// ============================================================================
// 4a. MiniMax-M3.1-Flash E2E (multimodal minimax_m3_vl + text_config.model_type=minimax_m3_text,
//     first_k_dense=1 + moe_layer_freq=1, dense_intermediate_size=12 vs MoE intermediate_size=8,
//     hybrid layer_types=["full_attention", "minimax_m3_sparse"], nested sparse_attention_config
//     with index_topk->msa_topk_blocks derivation, Gemma (1+w) norm, SwiGLU-OAI,
//     and bundled model-dspark.safetensors sidecar exclusion!)
// ============================================================================
bool test_minimax_m31_flash_e2e(const std::vector<si::Device*>& devs) {
    const uint32_t V = 16, H = 16, nh = 2, nkv = 2, hd = 8, rdim = 4;
    const uint32_t dense_ff = 12, moe_ff = 8, sh_ff = 8, E = 4, K = 2;
    const uint32_t inh = 2, ihd = 4, bsz = 2, topk_b = 1, init_b = 1, loc_b = 1;
    const float eps = 1e-6f, alpha = 1.702f, lim = 7.0f;

    MiniStWriter stw;
    auto emb = det_vec(V * H, 601, 0.35f);
    auto out_norm = det_vec(H, 602, 0.15f);
    auto lm_head = det_vec(V * H, 603, 0.25f);
    stw.add_f32("model.embed_tokens.weight", {V, H}, emb);
    stw.add_f32("model.norm.weight", {H}, out_norm);
    stw.add_f32("lm_head.weight", {V, H}, lm_head);

    // Layer 0: full_attention + Dense SwiGLU-OAI (dense_intermediate_size=12)
    auto l0_an = det_vec(H, 610, 0.15f);
    auto l0_fn = det_vec(H, 611, 0.15f);
    auto l0_wq = det_vec(nh * hd * H, 612);
    auto l0_wk = det_vec(nkv * hd * H, 613);
    auto l0_wv = det_vec(nkv * hd * H, 614);
    auto l0_wo = det_vec(H * nh * hd, 615);
    auto l0_qn = det_vec(hd, 616, 0.1f); for (auto& v : l0_qn) v += 1.0f;
    auto l0_kn = det_vec(hd, 617, 0.1f); for (auto& v : l0_kn) v += 1.0f;
    auto l0_fg = det_vec(dense_ff * H, 618);
    auto l0_fu = det_vec(dense_ff * H, 619);
    auto l0_fd = det_vec(H * dense_ff, 620);

    stw.add_f32("model.layers.0.input_layernorm.weight", {H}, l0_an);
    stw.add_f32("model.layers.0.post_attention_layernorm.weight", {H}, l0_fn);
    stw.add_f32("model.layers.0.self_attn.q_proj.weight", {nh * hd, H}, l0_wq);
    stw.add_f32("model.layers.0.self_attn.k_proj.weight", {nkv * hd, H}, l0_wk);
    stw.add_f32("model.layers.0.self_attn.v_proj.weight", {nkv * hd, H}, l0_wv);
    stw.add_f32("model.layers.0.self_attn.o_proj.weight", {H, nh * hd}, l0_wo);
    stw.add_f32("model.layers.0.self_attn.q_norm.weight", {hd}, l0_qn);
    stw.add_f32("model.layers.0.self_attn.k_norm.weight", {hd}, l0_kn);
    stw.add_f32("model.layers.0.mlp.gate_proj.weight", {dense_ff, H}, l0_fg);
    stw.add_f32("model.layers.0.mlp.up_proj.weight", {dense_ff, H}, l0_fu);
    stw.add_f32("model.layers.0.mlp.down_proj.weight", {H, dense_ff}, l0_fd);

    // Layer 1: minimax_m3_sparse (MSA block-sparse GQA) + MoE SwiGLU-OAI (intermediate_size=8) + shared expert (8)
    auto l1_an = det_vec(H, 630, 0.15f);
    auto l1_fn = det_vec(H, 631, 0.15f);
    auto l1_wq = det_vec(nh * hd * H, 632);
    auto l1_wk = det_vec(nkv * hd * H, 633);
    auto l1_wv = det_vec(nkv * hd * H, 634);
    auto l1_wo = det_vec(H * nh * hd, 635);
    auto l1_qn = det_vec(hd, 636, 0.1f); for (auto& v : l1_qn) v += 1.0f;
    auto l1_kn = det_vec(hd, 637, 0.1f); for (auto& v : l1_kn) v += 1.0f;
    auto l1_iq = det_vec(inh * ihd * H, 638);
    auto l1_ik = det_vec(inh * ihd * H, 639);
    auto l1_rtr = det_vec(E * H, 640);
    auto l1_ebias = det_vec(E, 641, 0.1f);
    std::vector<std::vector<float>> eg(E), eu(E), ed(E);
    for (uint32_t e = 0; e < E; ++e) {
        eg[e] = det_vec(moe_ff * H, 650 + e * 3);
        eu[e] = det_vec(moe_ff * H, 651 + e * 3);
        ed[e] = det_vec(H * moe_ff, 652 + e * 3);
        const std::string ep = "model.layers.1.block_sparse_moe.experts." + std::to_string(e) + ".";
        stw.add_f32(ep + "w1.weight", {moe_ff, H}, eg[e]);
        stw.add_f32(ep + "w3.weight", {moe_ff, H}, eu[e]);
        stw.add_f32(ep + "w2.weight", {H, moe_ff}, ed[e]);
    }
    auto shg = det_vec(sh_ff * H, 670), shu = det_vec(sh_ff * H, 671), shd = det_vec(H * sh_ff, 672);

    stw.add_f32("model.layers.1.input_layernorm.weight", {H}, l1_an);
    stw.add_f32("model.layers.1.post_attention_layernorm.weight", {H}, l1_fn);
    stw.add_f32("model.layers.1.self_attn.q_proj.weight", {nh * hd, H}, l1_wq);
    stw.add_f32("model.layers.1.self_attn.k_proj.weight", {nkv * hd, H}, l1_wk);
    stw.add_f32("model.layers.1.self_attn.v_proj.weight", {nkv * hd, H}, l1_wv);
    stw.add_f32("model.layers.1.self_attn.o_proj.weight", {H, nh * hd}, l1_wo);
    stw.add_f32("model.layers.1.self_attn.q_norm.weight", {hd}, l1_qn);
    stw.add_f32("model.layers.1.self_attn.k_norm.weight", {hd}, l1_kn);
    stw.add_f32("model.layers.1.self_attn.indexer.q_proj.weight", {inh * ihd, H}, l1_iq);
    stw.add_f32("model.layers.1.self_attn.indexer.k_proj.weight", {inh * ihd, H}, l1_ik);
    stw.add_f32("model.layers.1.block_sparse_moe.gate.weight", {E, H}, l1_rtr);
    stw.add_f32("model.layers.1.block_sparse_moe.e_score_correction_bias", {E}, l1_ebias);
    stw.add_f32("model.layers.1.block_sparse_moe.shared_expert.w1.weight", {sh_ff, H}, shg);
    stw.add_f32("model.layers.1.block_sparse_moe.shared_expert.w3.weight", {sh_ff, H}, shu);
    stw.add_f32("model.layers.1.block_sparse_moe.shared_expert.w2.weight", {H, sh_ff}, shd);

    const std::string cfg_json = R"({
      "architectures": ["MiniMaxM3SparseForConditionalGeneration"],
      "model_type": "minimax_m3_vl",
      "text_config": {
        "model_type": "minimax_m3_text",
        "vocab_size": 16, "hidden_size": 16,
        "intermediate_size": 8, "dense_intermediate_size": 12, "shared_intermediate_size": 8,
        "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 8,
        "rotary_dim": 4, "partial_rotary_factor": 0.5, "rope_theta": 5000000.0, "rms_norm_eps": 1e-6,
        "use_gemma_norm": true, "use_qk_norm": true, "attention_output_gate": false,
        "hidden_act": "swigluoai", "swiglu_alpha": 1.702, "swiglu_limit": 7.0,
        "num_local_experts": 4, "num_experts_per_tok": 2, "n_shared_experts": 1,
        "first_k_dense": 1, "moe_layer_freq": 1,
        "scoring_func": "sigmoid", "use_routing_bias": true,
        "layer_types": ["full_attention", "minimax_m3_sparse"],
        "sparse_attention_config": {
          "index_block_size": 2, "index_topk": 2, "index_local_blocks": 1, "index_init_blocks": 1,
          "indexer_num_heads": 2, "indexer_head_dim": 4
        }
      }
    })";

    const fs::path dir = fs::temp_directory_path() / "si_test_minimax_m31_flash";
    fs::remove_all(dir);
    CHECK(stw.write(dir, cfg_json), "write minimax_m31_flash checkpoint");
    // Rename model.safetensors -> model-00001-of-00001.safetensors and drop a dummy model-dspark.safetensors
    // sidecar to verify the directory scanner excludes bundled DSpark speculative sidecars!
    fs::rename(dir / "model.safetensors", dir / "model-00001-of-00001.safetensors");
    {
        MiniStWriter dspark;
        dspark.add_f32("model.embed_tokens.weight", {V, H}, std::vector<float>(V * H, 99.0f));
        CHECK(dspark.write(dir / "_tmp_ds", "{}"), "write dspark tmp");
        fs::rename(dir / "_tmp_ds" / "model.safetensors", dir / "model-dspark.safetensors");
        fs::remove_all(dir / "_tmp_ds");
    }

    auto arch_or = si::load_model_archive(dir.string());
    CHECK(arch_or.is_ok(), "load minimax_m31_flash archive");
    const auto& cfg = (*arch_or)->config;
    CHECK(cfg.arch == "minimax_m3" && cfg.rms_norm_add_one && cfg.final_norm_add_one &&
          cfg.intermediate_size == dense_ff && cfg.moe_intermediate_size == moe_ff &&
          cfg.shared_expert_intermediate_size == sh_ff &&
          !cfg.layer_is_moe(0) && cfg.layer_is_moe(1) &&
          !cfg.layer_has_msa(0) && cfg.layer_has_msa(1) &&
          cfg.msa_block_size == 2 && cfg.msa_topk_blocks == 1 &&
          cfg.effective_ffn_act() == si::ModelConfig::FfnActKind::SwiGLUOAI,
          "minimax_m31_flash config fields");

    // Independent mathematical reference oracle for 8 tokens (4 blocks of 2)
    const std::vector<int32_t> toks = {1, 4, 7, 2, 5, 8, 3, 6};
    const uint32_t T = static_cast<uint32_t>(toks.size());
    std::vector<float> h(T * H);
    for (uint32_t t = 0; t < T; ++t) std::memcpy(h.data() + t * H, emb.data() + toks[t] * H, H * sizeof(float));
    const float ascale = 1.0f / std::sqrt(static_cast<float>(hd));

    // Layer 0: full causal GQA + Dense SwiGLU-OAI
    {
        auto xn = ref_rmsnorm(h, l0_an, T, H, eps, true);
        auto q = ref_rmsnorm(ref_linear(xn, l0_wq, T, nh * hd, H), l0_qn, T * nh, hd, eps, false);
        auto k = ref_rmsnorm(ref_linear(xn, l0_wk, T, nkv * hd, H), l0_kn, T * nkv, hd, eps, false);
        auto v = ref_linear(xn, l0_wv, T, nkv * hd, H);
        si::arch_apply_rope_yarn_f32(q.data(), T, nh, hd, rdim, 0, 5000000.0f, true, 1.0f, 0, 32.0f, 1.0f, 1.0f, 0.0f);
        si::arch_apply_rope_yarn_f32(k.data(), T, nkv, hd, rdim, 0, 5000000.0f, true, 1.0f, 0, 32.0f, 1.0f, 1.0f, 0.0f);
        std::vector<float> ao(T * nh * hd, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t hi = 0; hi < nh; ++hi) {
                std::vector<float> lg(t + 1);
                float mx = -1e30f;
                for (uint32_t p = 0; p <= t; ++p) {
                    float dp = 0.0f;
                    for (uint32_t d = 0; d < hd; ++d) dp += q[(t * nh + hi) * hd + d] * k[(p * nkv + hi) * hd + d];
                    lg[p] = dp * ascale;
                    mx = std::max(mx, lg[p]);
                }
                float es = 0.0f;
                for (uint32_t p = 0; p <= t; ++p) { lg[p] = std::exp(lg[p] - mx); es += lg[p]; }
                for (uint32_t p = 0; p <= t; ++p) {
                    const float pr = lg[p] / es;
                    for (uint32_t d = 0; d < hd; ++d) ao[(t * nh + hi) * hd + d] += pr * v[(p * nkv + hi) * hd + d];
                }
            }
        }
        auto po = ref_linear(ao, l0_wo, T, H, nh * hd);
        for (std::size_t i = 0; i < h.size(); ++i) h[i] += po[i];
        auto fn = ref_rmsnorm(h, l0_fn, T, H, eps, true);
        auto fo = ref_linear(ref_swigluoai(ref_linear(fn, l0_fg, T, dense_ff, H),
                                           ref_linear(fn, l0_fu, T, dense_ff, H), alpha, lim), l0_fd, T, H, dense_ff);
        for (std::size_t i = 0; i < h.size(); ++i) h[i] += fo[i];
    }
    // Layer 1: minimax_m3_sparse MSA + MoE SwiGLU-OAI + shared expert
    {
        auto xn = ref_rmsnorm(h, l1_an, T, H, eps, true);
        auto q = ref_rmsnorm(ref_linear(xn, l1_wq, T, nh * hd, H), l1_qn, T * nh, hd, eps, false);
        auto k = ref_rmsnorm(ref_linear(xn, l1_wk, T, nkv * hd, H), l1_kn, T * nkv, hd, eps, false);
        auto v = ref_linear(xn, l1_wv, T, nkv * hd, H);
        si::arch_apply_rope_yarn_f32(q.data(), T, nh, hd, rdim, 0, 5000000.0f, true, 1.0f, 0, 32.0f, 1.0f, 1.0f, 0.0f);
        si::arch_apply_rope_yarn_f32(k.data(), T, nkv, hd, rdim, 0, 5000000.0f, true, 1.0f, 0, 32.0f, 1.0f, 1.0f, 0.0f);
        auto qi = ref_linear(xn, l1_iq, T, inh * ihd, H);
        auto ki = ref_linear(xn, l1_ik, T, inh * ihd, H);
        std::vector<float> ao(T * nh * hd, 0.0f);
        std::vector<uint32_t> sel;
        for (uint32_t t = 0; t < T; ++t) {
            si::arch_msa_select_blocks_f32(qi.data() + t * inh * ihd, ki.data(), t, inh, ihd,
                                           bsz, topk_b, init_b, loc_b, sel);
            for (uint32_t hi = 0; hi < nh; ++hi) {
                std::vector<float> lg(sel.size());
                float mx = -1e30f;
                for (std::size_t si = 0; si < sel.size(); ++si) {
                    float dp = 0.0f;
                    for (uint32_t d = 0; d < hd; ++d) dp += q[(t * nh + hi) * hd + d] * k[(sel[si] * nkv + hi) * hd + d];
                    lg[si] = dp * ascale;
                    mx = std::max(mx, lg[si]);
                }
                float es = 0.0f;
                for (std::size_t si = 0; si < sel.size(); ++si) { lg[si] = std::exp(lg[si] - mx); es += lg[si]; }
                for (std::size_t si = 0; si < sel.size(); ++si) {
                    const float pr = lg[si] / es;
                    for (uint32_t d = 0; d < hd; ++d) ao[(t * nh + hi) * hd + d] += pr * v[(sel[si] * nkv + hi) * hd + d];
                }
            }
        }
        auto po = ref_linear(ao, l1_wo, T, H, nh * hd);
        for (std::size_t i = 0; i < h.size(); ++i) h[i] += po[i];
        auto fn = ref_rmsnorm(h, l1_fn, T, H, eps, true);
        auto rl = ref_linear(fn, l1_rtr, T, E, H);
        std::vector<uint32_t> tids(T * K); std::vector<float> tw(T * K);
        si::arch_select_moe_topk(rl.data(), T, E, K, cfg, l1_ebias.data(), nullptr, 0, tids.data(), tw.data());
        std::vector<float> fo(T * H, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<float> xt(fn.begin() + t * H, fn.begin() + (t + 1) * H);
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t eid = tids[t * K + k];
                auto ea = ref_swigluoai(ref_linear(xt, eg[eid], 1, moe_ff, H), ref_linear(xt, eu[eid], 1, moe_ff, H), alpha, lim);
                auto ed_o = ref_linear(ea, ed[eid], 1, H, moe_ff);
                for (uint32_t d = 0; d < H; ++d) fo[t * H + d] += tw[t * K + k] * ed_o[d];
            }
        }
        auto sha = ref_swigluoai(ref_linear(fn, shg, T, sh_ff, H), ref_linear(fn, shu, T, sh_ff, H), alpha, lim);
        auto sho = ref_linear(sha, shd, T, H, sh_ff);
        for (std::size_t i = 0; i < h.size(); ++i) h[i] += fo[i] + sho[i];
    }
    std::vector<float> last_h(h.begin() + (T - 1) * H, h.end());
    auto ref_logits = ref_linear(ref_rmsnorm(last_h, out_norm, 1, H, eps, true), lm_head, 1, V, H);

    for (si::Device* dev : devs) {
        auto plan = single_dev_plan(cfg, dev);
        auto m_or = si::TransformerModel::load(**arch_or, plan, 32, si::KVDType::F32);
        CHECK(m_or.is_ok(), "load minimax_m31_flash on " + dev->info().id + ": " + m_or.status().message());
        auto& m = **m_or;
        auto pref_or = m.forward(toks, 0);
        CHECK(pref_or.is_ok(), "minimax_m31_flash prefill on " + dev->info().id);
        const float odiff = max_diff(*pref_or, ref_logits);
        m.reset_kv();
        std::vector<float> dec_last;
        for (uint32_t t = 0; t < T; ++t) {
            int32_t one = toks[t];
            auto d_or = m.forward({&one, 1}, t);
            CHECK(d_or.is_ok(), "minimax_m31_flash decode on " + dev->info().id);
            dec_last = *d_or;
        }
        const float pdiff = max_diff(*pref_or, dec_last);
        std::cout << "  [OK] MiniMax-M3.1-Flash (" << dev->info().id << "): oracle_diff=" << odiff
                  << " prefill_vs_dec=" << pdiff << "\n";
        CHECK(odiff < 5e-4f, "minimax_m31_flash oracle mismatch");
        CHECK(pdiff < 5e-4f, "minimax_m31_flash prefill_vs_dec mismatch");
    }
    fs::remove_all(dir);
    return true;
}

// 4b. GLM-5.3-Flash (glm5_next) E2E: Hybrid KDA + DSA/MLA + cross-layer
//     IndexShare + Single-Pass mHC (Sinkhorn-Knopp)
// ============================================================================
bool test_glm53_flash_e2e(const std::vector<si::Device*>& devs) {
    const uint32_t V = 16, H = 16, HC = 2, S = HC * H, nh = 2, hd = 8, nope = 4, rope = 4, vd = 4;
    const uint32_t qlr = 6, kvlr = 4, inh = 2, ihd = 4, FF = 10;
    const uint32_t nk = 2, nv = 2, hk = 4, hv = 4, cw = 4, frank = 4;

    MiniStWriter stw;
    auto emb = det_vec(V * H, 501, 0.35f);
    auto out_norm = det_vec(H, 502, 0.1f); for (auto& v : out_norm) v += 1.0f;
    auto lm_head = det_vec(V * H, 503, 0.25f);
    stw.add_f32("model.embed_tokens.weight", {V, H}, emb);
    stw.add_f32("model.norm.weight", {H}, out_norm);
    stw.add_f32("lm_head.weight", {V, H}, lm_head);

    auto add_mhc = [&](const std::string& pfx, uint32_t sd) {
        auto rms = det_vec(S, sd++, 0.1f); for (auto& v : rms) v += 1.0f;
        stw.add_f32(pfx + ".rms.weight", {S}, rms);
        stw.add_f32(pfx + ".phi_pre.weight", {HC, S}, det_vec(HC * S, sd++));
        stw.add_f32(pfx + ".phi_post.weight", {HC, S}, det_vec(HC * S, sd++));
        stw.add_f32(pfx + ".phi_res.weight", {HC * HC, S}, det_vec(HC * HC * S, sd++));
        stw.add_f32(pfx + ".b_pre", {HC}, det_vec(HC, sd++, 0.1f));
        stw.add_f32(pfx + ".b_post", {HC}, det_vec(HC, sd++, 0.1f));
        stw.add_f32(pfx + ".b_res", {HC * HC}, det_vec(HC * HC, sd++, 0.2f));
        stw.add_f32(pfx + ".alpha_pre", {1}, {0.05f});
        stw.add_f32(pfx + ".alpha_post", {1}, {0.05f});
        stw.add_f32(pfx + ".alpha_res", {1}, {0.05f});
    };

    // Layer 0: KDA + mHC + Dense FFN
    {
        const std::string p = "model.layers.0.";
        uint32_t sd = 510;
        add_mhc(p + "mhc_attn", sd); sd += 10;
        add_mhc(p + "mhc_ffn", sd);  sd += 10;
        auto an = det_vec(H, sd++, 0.1f); for (auto& v : an) v += 1.0f;
        auto fn = det_vec(H, sd++, 0.1f); for (auto& v : fn) v += 1.0f;
        stw.add_f32(p + "input_layernorm.weight", {H}, an);
        stw.add_f32(p + "post_attention_layernorm.weight", {H}, fn);
        stw.add_f32(p + "linear_attn.q_proj.weight", {nk * hk, H}, det_vec(nk * hk * H, sd++));
        stw.add_f32(p + "linear_attn.k_proj.weight", {nk * hk, H}, det_vec(nk * hk * H, sd++));
        stw.add_f32(p + "linear_attn.v_proj.weight", {nv * hv, H}, det_vec(nv * hv * H, sd++));
        stw.add_f32(p + "linear_attn.f_a_proj.weight", {frank, H}, det_vec(frank * H, sd++));
        stw.add_f32(p + "linear_attn.f_b_proj.weight", {nv * hk, frank}, det_vec(nv * hk * frank, sd++));
        stw.add_f32(p + "linear_attn.b_proj.weight", {nv, H}, det_vec(nv * H, sd++));
        stw.add_f32(p + "linear_attn.o_proj.weight", {H, nv * hv}, det_vec(H * nv * hv, sd++));
        stw.add_f32(p + "linear_attn.q_conv1d.weight", {nk * hk, 1, cw}, det_vec(nk * hk * cw, sd++));
        stw.add_f32(p + "linear_attn.k_conv1d.weight", {nk * hk, 1, cw}, det_vec(nk * hk * cw, sd++));
        stw.add_f32(p + "linear_attn.v_conv1d.weight", {nv * hv, 1, cw}, det_vec(nv * hv * cw, sd++));
        stw.add_f32(p + "linear_attn.A_log", {nv}, det_vec(nv, sd++, 0.2f));
        stw.add_f32(p + "linear_attn.dt_bias", {nv * hk}, det_vec(nv * hk, sd++, 0.1f));
        auto on = det_vec(hv, sd++, 0.1f); for (auto& v : on) v += 1.0f;
        stw.add_f32(p + "linear_attn.o_norm.weight", {hv}, on);
        stw.add_f32(p + "mlp.gate_proj.weight", {FF, H}, det_vec(FF * H, sd++));
        stw.add_f32(p + "mlp.up_proj.weight", {FF, H}, det_vec(FF * H, sd++));
        stw.add_f32(p + "mlp.down_proj.weight", {H, FF}, det_vec(H * FF, sd++));
    }
    // Layer 1 (DSA source) & Layer 2 (IndexShare consumer of Layer 1)
    for (uint32_t l = 1; l <= 2; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        uint32_t sd = 560 + l * 40;
        add_mhc(p + "mhc_attn", sd); sd += 10;
        add_mhc(p + "mhc_ffn", sd);  sd += 10;
        auto an = det_vec(H, sd++, 0.1f); for (auto& v : an) v += 1.0f;
        auto fn = det_vec(H, sd++, 0.1f); for (auto& v : fn) v += 1.0f;
        auto qan = det_vec(qlr, sd++, 0.1f); for (auto& v : qan) v += 1.0f;
        auto kvan = det_vec(kvlr, sd++, 0.1f); for (auto& v : kvan) v += 1.0f;
        stw.add_f32(p + "input_layernorm.weight", {H}, an);
        stw.add_f32(p + "post_attention_layernorm.weight", {H}, fn);
        stw.add_f32(p + "self_attn.q_a_proj.weight", {qlr, H}, det_vec(qlr * H, sd++));
        stw.add_f32(p + "self_attn.q_a_layernorm.weight", {qlr}, qan);
        stw.add_f32(p + "self_attn.q_b_proj.weight", {nh * hd, qlr}, det_vec(nh * hd * qlr, sd++));
        stw.add_f32(p + "self_attn.kv_a_proj_with_mqa.weight", {kvlr + rope, H}, det_vec((kvlr + rope) * H, sd++));
        stw.add_f32(p + "self_attn.kv_a_layernorm.weight", {kvlr}, kvan);
        stw.add_f32(p + "self_attn.kv_b_proj.weight", {nh * (nope + vd), kvlr}, det_vec(nh * (nope + vd) * kvlr, sd++));
        stw.add_f32(p + "self_attn.o_proj.weight", {H, nh * vd}, det_vec(H * nh * vd, sd++));
        if (l == 1) {
            stw.add_f32(p + "self_attn.indexer.wq_b.weight", {inh * ihd, qlr}, det_vec(inh * ihd * qlr, sd++));
            stw.add_f32(p + "self_attn.indexer.wk.weight", {ihd, H}, det_vec(ihd * H, sd++));
            stw.add_f32(p + "self_attn.indexer.weights_proj.weight", {inh, H}, det_vec(inh * H, sd++));
            auto ikn = det_vec(ihd, sd++, 0.1f); for (auto& v : ikn) v += 1.0f;
            stw.add_f32(p + "self_attn.indexer.k_norm.weight", {ihd}, ikn);
        }
        stw.add_f32(p + "mlp.gate_proj.weight", {FF, H}, det_vec(FF * H, sd++));
        stw.add_f32(p + "mlp.up_proj.weight", {FF, H}, det_vec(FF * H, sd++));
        stw.add_f32(p + "mlp.down_proj.weight", {H, FF}, det_vec(H * FF, sd++));
    }

    const std::string cfg_json = R"({
      "model_type": "glm5_next",
      "vocab_size": 16, "hidden_size": 16, "intermediate_size": 10,
      "num_hidden_layers": 3, "num_attention_heads": 2, "num_key_value_heads": 2,
      "head_dim": 8, "qk_nope_head_dim": 4, "qk_rope_head_dim": 4, "v_head_dim": 4,
      "q_lora_rank": 6, "kv_lora_rank": 4, "hc_mult": 2,
      "linear_conv_kernel_dim": 4, "linear_num_key_heads": 2, "linear_num_value_heads": 2,
      "linear_key_head_dim": 4, "linear_value_head_dim": 4,
      "layer_types": ["kda", "indexed_attention", "indexed_attention"],
      "index_source_layers": [1], "index_n_heads": 2, "index_head_dim": 4, "index_topk": 2,
      "rms_norm_eps": 1e-6, "rope_theta": 10000.0
    })";

    const fs::path dir = fs::temp_directory_path() / "si_test_glm53_flash_e2e";
    CHECK(stw.write(dir, cfg_json), "write glm53_flash checkpoint");
    auto arch_or = si::load_model_archive(dir.string());
    CHECK(arch_or.is_ok(), "load glm53_flash archive");
    const auto& cfg = (*arch_or)->config;
    CHECK(cfg.arch == "glm5_next" && cfg.is_mhc() && cfg.layer_index_src(2) == 1, "glm53_flash config");

    const std::vector<int32_t> toks = {2, 6, 1, 8, 4};
    std::vector<float> cpu_ref;
    for (si::Device* dev : devs) {
        auto plan = single_dev_plan(cfg, dev);
        auto m_or = si::TransformerModel::load(**arch_or, plan, 32, si::KVDType::F32);
        CHECK(m_or.is_ok(), "load glm53_flash on " + dev->info().id + ": " + m_or.status().message());
        auto& m = **m_or;
        auto pref_or = m.forward(toks, 0);
        CHECK(pref_or.is_ok(), "glm53_flash prefill on " + dev->info().id);
        if (cpu_ref.empty()) cpu_ref = *pref_or;
        const float xdev = max_diff(*pref_or, cpu_ref);
        m.reset_kv();
        std::vector<float> dec_last;
        for (uint32_t t = 0; t < toks.size(); ++t) {
            int32_t one = toks[t];
            auto d_or = m.forward({&one, 1}, t);
            CHECK(d_or.is_ok(), "glm53_flash decode on " + dev->info().id);
            dec_last = *d_or;
        }
        const float pdiff = max_diff(*pref_or, dec_last);
        std::cout << "  [OK] GLM-5.3-Flash (" << dev->info().id << "): cpu_parity=" << xdev
                  << " prefill_vs_dec=" << pdiff << "\n";
        CHECK(xdev < 5e-4f, "glm53_flash cross-device parity mismatch");
        CHECK(pdiff < 5e-4f, "glm53_flash prefill_vs_dec mismatch");
    }
    fs::remove_all(dir);
    return true;
}

// 5. Parallel MXFP8 weight_scale_inv (UE8M0) + GLM-5.3-Flash config + Chat Templates
// ============================================================================
bool test_mxfp8_and_templates() {
    const uint32_t R = 512, C = 512;
    std::vector<uint8_t> w_e4m3(R * C), sc_e8m0(R * (C / 32));
    for (std::size_t i = 0; i < w_e4m3.size(); ++i) w_e4m3[i] = static_cast<uint8_t>((i * 37u + 11u) & 0x7Eu);
    for (std::size_t i = 0; i < sc_e8m0.size(); ++i) sc_e8m0[i] = static_cast<uint8_t>(125u + (i & 3u));

    MiniStWriter stw;
    stw.add_raw("model.layers.0.mlp.gate_proj.weight", "F8_E4M3", {R, C}, w_e4m3);
    stw.add_raw("model.layers.0.mlp.gate_proj.weight_scale_inv", "UE8M0", {R, C / 32}, sc_e8m0);
    const std::string cfg_json = R"({
      "model_type": "glm5_next",
      "vocab_size": 32, "hidden_size": 512, "intermediate_size": 512,
      "num_hidden_layers": 2, "num_attention_heads": 8, "num_key_value_heads": 8, "head_dim": 64,
      "hc_mult": 4, "layer_types": ["kda", "indexed_attention"], "index_source_layers": [1],
      "index_n_heads": 4, "index_head_dim": 32, "index_topk": 128
    })";
    const fs::path dir = fs::temp_directory_path() / "si_test_glm53_mxfp8";
    CHECK(stw.write(dir, cfg_json), "write glm5_next mxfp8 checkpoint");
    auto arch_or = si::load_model_archive(dir.string());
    CHECK(arch_or.is_ok(), "load glm5_next mxfp8");
    CHECK((*arch_or)->config.arch == "glm5_next" && (*arch_or)->config.is_mhc() &&
          (*arch_or)->config.gdn_channel_wise_decay && (*arch_or)->config.is_gdn_layer(0) && !(*arch_or)->config.is_gdn_layer(1),
          "glm5_next config");
    const auto* wt = (*arch_or)->find_tensor("model.layers.0.mlp.gate_proj.weight");
    CHECK(wt != nullptr && wt->dtype == si::DType::MXFP8, "native MXFP8 from weight_scale_inv UE8M0");
    const std::size_t rb = C + (C / 32);
    const auto* p = static_cast<const uint8_t*>(wt->data);
    for (uint32_t r = 0; r < R; ++r) {
        CHECK(std::memcmp(p + r * rb, w_e4m3.data() + r * C, C) == 0, "mxfp8 codes bit-exact");
        CHECK(std::memcmp(p + r * rb + C, sc_e8m0.data() + r * (C / 32), C / 32) == 0, "mxfp8 scales bit-exact");
    }
    fs::remove_all(dir);

    // Chat templates
    const std::vector<si::ChatMessage> msgs = {{"user", "hi"}};
    auto ck = si::ChatTemplateRenderer::render("", "kimi_k3", msgs, true, "", "");
    CHECK(ck.prompt.find("<|im_user|>") != std::string::npos && ck.prompt.find("<|im_assistant|>") != std::string::npos, "kimi_k3 template");
    auto cg1 = si::ChatTemplateRenderer::render("", "glm5_next", msgs, true, "", "");
    auto cg2 = si::ChatTemplateRenderer::render("", "glm_loop", msgs, true, "", "");
    CHECK(cg1.prompt.find("<|user|>") != std::string::npos && cg2.prompt.find("<|assistant|>") != std::string::npos, "glm5_next/glm_loop templates");
    auto cds = si::ChatTemplateRenderer::render("", "deepseek_v41", msgs, true, "", "");
    CHECK(cds.prompt.find("User") != std::string::npos && cds.prompt.find("Assistant") != std::string::npos, "deepseek_v41 template");
    auto cm3 = si::ChatTemplateRenderer::render("", "minimax_m3", msgs, true, "", "");
    auto cm4 = si::ChatTemplateRenderer::render("", "minimax_m4", msgs, true, "", "");
    CHECK(cm3.starts_in_thinking && cm3.prompt.find("<think>") != std::string::npos && cm4.starts_in_thinking, "minimax_m3/m4 templates");

    // GLM-5.3 periodic index_topk_freq=2 IndexShare + mixed MXFP8/NVFP4 QAT check
    {
        MiniStWriter qstw;
        std::vector<uint8_t> mx_w(64 * 64, 0x38u), mx_s(64 * 2, 127u);
        std::vector<uint8_t> nv_w(64 * 32, 0x22u), nv_s(64 * 4, 0x38u);
        std::vector<float> nv_gs(1, 1.0f);
        qstw.add_raw("model.layers.0.mlp.gate_proj.weight", "F8_E4M3", {64, 64}, mx_w);
        qstw.add_raw("model.layers.0.mlp.gate_proj.weight_scale_inv", "UE8M0", {64, 2}, mx_s);
        qstw.add_raw("model.layers.1.mlp.experts.0.gate_proj.weight_packed", "U8", {64, 32}, nv_w);
        qstw.add_raw("model.layers.1.mlp.experts.0.gate_proj.weight_scale", "F8_E4M3", {64, 4}, nv_s);
        qstw.add_f32("model.layers.1.mlp.experts.0.gate_proj.weight_global_scale", {1}, nv_gs);
        const std::string g53_json = R"({
          "model_type": "glm_moe_dsa",
          "vocab_size": 32, "hidden_size": 64, "intermediate_size": 64,
          "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 4, "head_dim": 16,
          "index_n_heads": 2, "index_head_dim": 8, "index_topk": 16, "index_topk_freq": 2
        })";
        const fs::path gdir = fs::temp_directory_path() / "si_test_glm53_freq_qat";
        CHECK(qstw.write(gdir, g53_json), "write glm53_freq_qat");
        auto ga_or = si::load_model_archive(gdir.string());
        CHECK(ga_or.is_ok(), "load glm53_freq_qat");
        const auto& gc = (*ga_or)->config;
        CHECK(gc.layer_index_src(0) == 0 && gc.layer_index_src(1) == 0 &&
              gc.layer_index_src(2) == 2 && gc.layer_index_src(3) == 2, "glm5.3 index_topk_freq=2");
        const auto* wmx = (*ga_or)->find_tensor("model.layers.0.mlp.gate_proj.weight");
        const auto* wnv = (*ga_or)->find_tensor("model.layers.1.mlp.experts.0.gate_proj.weight");
        CHECK(wmx && wmx->dtype == si::DType::MXFP8, "mixed QAT dense MXFP8");
        CHECK(wnv && wnv->dtype == si::DType::NVFP4, "mixed QAT expert NVFP4");
        fs::remove_all(gdir);
    }

    std::cout << "  [OK] GLM-5.3/5.3-Flash index_topk_freq + parallel MXFP8 UE8M0 + mixed MXFP8/NVFP4 QAT + 2026 chat templates\n";
    return true;
}

} // namespace

int main() {
    si::DeviceRegistry reg;
    si::EngineConfig ecfg{};
    ecfg.probe.run_bandwidth_probe = false;
    ecfg.probe.run_compute_probe = false;
    if (!reg.discover(ecfg)) return 1;
    std::vector<si::Device*> devs;
    if (auto* d = reg.find_device("cpu:0")) devs.push_back(d);
    if (auto* d = reg.find_device("vulkan:0")) devs.push_back(d);
    if (auto* d = reg.find_device("cuda:0")) devs.push_back(d);
    if (auto* d = reg.find_device("hip:0")) devs.push_back(d);

    std::cout << "Running Frontier 2026 Model Tests on " << devs.size() << " device(s):";
    for (auto* d : devs) std::cout << " " << d->info().id;
    std::cout << "\n";

    bool ok = true;
    ok = test_kimi_k3_e2e(devs) && ok;
    ok = test_glm53_flash_e2e(devs) && ok;
    ok = test_glm54_loop_e2e(devs) && ok;
    ok = test_deepseek_v41_e2e(devs) && ok;
    ok = test_minimax_m31_flash_e2e(devs) && ok;
    ok = test_minimax_m3_m4_e2e(devs) && ok;
    ok = test_mxfp8_and_templates() && ok;

    if (!ok || g_failures > 0) {
        std::cerr << "FAILED with " << g_failures << " error(s).\n";
        return 1;
    }
    std::cout << "ALL FRONTIER 2026 MODEL & FORMAT TESTS PASSED!\n";
    return 0;
}
