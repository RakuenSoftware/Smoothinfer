#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "arch/transformer.h"
#include "hal/registry.h"
#include "model/gguf.h"
#include "plan/planner.h"
#include "runtime/gdn.h"
#include "runtime/qwen4_ple.h"

namespace {

int g_fails = 0;
#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
            ++g_fails;                                                        \
        }                                                                     \
    } while (0)

// Minimal GGUF v3 writer for synthetic Qwen4Exp end-to-end architecture tests.
struct MiniGgufWriter {
    struct Kv {
        std::string key;
        uint32_t type = 0;
        std::vector<uint8_t> payload;
    };
    struct TensorRec {
        std::string name;
        std::vector<uint64_t> ggml_dims;  // innermost-first!
        std::vector<float> data;
    };
    std::vector<Kv> kvs;
    std::vector<TensorRec> tensors;

    static void append_u32(std::vector<uint8_t>& b, uint32_t v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        b.insert(b.end(), p, p + 4);
    }
    static void append_u64(std::vector<uint8_t>& b, uint64_t v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        b.insert(b.end(), p, p + 8);
    }
    static void append_i64(std::vector<uint8_t>& b, int64_t v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        b.insert(b.end(), p, p + 8);
    }
    static void append_f32(std::vector<uint8_t>& b, float v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        b.insert(b.end(), p, p + 4);
    }
    static void append_str(std::vector<uint8_t>& b, const std::string& s) {
        append_u64(b, s.size());
        b.insert(b.end(), s.begin(), s.end());
    }

    void add_str(const std::string& k, const std::string& v) {
        Kv kv{k, 8u, {}};
        append_str(kv.payload, v);
        kvs.push_back(std::move(kv));
    }
    void add_u32(const std::string& k, uint32_t v) {
        Kv kv{k, 4u, {}};
        append_u32(kv.payload, v);
        kvs.push_back(std::move(kv));
    }
    void add_f32(const std::string& k, float v) {
        Kv kv{k, 6u, {}};
        append_f32(kv.payload, v);
        kvs.push_back(std::move(kv));
    }
    void add_i64_arr(const std::string& k, const std::vector<int64_t>& arr) {
        Kv kv{k, 9u, {}};
        append_u32(kv.payload, 11u);  // Int64
        append_u64(kv.payload, arr.size());
        for (int64_t v : arr) append_i64(kv.payload, v);
        kvs.push_back(std::move(kv));
    }
    void add_bool_arr(const std::string& k, const std::vector<bool>& arr) {
        Kv kv{k, 9u, {}};
        append_u32(kv.payload, 7u);  // Bool
        append_u64(kv.payload, arr.size());
        for (bool v : arr) kv.payload.push_back(v ? 1u : 0u);
        kvs.push_back(std::move(kv));
    }
    void add_tensor(const std::string& name, const std::vector<uint64_t>& ggml_dims,
                    float seed_scale = 0.05f, float bias = 0.0f) {
        uint64_t numel = 1;
        for (uint64_t d : ggml_dims) numel *= d;
        std::vector<float> data(numel);
        for (uint64_t i = 0; i < numel; ++i) {
            data[i] = bias + seed_scale * std::sin(static_cast<float>((i + 1) * 0.37f + name.size()));
        }
        tensors.push_back(TensorRec{name, ggml_dims, std::move(data)});
    }
    void add_tensor_vals(const std::string& name, const std::vector<uint64_t>& ggml_dims,
                         std::vector<float> vals) {
        tensors.push_back(TensorRec{name, ggml_dims, std::move(vals)});
    }

    bool write(const std::string& path) const {
        std::vector<uint8_t> hdr;
        hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
        append_u32(hdr, 3u);
        append_u64(hdr, tensors.size());
        append_u64(hdr, kvs.size());
        for (const auto& kv : kvs) {
            append_str(hdr, kv.key);
            append_u32(hdr, kv.type);
            hdr.insert(hdr.end(), kv.payload.begin(), kv.payload.end());
        }
        uint64_t off = 0;
        for (const auto& t : tensors) {
            append_str(hdr, t.name);
            append_u32(hdr, static_cast<uint32_t>(t.ggml_dims.size()));
            for (uint64_t d : t.ggml_dims) append_u64(hdr, d);
            append_u32(hdr, 0u);  // F32
            append_u64(hdr, off);
            const uint64_t sz = t.data.size() * sizeof(float);
            off += ((sz + 31u) / 32u) * 32u;
        }
        while ((hdr.size() % 32u) != 0u) hdr.push_back(0u);

        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        f.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
        std::vector<uint8_t> pad(32, 0);
        for (const auto& t : tensors) {
            const std::size_t sz = t.data.size() * sizeof(float);
            f.write(reinterpret_cast<const char*>(t.data.data()), static_cast<std::streamsize>(sz));
            const std::size_t rem = ((sz + 31u) / 32u) * 32u - sz;
            if (rem > 0) f.write(reinterpret_cast<const char*>(pad.data()), static_cast<std::streamsize>(rem));
        }
        return f.good();
    }
};

void test_ple_hash_and_conv() {
    si::ModelConfig cfg{};
    cfg.hidden_size = 8;
    cfg.hc_count = 4;
    cfg.ple_ngram_size = 3;
    cfg.ple_heads_per_ngram = 2;  // 4 total heads (2x 2-gram, 2x 3-gram)
    cfg.ple_conv_kernel = 4;
    cfg.ple_embed_dim = 4;
    cfg.ple_eos_token_id = 99;

    si::PleState st{};
    st.init(cfg);
    CHECK(st.heads == 4 && st.hist_len() == 9 && st.embed_dim() == 16, "PLE state geometry");

    // 40-row F32 table where row r has values [r, r+0.1, r+0.2, r+0.3]
    std::vector<float> table_data(40 * 4);
    for (int r = 0; r < 40; ++r) {
        for (int d = 0; d < 4; ++d) table_data[r * 4 + d] = static_cast<float>(r) + 0.1f * d;
    }
    si::PleTableView tv{table_data.data(), si::DType::F32, 40, 4, 4 * sizeof(float)};
    const std::vector<int64_t> mults = {13, 29, 47};
    const std::vector<int64_t> vszs  = {7, 11, 7, 11};
    const std::vector<int64_t> offs  = {0, 7, 18, 25};

    // Prefill 3 tokens [5, 99 (EOS), 12] in one shot vs 1-by-1 decode must produce identical embeddings!
    const std::vector<int32_t> toks = {5, 99, 12};
    std::vector<float> emb_batch(3 * 16, 0.0f);
    si::ple_hash_and_gather_f32(st, tv, toks, mults, vszs, offs, emb_batch.data());

    si::PleState st2{};
    st2.init(cfg);
    std::vector<float> emb_step(3 * 16, 0.0f);
    for (int t = 0; t < 3; ++t) {
        int32_t one[1] = {toks[t]};
        si::ple_hash_and_gather_f32(st2, tv, one, mults, vszs, offs, emb_step.data() + t * 16);
    }
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < emb_batch.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(emb_batch[i] - emb_step[i]));
    }
    CHECK(max_diff < 1e-6f, "PLE batch vs step-by-step hash+gather parity (incl. EOS reset)");

    // Verify PLE gate + dilated conv1d batch vs step-by-step parity!
    const uint32_t hn = 4 * 8;
    std::vector<float> kp(3 * hn), vp(3 * 8), wk(hn, 1.0f), wq(hn, 1.0f), wc(hn, 1.0f), wconv(hn * 4, 0.25f);
    for (std::size_t i = 0; i < kp.size(); ++i) kp[i] = std::sin(0.13f * static_cast<float>(i + 1));
    for (std::size_t i = 0; i < vp.size(); ++i) vp[i] = std::cos(0.21f * static_cast<float>(i + 1));

    std::vector<float> h_batch(3 * hn, 0.5f), h_step(3 * hn, 0.5f);
    st.reset();
    si::ple_gate_conv_add_f32(st, 3, kp.data(), vp.data(), wk.data(), wq.data(), wc.data(),
                              wconv.data(), 1e-6f, false, h_batch.data());
    st2.reset();
    for (uint32_t t = 0; t < 3; ++t) {
        si::ple_gate_conv_add_f32(st2, 1, kp.data() + t * hn, vp.data() + t * 8,
                                  wk.data(), wq.data(), wc.data(), wconv.data(),
                                  1e-6f, false, h_step.data() + t * hn);
    }
    float conv_diff = 0.0f;
    for (std::size_t i = 0; i < h_batch.size(); ++i) {
        conv_diff = std::max(conv_diff, std::fabs(h_batch[i] - h_step[i]));
    }
    CHECK(conv_diff < 1e-5f, "PLE gate + dilated conv1d batch vs step-by-step parity");
}

void test_gdn_qwen4_sigmoid_and_neg_exp() {
    // Verify GDN sigmoid gate + a_is_neg_exp matches sequential vs chunked WY!
    const uint32_t nk = 2, nv = 4, hk = 8, hv = 8, conv_d = 2 * nk * hk + nv * hv, T = 20;
    si::GdnLayerState s_seq, s_chk;
    s_seq.init(conv_d, 4, nk, nv, hk, hv);
    s_chk.init(conv_d, 4, nk, nv, hk, hv);

    std::vector<float> qkv(T * conv_d), cw(conv_d * 4, 0.1f), alpha(T * nv), beta(T * nv);
    std::vector<float> ssm_a(nv, -0.7f), dt_b(nv, 0.2f), z(T * nv * hv), nw(hv, 1.0f);
    for (std::size_t i = 0; i < qkv.size(); ++i) qkv[i] = 0.2f * std::sin(0.11f * static_cast<float>(i));
    for (std::size_t i = 0; i < alpha.size(); ++i) alpha[i] = 0.1f * std::cos(0.3f * static_cast<float>(i));
    for (std::size_t i = 0; i < beta.size(); ++i) beta[i] = 0.15f * std::sin(0.5f * static_cast<float>(i));
    for (std::size_t i = 0; i < z.size(); ++i) z[i] = 0.3f * std::sin(0.17f * static_cast<float>(i));

    si::GdnStepInputs in{};
    in.seq_len = T;
    in.qkv = qkv.data();
    in.conv_weight = cw.data();
    in.alpha = alpha.data();
    in.a_log = ssm_a.data();
    in.dt_bias = dt_b.data();
    in.a_is_neg_exp = true;
    in.beta_in = beta.data();
    in.z_gate = z.data();
    in.norm_weight = nw.data();
    in.norm_eps = 1e-6f;
    in.sigmoid_gate = true;

    std::vector<float> out_seq(T * nv * hv), out_chk(T * nv * hv);
    si::gdn_step_sequential_f32(s_seq, in, out_seq.data());
    si::gdn_prefill_chunked_f32(s_chk, in, out_chk.data(), 8);

    float max_diff = 0.0f;
    for (std::size_t i = 0; i < out_seq.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(out_seq[i] - out_chk[i]));
    }
    CHECK(max_diff < 1e-4f, "GDN Qwen4 sigmoid_gate + a_is_neg_exp sequential vs WY parity");
}

void test_synthetic_qwen4exp_end_to_end() {
    // 2 trunk layers (layer 0 = GDN + PLE, layer 1 = QSA Gated Full Attention + Partial RoPE)
    // + 1 trailing MTP block (excluded from trunk via nextn_predict_layers = 1)
    // HC = 4, H = 32, low_rank = 16, head_dim = 16, rope_dim = 8, n_heads = 2, n_kv_heads = 1
    // MoE: 4 experts, top_k = 2, ff = 16, shared_ff = 16
    const uint32_t H = 32, HC = 4, HN = HC * H, LR = 16, V = 64;
    const uint32_t n_heads = 2, n_kv = 1, hd = 16, rdim = 8;
    const uint32_t E = 4, K_top = 2, FF = 16, SFF = 16;
    const uint32_t nk = 2, nv = 4, hk = 8, hv = 8, conv_d = 2 * nk * hk + nv * hv, v_dim = nv * hv;
    const uint32_t ple_ng = 3, ple_hpn = 2, ple_heads = 4, ple_ed = 8, ple_in = ple_heads * ple_ed;

    MiniGgufWriter w;
    w.add_str("general.architecture", "qwen4exp");
    w.add_str("general.name", "Mini-Qwen4Exp");
    w.add_u32("qwen4exp.block_count", 3);
    w.add_u32("qwen4exp.nextn_predict_layers", 1);
    w.add_u32("qwen4exp.context_length", 128);
    w.add_u32("qwen4exp.embedding_length", H);
    w.add_u32("qwen4exp.attention.head_count", n_heads);
    w.add_u32("qwen4exp.attention.head_count_kv", n_kv);
    w.add_u32("qwen4exp.attention.key_length", hd);
    w.add_u32("qwen4exp.attention.value_length", hd);
    w.add_u32("qwen4exp.rope.dimension_count", rdim);
    w.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
    w.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    w.add_u32("qwen4exp.hyper_connection.count", HC);
    w.add_u32("qwen4exp.hyper_connection.low_rank", LR);
    w.add_u32("qwen4exp.expert_count", E);
    w.add_u32("qwen4exp.expert_used_count", K_top);
    w.add_u32("qwen4exp.expert_feed_forward_length", FF);
    w.add_u32("qwen4exp.expert_shared_feed_forward_length", SFF);
    w.add_u32("qwen4exp.ssm.conv_kernel", 4);
    w.add_u32("qwen4exp.ssm.state_size", hk);
    w.add_u32("qwen4exp.ssm.group_count", nk);
    w.add_u32("qwen4exp.ssm.time_step_rank", nv);
    w.add_u32("qwen4exp.ssm.inner_size", v_dim);
    w.add_bool_arr("qwen4exp.attention.recurrent_layers", {true, false, false});
    w.add_i64_arr("qwen4exp.ple.layers", {0});
    w.add_u32("qwen4exp.ple.ngram_size", ple_ng);
    w.add_u32("qwen4exp.ple.heads_per_ngram", ple_hpn);
    w.add_u32("qwen4exp.ple.conv_kernel", 4);
    w.add_u32("qwen4exp.ple.eos_token_id", 2);
    w.add_u32("qwen4exp.embedding_length_per_layer_input", ple_ed);
    w.add_i64_arr("qwen4exp.ple.layer_multipliers", {101, 211, 307});
    w.add_i64_arr("qwen4exp.ple.head_offsets", {0, 11, 22, 33});
    w.add_i64_arr("qwen4exp.ple.head_vocab_sizes", {11, 11, 11, 11});

    w.add_tensor("token_embd.weight", {H, V}, 0.1f);
    w.add_tensor("per_layer_token_embd.weight", {ple_ed, 44}, 0.08f);
    w.add_tensor("output_hc_norm.weight", {HN}, 0.05f, 1.0f);
    w.add_tensor("output_hc_down.weight", {HN, LR}, 0.04f);
    w.add_tensor("output_hc_up.weight", {LR, HN}, 0.04f);
    w.add_tensor("output.weight", {H, V}, 0.05f);

    for (uint32_t l = 0; l < 2; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        if (l == 0) {
            w.add_tensor(p + "ple_key.weight", {ple_in, HN}, 0.03f);
            w.add_tensor(p + "ple_value.weight", {ple_in, H}, 0.03f);
            w.add_tensor(p + "ple_norm_key.weight", {HN}, 0.02f, 1.0f);
            w.add_tensor(p + "ple_norm_query.weight", {HN}, 0.02f, 1.0f);
            w.add_tensor(p + "ple_norm_conv.weight", {HN}, 0.02f, 1.0f);
            w.add_tensor(p + "ple_conv1d.weight", {4, HN}, 0.05f);
        }
        w.add_tensor(p + "hc_attn_norm.weight", {HN}, 0.02f, 1.0f);
        w.add_tensor(p + "hc_attn_down_inject.weight", {HN, LR + HC}, 0.03f);
        w.add_tensor(p + "hc_attn_up.weight", {LR, HN}, 0.03f);
        w.add_tensor(p + "hc_ffn_norm.weight", {HN}, 0.02f, 1.0f);
        w.add_tensor(p + "hc_ffn_down_inject.weight", {HN, LR + HC}, 0.03f);
        w.add_tensor(p + "hc_ffn_up.weight", {LR, HN}, 0.03f);

        if (l == 0) {
            w.add_tensor(p + "attn_qkv_gate.weight", {H, conv_d + v_dim}, 0.04f);
            w.add_tensor(p + "ssm_beta_alpha.weight", {H, 2 * nv}, 0.04f);
            w.add_tensor(p + "ssm_conv1d.weight", {4, conv_d}, 0.05f);
            w.add_tensor_vals(p + "ssm_a", {nv}, std::vector<float>(nv, -0.5f));
            w.add_tensor(p + "ssm_dt.bias", {nv}, 0.02f);
            w.add_tensor(p + "ssm_norm.weight", {hv}, 0.02f, 1.0f);
            w.add_tensor(p + "ssm_out.weight", {v_dim, H}, 0.04f);
        } else {
            w.add_tensor(p + "attn_q.weight", {H, 2 * n_heads * hd}, 0.04f);
            w.add_tensor(p + "attn_k.weight", {H, n_kv * hd}, 0.04f);
            w.add_tensor(p + "attn_v.weight", {H, n_kv * hd}, 0.04f);
            w.add_tensor(p + "attn_q_norm.weight", {hd}, 0.02f, 1.0f);
            w.add_tensor(p + "attn_k_norm.weight", {hd}, 0.02f, 1.0f);
            w.add_tensor(p + "attn_output.weight", {n_heads * hd, H}, 0.04f);
        }

        w.add_tensor(p + "ffn_gate_inp.weight", {H, E}, 0.06f);
        w.add_tensor(p + "ffn_gate_exps.weight", {H, FF, E}, 0.04f);
        w.add_tensor(p + "ffn_up_exps.weight", {H, FF, E}, 0.04f);
        w.add_tensor(p + "ffn_down_exps.weight", {FF, H, E}, 0.04f);
        w.add_tensor(p + "ffn_gate_shexp.weight", {H, SFF}, 0.04f);
        w.add_tensor(p + "ffn_up_shexp.weight", {H, SFF}, 0.04f);
        w.add_tensor(p + "ffn_down_shexp.weight", {SFF, H}, 0.04f);
        w.add_tensor(p + "ffn_gate_inp_shexp.weight", {H}, 0.04f);
    }

    const std::string path = "/tmp/si_test_mini_qwen4exp.gguf";
    CHECK(w.write(path), "Write synthetic mini-qwen4exp GGUF");

    auto ar_or = si::load_gguf(path);
    CHECK(ar_or.is_ok(), "Load mini-qwen4exp GGUF");
    if (!ar_or) return;
    const auto& cfg = (*ar_or)->config;
    CHECK(cfg.arch == "qwen4exp", "arch == qwen4exp");
    CHECK(cfg.num_layers == 2, "MTP layer excluded: num_layers == 2");
    CHECK(cfg.is_hc() && cfg.hc_count == 4 && cfg.hc_low_rank == 16, "HC parsed");
    CHECK(cfg.is_gdn_layer(0) && !cfg.is_gdn_layer(1), "Hybrid GDN/QSA schedule parsed");
    CHECK(cfg.is_ple_layer(0) && cfg.ple_ngram_size == 3 && cfg.ple_embed_dim == 8, "PLE parsed");
    CHECK(cfg.rope_dim == 8 && cfg.has_attn_output_gate && cfg.gdn_sigmoid_gate, "Partial RoPE + gated attn + GDN sigmoid");

    si::DeviceRegistry reg;
    CHECK(reg.discover().is_ok(), "Discover devices");
    si::Device* cpu = reg.find_device("cpu:0");
    CHECK(cpu != nullptr, "cpu:0 available");

    auto plan_cpu = si::PlacementPlanner::plan(cfg, {cpu});
    CHECK(plan_cpu.is_ok(), "CPU placement plan");
    auto m_cpu = si::TransformerModel::load(**ar_or, *plan_cpu, 64);
    CHECK(m_cpu.is_ok(), "Load Qwen4Exp on CPU");
    if (!m_cpu) return;

    // 1. Prefill [3, 7, 11] then decode [15] vs step-by-step [3], [7], [11], [15] must match closely!
    const std::vector<int32_t> prompt = {3, 7, 11};
    auto log_p = (*m_cpu)->forward(prompt, 0);
    CHECK(log_p.is_ok() && log_p->size() == V, "Prefill logits finite");
    int32_t tok4[1] = {15};
    auto log_d = (*m_cpu)->forward(tok4, 3);
    CHECK(log_d.is_ok() && log_d->size() == V, "Decode logits finite");

    bool all_finite = true;
    for (float v : *log_d) if (!std::isfinite(v)) all_finite = false;
    CHECK(all_finite, "All Qwen4Exp logits finite");

    (*m_cpu)->reset_kv();
    std::vector<float> log_step;
    const std::vector<int32_t> seq4 = {3, 7, 11, 15};
    for (uint32_t pos = 0; pos < 4; ++pos) {
        int32_t one[1] = {seq4[pos]};
        auto r = (*m_cpu)->forward(one, pos);
        CHECK(r.is_ok(), "Step-by-step forward ok");
        if (r) log_step = *r;
    }
    float step_diff = 0.0f;
    for (uint32_t i = 0; i < V; ++i) {
        step_diff = std::max(step_diff, std::fabs((*log_d)[i] - log_step[i]));
    }
    std::printf("Qwen4Exp CPU prefill+decode vs step-by-step max logit diff: %.6f\n", step_diff);
    CHECK(step_diff < 1e-4f, "Qwen4Exp prefill+decode matches step-by-step");

    // 2. If a GPU backend (CUDA/Vulkan/HIP/XPU) is available, verify GPU vs CPU parity!
    for (si::Device* dev : reg.devices()) {
        if (dev->info().kind == si::DeviceKind::Cpu || dev->info().kind == si::DeviceKind::Npu) continue;
        auto plan_gpu = si::PlacementPlanner::plan(cfg, {dev});
        if (!plan_gpu) continue;
        auto m_gpu = si::TransformerModel::load(**ar_or, *plan_gpu, 64);
        CHECK(m_gpu.is_ok(), ("Load Qwen4Exp on " + dev->info().id).c_str());
        if (!m_gpu) continue;
        auto g_p = (*m_gpu)->forward(prompt, 0);
        auto g_d = (*m_gpu)->forward(tok4, 3);
        CHECK(g_p.is_ok() && g_d.is_ok(), "GPU Qwen4Exp prefill+decode ok");
        if (g_d) {
            float gpu_diff = 0.0f;
            for (uint32_t i = 0; i < V; ++i) {
                gpu_diff = std::max(gpu_diff, std::fabs((*g_d)[i] - (*log_d)[i]));
            }
            std::printf("Qwen4Exp %s vs CPU max logit diff: %.6f\n", dev->info().id.c_str(), gpu_diff);
            CHECK(gpu_diff < 5e-4f, "Qwen4Exp GPU vs CPU exact parity");
        }
        // Verify universal Regime 2 (Full-RAM + Hot-VRAM) and Regime 3 (VRAM -> RAM -> NVMe) on gated MoE!
        if (dev->info().id.rfind("cuda:", 0) == 0) {
            ::setenv("SI_GPU_EXP_CACHE_SLOTS", "2", 1);
            auto m_r2 = si::TransformerModel::load(**ar_or, *plan_gpu, 64);
            ::unsetenv("SI_GPU_EXP_CACHE_SLOTS");
            CHECK(m_r2.is_ok(), "Qwen4Exp gated MoE Regime 2 load ok");
            if (m_r2) {
                auto p2 = (*m_r2)->forward(prompt, 0);
                auto d2 = (*m_r2)->forward(tok4, 3);
                CHECK(p2.is_ok() && d2.is_ok(), "Qwen4Exp gated MoE Regime 2 forward ok");
                if (d2) {
                    float diff2 = 0.0f;
                    for (uint32_t i = 0; i < V; ++i) diff2 = std::max(diff2, std::fabs((*d2)[i] - (*log_d)[i]));
                    CHECK(diff2 < 5e-4f, "Qwen4Exp gated MoE Regime 2 vs CPU exact parity");
                    CHECK((*m_r2)->stats().moe_nvme_cache_hits == 0, "Qwen4Exp Regime 2 has 0 NVMe hits");
                    std::printf("Qwen4Exp gated MoE Regime 2 (Full-RAM+VRAM) max diff: %.6f (VRAM=%llu, RAM=%llu)\n",
                                diff2,
                                static_cast<unsigned long long>((*m_r2)->stats().moe_gpu_cache_hits),
                                static_cast<unsigned long long>((*m_r2)->stats().moe_ram_cache_hits));
                }
            }
            ::setenv("SI_GPU_EXP_CACHE_SLOTS", "2", 1);
            ::setenv("SI_RAM_EXP_CACHE_SLOTS", "2", 1);
            auto m_r3 = si::TransformerModel::load(**ar_or, *plan_gpu, 64);
            ::unsetenv("SI_GPU_EXP_CACHE_SLOTS");
            ::unsetenv("SI_RAM_EXP_CACHE_SLOTS");
            CHECK(m_r3.is_ok(), "Qwen4Exp gated MoE Regime 3 load ok");
            if (m_r3) {
                auto p3 = (*m_r3)->forward(prompt, 0);
                auto d3 = (*m_r3)->forward(tok4, 3);
                CHECK(p3.is_ok() && d3.is_ok(), "Qwen4Exp gated MoE Regime 3 forward ok");
                if (d3) {
                    float diff3 = 0.0f;
                    for (uint32_t i = 0; i < V; ++i) diff3 = std::max(diff3, std::fabs((*d3)[i] - (*log_d)[i]));
                    CHECK(diff3 < 5e-4f, "Qwen4Exp gated MoE Regime 3 vs CPU exact parity");
                    std::printf("Qwen4Exp gated MoE Regime 3 (VRAM->RAM->NVMe) max diff: %.6f (VRAM=%llu, RAM=%llu, NVMe=%llu)\n",
                                diff3,
                                static_cast<unsigned long long>((*m_r3)->stats().moe_gpu_cache_hits),
                                static_cast<unsigned long long>((*m_r3)->stats().moe_ram_cache_hits),
                                static_cast<unsigned long long>((*m_r3)->stats().moe_nvme_cache_hits));
                }
            }
        }
    }

    std::filesystem::remove(path);
}

} // namespace

int main() {
    test_ple_hash_and_conv();
    test_gdn_qwen4_sigmoid_and_neg_exp();
    test_synthetic_qwen4exp_end_to_end();
    if (g_fails == 0) {
        std::printf("test_qwen4exp: ALL PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "test_qwen4exp: %d FAILURE(S)\n", g_fails);
    return 1;
}
