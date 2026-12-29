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
#include "smoothinfer/ggml_decode.h"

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
        // Regression test: greedy generate() (temp=0) captures single-GPU decode graph with
        // op_argmax_batch_launch + op_argmax_batch_read and runs forward_decode_greedy_fast across
        // >=8 steps. Any missing op_argmax_batch_read or state double-step immediately diverges!
        {
            (*m_cpu)->reset_kv();
            (*m_cpu)->reset_recurrent_state();
            (*m_gpu)->reset_kv();
            (*m_gpu)->reset_recurrent_state();
            si::SamplerConfig greedy{};
            greedy.temperature = 0.0f;
            auto cpu_gen = (*m_cpu)->generate(prompt, 10u, greedy);
            auto gpu_gen = (*m_gpu)->generate(prompt, 10u, greedy);
            CHECK(cpu_gen.is_ok() && gpu_gen.is_ok(), "Qwen4Exp greedy generate() ok on CPU and GPU");
            if (cpu_gen && gpu_gen) {
                CHECK(*cpu_gen == *gpu_gen, "Qwen4Exp GPU graph greedy-fast decode matches CPU token-for-token");
            }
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


void test_iq4_xs_lop3_e2m1_mapping() {
    auto lop3 = [](uint32_t a, uint32_t b, uint32_t c, uint32_t imm) -> uint32_t {
        uint32_t res = 0u;
        for (uint32_t bit = 0u; bit < 32u; ++bit) {
            const uint32_t idx = (((a >> bit) & 1u) << 2u) | (((b >> bit) & 1u) << 1u) | ((c >> bit) & 1u);
            if ((imm >> idx) & 1u) res |= (1u << bit);
        }
        return res;
    };
    auto iq4_nib_ref = [](uint32_t x) -> uint32_t {
        return (((x & 8u) ? 0x76654310u : 0x9ACDDEFFu) >> ((x & 7u) << 2u)) & 0xFu;
    };
    auto swar_iq4 = [&](uint32_t v) -> uint32_t {
        const uint32_t b3 = (v >> 3u) & 0x11111111u;
        const uint32_t b2 = (v >> 2u) & 0x11111111u;
        const uint32_t b1 = (v >> 1u) & 0x11111111u;
        const uint32_t b0 =  v        & 0x11111111u;
        const uint32_t y0 = lop3(b3, lop3(b2, b1, b0, 0x96u), lop3(b2, b1, b0, 0x9bu), 0xcau) & 0x11111111u;
        const uint32_t y1 = lop3(b3, lop3(b2, b1, b0, 0xe4u), lop3(b2, b1, b0, 0x47u), 0xcau) & 0x11111111u;
        const uint32_t y2 = lop3(b3, lop3(b2, b1, b0, 0xf8u), lop3(b2, b1, b0, 0x3fu), 0xcau) & 0x11111111u;
        const uint32_t y3 = (~b3) & 0x11111111u;
        return (y3 << 3u) | (y2 << 2u) | (y1 << 1u) | y0;
    };
    for (uint32_t shift = 0u; shift < 8u; ++shift) {
        uint32_t v = 0u, exp = 0u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t x = (i + shift) & 0xFu;
            v   |= x << (4u * i);
            exp |= iq4_nib_ref(x) << (4u * i);
        }
        CHECK(swar_iq4(v) == exp, "IQ4_XS SWAR LOP3 matches reference E2M1 mapping");
    }
}

void test_cuda_prefill_hc_gdn_moe_parity() {
    si::DeviceRegistry reg;
    CHECK(reg.discover().is_ok(), "discover devices ok");
    si::Device* cuda_dev = nullptr;
    for (si::Device* d : reg.devices()) {
        if (d->info().id.rfind("cuda:", 0) == 0) { cuda_dev = d; break; }
    }
    if (!cuda_dev) return;
    auto& st = cuda_dev->default_stream();

    auto f32_to_f16 = [](float x) -> uint16_t {
        uint32_t u;
        std::memcpy(&u, &x, sizeof(u));
        const uint32_t sign = (u >> 16u) & 0x8000u;
        int32_t exp = static_cast<int32_t>((u >> 23u) & 0xFFu) - 127 + 15;
        uint32_t mant = (u >> 13u) & 0x03FFu;
        if (exp <= 0) return static_cast<uint16_t>(sign);
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | mant);
    };
    auto quant_q8_0 = [&](const std::vector<float>& src, uint32_t rows, uint32_t cols) {
        const uint32_t nb = cols / 32u;
        std::vector<uint8_t> out(static_cast<std::size_t>(rows) * nb * 34u, 0u);
        for (uint32_t r = 0u; r < rows; ++r) {
            for (uint32_t b = 0u; b < nb; ++b) {
                const float* sp = src.data() + static_cast<std::size_t>(r) * cols + b * 32u;
                float am = 0.0f;
                for (uint32_t i = 0u; i < 32u; ++i) am = std::max(am, std::fabs(sp[i]));
                const float d = am / 127.0f;
                const uint16_t dh = f32_to_f16(d);
                const float df = rad_ggml_f16_to_f32(dh);
                const float inv = (df > 0.0f) ? (1.0f / df) : 0.0f;
                uint8_t* dp = out.data() + (static_cast<std::size_t>(r) * nb + b) * 34u;
                dp[0] = static_cast<uint8_t>(dh & 0xFFu);
                dp[1] = static_cast<uint8_t>(dh >> 8u);
                for (uint32_t i = 0u; i < 32u; ++i) {
                    int32_t q = static_cast<int32_t>(std::lround(sp[i] * inv));
                    if (q < -127) q = -127;
                    if (q > 127) q = 127;
                    dp[2u + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
                }
            }
        }
        return out;
    };
    auto upload = [&](const void* ptr, std::size_t bytes) {
        auto b = cuda_dev->allocate(bytes, si::MemDomain::DeviceLocal);
        CHECK(b.is_ok(), "cuda allocate ok");
        if (b && ptr) CHECK(cuda_dev->copy_to_device(**b, 0u, ptr, bytes).is_ok(), "cuda h2d ok");
        return std::move(*b);
    };

    // (a) op_hc_read_fused M=40 (32<=M<64, N_down=260 misaligned-N INT8 MMA + warm FP16 cuBLAS)
    //     and M=144 (>= 128, non-multiple of 64, k_q8_to_nvfp4_rowmajor + k_hc_up_mix_nvfp4_tc)!
    for (uint32_t M : {40u, 77u, 144u}) {
        const uint32_t H = 256u, HC = 4u, LR = 256u, HN = HC * H, OUTC = LR + HC;
        std::vector<float> h(static_cast<std::size_t>(M) * HN);
        std::vector<float> prev_y(static_cast<std::size_t>(M) * H);
        std::vector<float> prev_inj(static_cast<std::size_t>(M) * HC);
        std::vector<float> w_norm(HN);
        std::vector<float> w_dn_f(static_cast<std::size_t>(OUTC) * HN);
        std::vector<float> w_up_f(static_cast<std::size_t>(HN) * LR);
        for (std::size_t i = 0; i < h.size(); ++i) h[i] = 0.3f * std::sin(static_cast<float>(i) * 0.13f);
        for (std::size_t i = 0; i < prev_y.size(); ++i) prev_y[i] = 0.2f * std::cos(static_cast<float>(i) * 0.17f);
        for (std::size_t i = 0; i < prev_inj.size(); ++i) prev_inj[i] = 0.4f + 0.1f * std::sin(static_cast<float>(i));
        for (std::size_t i = 0; i < w_norm.size(); ++i) w_norm[i] = 0.8f + 0.2f * std::cos(static_cast<float>(i) * 0.07f);
        for (std::size_t i = 0; i < w_dn_f.size(); ++i) w_dn_f[i] = 0.05f * std::sin(static_cast<float>(i) * 0.29f);
        for (std::size_t i = 0; i < w_up_f.size(); ++i) w_up_f[i] = 0.08f * std::cos(static_cast<float>(i) * 0.23f);
        auto w_dn_q8 = quant_q8_0(w_dn_f, OUTC, HN);
        auto w_up_q8 = quant_q8_0(w_up_f, HN, LR);

        std::vector<float> h_ref = h;
        std::vector<float> n_ref(h.size(), 0.0f);
        for (uint32_t t = 0u; t < M; ++t) {
            for (uint32_t c = 0u; c < HC; ++c) {
                float ss = 0.0f;
                for (uint32_t d = 0u; d < H; ++d) {
                    const std::size_t idx = static_cast<std::size_t>(t) * HN + c * H + d;
                    h_ref[idx] += prev_inj[t * HC + c] * prev_y[t * H + d];
                    ss += h_ref[idx] * h_ref[idx];
                }
                const float inv = 1.0f / std::sqrt(ss / static_cast<float>(H) + 1e-6f);
                for (uint32_t d = 0u; d < H; ++d) {
                    const std::size_t idx = static_cast<std::size_t>(t) * HN + c * H + d;
                    n_ref[idx] = h_ref[idx] * inv * w_norm[c * H + d];
                }
            }
        }
        auto deq_q8 = [](const std::vector<uint8_t>& q, uint32_t rows, uint32_t cols) {
            std::vector<float> f(static_cast<std::size_t>(rows) * cols);
            const std::size_t rb = (cols / 32u) * 34u;
            for (uint32_t r = 0u; r < rows; ++r) {
                for (uint32_t u = 0u; u < cols / 32u; ++u) {
                    rad_ggml_decode32<RAD_GG_Q8_0>(q.data() + r * rb, static_cast<int>(u),
                                                   f.data() + static_cast<std::size_t>(r) * cols + u * 32u);
                }
            }
            return f;
        };
        auto w_dn_deq = deq_q8(w_dn_q8, OUTC, HN);
        auto w_up_deq = deq_q8(w_up_q8, HN, LR);
        std::vector<float> lo_ref(static_cast<std::size_t>(M) * LR, 0.0f);
        std::vector<float> inj_ref(static_cast<std::size_t>(M) * HC, 0.0f);
        for (uint32_t t = 0u; t < M; ++t) {
            for (uint32_t r = 0u; r < LR; ++r) {
                float s = 0.0f;
                for (uint32_t k = 0u; k < HN; ++k) s += n_ref[t * HN + k] * w_dn_deq[static_cast<std::size_t>(r) * HN + k];
                lo_ref[t * LR + r] = s;
            }
            for (uint32_t c = 0u; c < HC; ++c) {
                float s = 0.0f;
                for (uint32_t k = 0u; k < HN; ++k) s += n_ref[t * HN + k] * w_dn_deq[static_cast<std::size_t>(LR + c) * HN + k];
                const float v = s / static_cast<float>(HC);
                inj_ref[t * HC + c] = 2.0f / (1.0f + std::exp(-v));
            }
        }
        std::vector<float> x_ref(static_cast<std::size_t>(M) * H, 0.0f);
        for (uint32_t t = 0u; t < M; ++t) {
            for (uint32_t c = 0u; c < HC; ++c) {
                for (uint32_t d = 0u; d < H; ++d) {
                    float g = 0.0f;
                    for (uint32_t k = 0u; k < LR; ++k) g += lo_ref[t * LR + k] * w_up_deq[(static_cast<std::size_t>(c) * H + d) * LR + k];
                    x_ref[t * H + d] += n_ref[t * HN + c * H + d] * (1.0f / (1.0f + std::exp(-g)));
                }
            }
            for (uint32_t d = 0u; d < H; ++d) x_ref[t * H + d] /= static_cast<float>(HC);
        }

        auto bh = upload(h.data(), h.size() * sizeof(float));
        auto bpy = upload(prev_y.data(), prev_y.size() * sizeof(float));
        auto bpi = upload(prev_inj.data(), prev_inj.size() * sizeof(float));
        auto bwn = upload(w_norm.data(), w_norm.size() * sizeof(float));
        auto bwd = upload(w_dn_q8.data(), w_dn_q8.size());
        auto bwu = upload(w_up_q8.data(), w_up_q8.size());
        auto bx = upload(nullptr, x_ref.size() * sizeof(float));
        auto bi = upload(nullptr, inj_ref.size() * sizeof(float));
        si::HcParams hp{};
        hp.tokens = M; hp.hidden_dim = H; hp.hc_count = HC; hp.low_rank = LR;
        hp.eps = 1e-6f; hp.add_one = false;
        hp.down_inj_dtype = si::DType::Q8_0; hp.up_dtype = si::DType::Q8_0;
        CHECK(cuda_dev->op_hc_read_fused(st, *bh, bpy.get(), bpi.get(), *bwn, *bwd, *bwu, *bx, *bi, hp).is_ok(),
              "cuda op_hc_read_fused M=144 ok");
        CHECK(st.synchronize().is_ok(), "cuda sync hc ok");
        std::vector<float> x_gpu(x_ref.size()), inj_gpu(inj_ref.size());
        CHECK(cuda_dev->copy_from_device(x_gpu.data(), *bx, 0u, x_gpu.size() * sizeof(float)).is_ok(), "d2h hc x ok");
        CHECK(cuda_dev->copy_from_device(inj_gpu.data(), *bi, 0u, inj_gpu.size() * sizeof(float)).is_ok(), "d2h hc inj ok");
        double num = 0.0, den = 0.0;
        for (std::size_t i = 0; i < x_ref.size(); ++i) {
            const double df = x_gpu[i] - x_ref[i];
            num += df * df; den += static_cast<double>(x_ref[i]) * x_ref[i];
        }
        const double rel_x = std::sqrt(num / (den + 1e-12));
        double inum = 0.0, iden = 0.0;
        for (std::size_t i = 0; i < inj_ref.size(); ++i) {
            const double df = inj_gpu[i] - inj_ref[i];
            inum += df * df; iden += static_cast<double>(inj_ref[i]) * inj_ref[i];
        }
        const double rel_inj = std::sqrt(inum / (iden + 1e-12));
        std::printf("Qwen4Exp cuda:0 op_hc_read_fused M=%u rel_x=%.5f rel_inj=%.5f\n", M, rel_x, rel_inj);
        CHECK(rel_x < (M < 64u ? 0.015 : 0.03), "op_hc_read_fused x parity");
        CHECK(rel_inj < (M < 64u ? 0.015 : 0.03), "op_hc_read_fused inj parity");
    }

    // (a2) Q8_0 M=77 (non-multiple of 16) op_gemm NVFP4-A reuse_a_preq + invalidation parity
    {
        const uint32_t M = 77u, N = 320u, K = 512u;
        std::vector<float> ha(static_cast<std::size_t>(M) * K);
        std::vector<float> h_add(static_cast<std::size_t>(M) * K, 0.35f);
        std::vector<float> hw1(static_cast<std::size_t>(N) * K);
        std::vector<float> hw2(static_cast<std::size_t>(N) * K);
        for (std::size_t i = 0; i < ha.size(); ++i) ha[i] = 0.8f * std::sin(static_cast<float>(i) * 0.11f) + 0.25f;
        for (std::size_t i = 0; i < hw1.size(); ++i) {
            hw1[i] = 0.4f * std::cos(static_cast<float>(i) * 0.19f) + 0.1f;
            hw2[i] = 0.4f * std::sin(static_cast<float>(i) * 0.23f + 0.5f) + 0.1f;
        }
        auto q1 = quant_q8_0(hw1, N, K);
        auto q2 = quant_q8_0(hw2, N, K);
        auto ba = upload(ha.data(), ha.size() * sizeof(float));
        auto badd = upload(h_add.data(), h_add.size() * sizeof(float));
        auto bw1 = upload(q1.data(), q1.size());
        auto bw2 = upload(q2.data(), q2.size());
        auto bc1 = upload(nullptr, static_cast<std::size_t>(M) * N * sizeof(float));
        auto bc2_reuse = upload(nullptr, static_cast<std::size_t>(M) * N * sizeof(float));
        auto bc2_fresh = upload(nullptr, static_cast<std::size_t>(M) * N * sizeof(float));
        auto bc3_inval = upload(nullptr, static_cast<std::size_t>(M) * N * sizeof(float));
        auto bc3_fresh = upload(nullptr, static_cast<std::size_t>(M) * N * sizeof(float));
        CHECK(cuda_dev->op_gemm(st, *ba, *bw1, *bc1, {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = si::DType::Q8_0, .reuse_a_preq = false}).is_ok(), "cuda q8 gemm1 ok");
        CHECK(cuda_dev->op_gemm(st, *ba, *bw2, *bc2_reuse, {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = si::DType::Q8_0, .reuse_a_preq = true}).is_ok(), "cuda q8 gemm2 reuse_a ok");
        CHECK(cuda_dev->op_gemm(st, *ba, *bw2, *bc2_fresh, {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = si::DType::Q8_0, .reuse_a_preq = false}).is_ok(), "cuda q8 gemm2 fresh ok");
        CHECK(cuda_dev->op_add(st, *ba, *badd, *ba, {.count = M * K}).is_ok(), "cuda mutate a ok");
        CHECK(cuda_dev->op_gemm(st, *ba, *bw2, *bc3_inval, {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = si::DType::Q8_0, .reuse_a_preq = true}).is_ok(), "cuda q8 gemm3 invalidated ok");
        CHECK(cuda_dev->op_gemm(st, *ba, *bw2, *bc3_fresh, {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = si::DType::Q8_0, .reuse_a_preq = false}).is_ok(), "cuda q8 gemm3 fresh ok");
        CHECK(st.synchronize().is_ok(), "cuda sync q8 reuse ok");
        std::vector<float> c2r(static_cast<std::size_t>(M) * N), c2f(static_cast<std::size_t>(M) * N);
        std::vector<float> c3i(static_cast<std::size_t>(M) * N), c3f(static_cast<std::size_t>(M) * N);
        CHECK(cuda_dev->copy_from_device(c2r.data(), *bc2_reuse, 0u, c2r.size() * sizeof(float)).is_ok(), "d2h c2r ok");
        CHECK(cuda_dev->copy_from_device(c2f.data(), *bc2_fresh, 0u, c2f.size() * sizeof(float)).is_ok(), "d2h c2f ok");
        CHECK(cuda_dev->copy_from_device(c3i.data(), *bc3_inval, 0u, c3i.size() * sizeof(float)).is_ok(), "d2h c3i ok");
        CHECK(cuda_dev->copy_from_device(c3f.data(), *bc3_fresh, 0u, c3f.size() * sizeof(float)).is_ok(), "d2h c3f ok");
        float max_diff_reuse = 0.0f, max_diff_inval = 0.0f, max_delta_mut = 0.0f;
        for (std::size_t i = 0; i < c2r.size(); ++i) {
            max_diff_reuse = std::max(max_diff_reuse, std::fabs(c2r[i] - c2f[i]));
            max_diff_inval = std::max(max_diff_inval, std::fabs(c3i[i] - c3f[i]));
            max_delta_mut  = std::max(max_delta_mut, std::fabs(c3i[i] - c2r[i]));
        }
        auto check_mat = [&](const std::vector<float>& got, const std::vector<float>& a_ref, const std::vector<float>& w_ref) {
            double num = 0.0, den = 0.0;
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n = 0; n < N; ++n) {
                    float acc = 0.0f;
                    for (uint32_t k = 0; k < K; ++k) acc += a_ref[m * K + k] * w_ref[n * K + k];
                    const double df = got[m * N + n] - acc;
                    num += df * df; den += static_cast<double>(acc) * acc;
                }
            }
            return std::sqrt(num / (den + 1e-12));
        };
        const double rel2 = check_mat(c2r, ha, hw2);
        std::vector<float> ha_mut(ha.size());
        for (std::size_t i = 0; i < ha.size(); ++i) ha_mut[i] = ha[i] + h_add[i];
        const double rel3 = check_mat(c3i, ha_mut, hw2);
        std::printf("Qwen4Exp cuda:0 Q8_0 M=%u reuse_diff=%.6f inval_diff=%.6f mut_delta=%.3f rel=(%.5f,%.5f)\n",
                    M, max_diff_reuse, max_diff_inval, max_delta_mut, rel2, rel3);
        CHECK(max_diff_reuse == 0.0f, "cuda Q8_0 nvfp4_a reuse_a_preq bit-exact vs fresh");
        CHECK(max_diff_inval == 0.0f, "cuda Q8_0 nvfp4_a invalidation bit-exact vs fresh");
        CHECK(max_delta_mut > 1.0f, "cuda Q8_0 nvfp4_a actually recomputed after op_add");
        CHECK(rel2 < 0.09 && rel3 < 0.09, "cuda Q8_0 nvfp4_a parity vs F32 ref");
    }

    // (b) op_gdn_step seq_len=48 (head_v_dim=128) exercises ldmatrix k_gdn_chunk16_prep + k_gdn_chunk16_recurrence_v32!
    {
        const uint32_t seq_len = 48u, nk = 2u, nv = 4u, hk = 128u, hv = 128u, ck = 4u;
        const uint32_t conv_dim = nk * hk * 2u + nv * hv;
        const uint32_t z_dim = nv * hv;
        const uint32_t qkvz_stride = conv_dim + z_dim;
        const uint32_t ba_stride = nv * 2u;
        std::vector<float> qkvz(static_cast<std::size_t>(seq_len) * qkvz_stride);
        std::vector<float> qkv_cpu(static_cast<std::size_t>(seq_len) * conv_dim);
        std::vector<float> z_cpu(static_cast<std::size_t>(seq_len) * z_dim);
        std::vector<float> ba(static_cast<std::size_t>(seq_len) * ba_stride);
        std::vector<float> beta_cpu(static_cast<std::size_t>(seq_len) * nv);
        std::vector<float> alpha_cpu(static_cast<std::size_t>(seq_len) * nv);
        std::vector<float> conv_w(static_cast<std::size_t>(conv_dim) * ck);
        std::vector<float> a_log(nv), dt_bias(nv), norm_w(hv);
        for (std::size_t i = 0; i < qkvz.size(); ++i) qkvz[i] = 0.25f * std::sin(static_cast<float>(i) * 0.11f);
        for (uint32_t t = 0u; t < seq_len; ++t) {
            std::memcpy(qkv_cpu.data() + static_cast<std::size_t>(t) * conv_dim,
                        qkvz.data() + static_cast<std::size_t>(t) * qkvz_stride, conv_dim * sizeof(float));
            std::memcpy(z_cpu.data() + static_cast<std::size_t>(t) * z_dim,
                        qkvz.data() + static_cast<std::size_t>(t) * qkvz_stride + conv_dim, z_dim * sizeof(float));
        }
        for (std::size_t i = 0; i < ba.size(); ++i) ba[i] = 0.2f * std::cos(static_cast<float>(i) * 0.19f);
        for (uint32_t t = 0u; t < seq_len; ++t) {
            for (uint32_t h = 0u; h < nv; ++h) {
                beta_cpu[t * nv + h]  = ba[t * ba_stride + h];
                alpha_cpu[t * nv + h] = ba[t * ba_stride + nv + h];
            }
        }
        for (std::size_t i = 0; i < conv_w.size(); ++i) conv_w[i] = 0.15f * std::sin(static_cast<float>(i) * 0.31f);
        for (uint32_t i = 0u; i < nv; ++i) { a_log[i] = -0.5f - 0.1f * i; dt_bias[i] = 0.1f * i; }
        for (uint32_t i = 0u; i < hv; ++i) norm_w[i] = 0.9f + 0.1f * std::cos(static_cast<float>(i) * 0.2f);

        si::GdnLayerState ref_st{};
        ref_st.init(conv_dim, ck, nk, nv, hk, hv);
        std::vector<float> out_ref(static_cast<std::size_t>(seq_len) * z_dim, 0.0f);
        si::GdnStepInputs gin{};
        gin.seq_len = seq_len; gin.qkv = qkv_cpu.data(); gin.conv_weight = conv_w.data();
        gin.alpha = alpha_cpu.data(); gin.a_log = a_log.data(); gin.dt_bias = dt_bias.data();
        gin.beta_in = beta_cpu.data(); gin.z_gate = z_cpu.data(); gin.norm_weight = norm_w.data();
        gin.norm_eps = 1e-6f; gin.a_is_neg_exp = true; gin.sigmoid_gate = true;
        si::gdn_step_sequential_f32(ref_st, gin, out_ref.data());

        std::vector<float> z_cs(static_cast<std::size_t>(conv_dim) * (ck - 1u), 0.0f);
        std::vector<float> z_ss(static_cast<std::size_t>(nv) * hv * hk, 0.0f);
        auto bq = upload(qkvz.data(), qkvz.size() * sizeof(float));
        auto bba = upload(ba.data(), ba.size() * sizeof(float));
        auto bcw = upload(conv_w.data(), conv_w.size() * sizeof(float));
        auto bal = upload(a_log.data(), a_log.size() * sizeof(float));
        auto bdt = upload(dt_bias.data(), dt_bias.size() * sizeof(float));
        auto bnw = upload(norm_w.data(), norm_w.size() * sizeof(float));
        auto bcs = upload(z_cs.data(), z_cs.size() * sizeof(float));
        auto bss = upload(z_ss.data(), z_ss.size() * sizeof(float));
        auto bo  = upload(nullptr, out_ref.size() * sizeof(float));
        si::GdnGpuParams gp{};
        gp.seq_len = seq_len; gp.conv_dim = conv_dim; gp.conv_kernel = ck;
        gp.n_k_heads = nk; gp.n_v_heads = nv; gp.head_k_dim = hk; gp.head_v_dim = hv;
        gp.qkvz_stride = qkvz_stride; gp.ba_stride = ba_stride;
        gp.norm_eps = 1e-6f; gp.a_is_neg_exp = true; gp.sigmoid_gate = true;
        CHECK(cuda_dev->op_gdn_step(st, *bq, nullptr, *bba, nullptr, *bcw, bal.get(), bdt.get(), bnw.get(),
                                    *bcs, *bss, *bo, gp).is_ok(), "cuda op_gdn_step seq=48 ok");
        CHECK(st.synchronize().is_ok(), "sync gdn ok");
        std::vector<float> out_gpu(out_ref.size()), ss_gpu(z_ss.size());
        CHECK(cuda_dev->copy_from_device(out_gpu.data(), *bo, 0u, out_gpu.size() * sizeof(float)).is_ok(), "d2h gdn out ok");
        CHECK(cuda_dev->copy_from_device(ss_gpu.data(), *bss, 0u, ss_gpu.size() * sizeof(float)).is_ok(), "d2h gdn ss ok");
        double num = 0.0, den = 0.0, snum = 0.0, sden = 0.0;
        for (std::size_t i = 0; i < out_ref.size(); ++i) {
            const double d = out_gpu[i] - out_ref[i]; num += d * d; den += static_cast<double>(out_ref[i]) * out_ref[i];
        }
        for (std::size_t i = 0; i < ref_st.ssm_state.size(); ++i) {
            const double d = ss_gpu[i] - ref_st.ssm_state[i]; snum += d * d; sden += static_cast<double>(ref_st.ssm_state[i]) * ref_st.ssm_state[i];
        }
        const double rel_o = std::sqrt(num / (den + 1e-12));
        const double rel_s = std::sqrt(snum / (sden + 1e-12));
        std::printf("Qwen4Exp cuda:0 op_gdn_step seq=48 (ldmatrix prep + v32 rec) out_rel=%.5f state_rel=%.5f\n", rel_o, rel_s);
        CHECK(rel_o < 5e-3 && rel_s < 5e-3, "op_gdn_step seq=48 v32+ldmatrix parity");
    }

    // (c) op_moe_fused_ffn M=80 (skewed counts spanning wy=0/1 boundaries) with IQ3_XXS gate + IQ4_XS up/down!
    {
        const uint32_t M = 80u, H = 512u, FF2 = 256u, E = 4u, K = 2u;
        std::vector<float> x(static_cast<std::size_t>(M) * H);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] = 0.35f * std::sin(static_cast<float>(i) * 0.17f);
        // Skewed router logits: expert 0 gets 72 tokens, expert 1 gets 52, expert 2 gets 24, expert 3 gets 12
        std::vector<float> logits(static_cast<std::size_t>(M) * E, -10.0f);
        for (uint32_t t = 0u; t < M; ++t) {
            if (t < 48u)      { logits[t * E + 0u] = 2.0f; logits[t * E + 1u] = 1.0f; }
            else if (t < 68u) { logits[t * E + 0u] = 2.0f; logits[t * E + 2u] = 1.0f; }
            else if (t < 72u) { logits[t * E + 0u] = 2.0f; logits[t * E + 3u] = 1.0f; }
            else if (t < 76u) { logits[t * E + 1u] = 2.0f; logits[t * E + 2u] = 1.0f; }
            else              { logits[t * E + 3u] = 2.0f; logits[t * E + 2u] = 1.0f; }
        }
        const std::size_t g_rb = (H / 256u) * 98u;
        const std::size_t u_rb = (H / 256u) * 136u;
        const std::size_t d_rb2 = (FF2 / 256u) * 136u;
        std::vector<uint8_t> g_raw(static_cast<std::size_t>(E) * FF2 * g_rb, 0u);
        std::vector<uint8_t> u_raw(static_cast<std::size_t>(E) * FF2 * u_rb, 0u);
        std::vector<uint8_t> d_raw(static_cast<std::size_t>(E) * H * d_rb2, 0u);
        const uint16_t dh_g = f32_to_f16(0.001f);
        const uint16_t dh_u = f32_to_f16(0.0005f);
        auto fill_iq3 = [&](std::vector<uint8_t>& buf) {
            const std::size_t nblk = buf.size() / 98u;
            for (std::size_t b = 0; b < nblk; ++b) {
                uint8_t* bp = buf.data() + b * 98u;
                bp[0] = static_cast<uint8_t>(dh_g & 0xFFu); bp[1] = static_cast<uint8_t>(dh_g >> 8u);
                for (uint32_t j = 2u; j < 98u; ++j) bp[j] = static_cast<uint8_t>((b * 37u + j * 19u + 7u) & 0xFFu);
            }
        };
        auto fill_iq4 = [&](std::vector<uint8_t>& buf) {
            const std::size_t nblk = buf.size() / 136u;
            for (std::size_t b = 0; b < nblk; ++b) {
                uint8_t* bp = buf.data() + b * 136u;
                bp[0] = static_cast<uint8_t>(dh_u & 0xFFu); bp[1] = static_cast<uint8_t>(dh_u >> 8u);
                for (uint32_t j = 2u; j < 136u; ++j) bp[j] = static_cast<uint8_t>((b * 53u + j * 29u + 11u) & 0xFFu);
            }
        };
        fill_iq3(g_raw);
        fill_iq4(u_raw);
        fill_iq4(d_raw);

        std::vector<float> out_ref(static_cast<std::size_t>(M) * H, 0.0f);
        std::vector<float> row_w(std::max(H, FF2));
        for (uint32_t t = 0u; t < M; ++t) {
            float mx = -1e30f;
            for (uint32_t e = 0u; e < E; ++e) mx = std::max(mx, logits[t * E + e]);
            float probs[4], psum = 0.0f;
            for (uint32_t e = 0u; e < E; ++e) { probs[e] = std::exp(logits[t * E + e] - mx); psum += probs[e]; }
            for (uint32_t e = 0u; e < E; ++e) probs[e] /= psum;
            uint32_t top_e[2] = {0u, 1u};
            float top_w[2] = {-1.0f, -1.0f};
            for (uint32_t e = 0u; e < E; ++e) {
                if (probs[e] > top_w[0]) { top_w[1] = top_w[0]; top_e[1] = top_e[0]; top_w[0] = probs[e]; top_e[0] = e; }
                else if (probs[e] > top_w[1]) { top_w[1] = probs[e]; top_e[1] = e; }
            }
            const float wsum = top_w[0] + top_w[1];
            top_w[0] /= wsum; top_w[1] /= wsum;
            for (uint32_t ki = 0u; ki < K; ++ki) {
                const uint32_t e = top_e[ki];
                std::vector<float> act(FF2, 0.0f);
                for (uint32_t f = 0u; f < FF2; ++f) {
                    const uint8_t* gp = g_raw.data() + (static_cast<std::size_t>(e) * FF2 + f) * g_rb;
                    const uint8_t* up = u_raw.data() + (static_cast<std::size_t>(e) * FF2 + f) * u_rb;
                    float gv = 0.0f, uv = 0.0f;
                    for (uint32_t u = 0u; u < H / 32u; ++u) {
                        rad_ggml_decode32<RAD_GG_IQ3_XXS>(gp, static_cast<int>(u), row_w.data());
                        for (uint32_t j = 0u; j < 32u; ++j) gv += x[t * H + u * 32u + j] * row_w[j];
                        rad_ggml_decode32<RAD_GG_IQ4_XS>(up, static_cast<int>(u), row_w.data());
                        for (uint32_t j = 0u; j < 32u; ++j) uv += x[t * H + u * 32u + j] * row_w[j];
                    }
                    act[f] = (gv / (1.0f + std::exp(-gv))) * uv;
                }
                for (uint32_t d = 0u; d < H; ++d) {
                    const uint8_t* dp = d_raw.data() + (static_cast<std::size_t>(e) * H + d) * d_rb2;
                    float dv = 0.0f;
                    for (uint32_t u = 0u; u < FF2 / 32u; ++u) {
                        rad_ggml_decode32<RAD_GG_IQ4_XS>(dp, static_cast<int>(u), row_w.data());
                        for (uint32_t j = 0u; j < 32u; ++j) dv += act[u * 32u + j] * row_w[j];
                    }
                    out_ref[t * H + d] += top_w[ki] * dv;
                }
            }
        }

        auto bx = upload(x.data(), x.size() * sizeof(float));
        auto bl = upload(logits.data(), logits.size() * sizeof(float));
        auto bg = upload(g_raw.data(), g_raw.size());
        auto bu = upload(u_raw.data(), u_raw.size());
        auto bd = upload(d_raw.data(), d_raw.size());
        auto bo = upload(nullptr, out_ref.size() * sizeof(float));
        si::MoeFusedParams mp{};
        mp.M = M; mp.H = H; mp.FF = FF2; mp.num_experts = E; mp.top_k = K;
        mp.norm_topk_prob = true; mp.gelu = false;
        mp.gate_dtype = si::DType::IQ3_XXS; mp.up_dtype = si::DType::IQ4_XS; mp.down_dtype = si::DType::IQ4_XS;
        CHECK(cuda_dev->op_moe_fused_ffn(st, *bx, *bl, *bg, *bu, *bd, *bo, mp).is_ok(),
              "cuda op_moe_fused_ffn M=80 IQ3_XXS/IQ4_XS ok");
        CHECK(st.synchronize().is_ok(), "sync moe ok");
        std::vector<float> out_gpu(out_ref.size());
        CHECK(cuda_dev->copy_from_device(out_gpu.data(), *bo, 0u, out_gpu.size() * sizeof(float)).is_ok(), "d2h moe ok");
        double num = 0.0, den = 0.0, dot = 0.0, ng = 0.0;
        for (std::size_t i = 0; i < out_ref.size(); ++i) {
            const double d = out_gpu[i] - out_ref[i];
            num += d * d;
            den += static_cast<double>(out_ref[i]) * out_ref[i];
            dot += static_cast<double>(out_gpu[i]) * out_ref[i];
            ng  += static_cast<double>(out_gpu[i]) * out_gpu[i];
        }
        const double rel_m = std::sqrt(num / (den + 1e-12));
        const double cos_m = dot / (std::sqrt(den * ng) + 1e-12);
        // Verify every 16-token bucket (exercising both wy=0 and wy=1 interleaved tiles!) individually
        double min_tile_cos = 1.0;
        for (uint32_t tb = 0u; tb < M; tb += 16u) {
            const uint32_t te = std::min<uint32_t>(tb + 16u, M);
            double td = 0.0, tr = 0.0, tg = 0.0;
            for (uint32_t t = tb; t < te; ++t) {
                for (uint32_t d = 0u; d < H; ++d) {
                    const double r = out_ref[t * H + d], g = out_gpu[t * H + d];
                    td += r * g; tr += r * r; tg += g * g;
                }
            }
            min_tile_cos = std::min(min_tile_cos, td / (std::sqrt(tr * tg) + 1e-12));
        }
        std::printf("Qwen4Exp cuda:0 op_moe_fused_ffn M=80 (interleaved-wy + LOP3 IQ4_XS + aligned IQ3_XXS) cos=%.5f min_tile_cos=%.5f rel=%.5f\n",
                    cos_m, min_tile_cos, rel_m);
        CHECK(den > 1.0, "op_moe_fused_ffn M=80 non-trivial ref norm");
        CHECK(cos_m > 0.95 && min_tile_cos > 0.93, "op_moe_fused_ffn M=80 NVFP4 per-tile parity");

        // 3b. Verify M=3 PRMT IQ4_XS MoE + pre-quantized Q8_0 shared expert (k_shexp_down_add_q8_0_preq_mb<3>)!
        {
            const uint32_t M3 = 3u, SFF = 256u;
            std::vector<float> sg_f(SFF * H), su_f(SFF * H), sd_f(H * SFF), sgi_f(H);
            uint32_t s3 = 0x517cc1b7u;
            auto rf3 = [&]() { s3 = s3 * 1664525u + 1013904223u; return (static_cast<float>(s3 >> 8u) / 16777216.0f) * 2.0f - 1.0f; };
            for (auto& v : sg_f) v = rf3() * 0.1f;
            for (auto& v : su_f) v = rf3() * 0.1f;
            for (auto& v : sd_f) v = rf3() * 0.1f;
            for (auto& v : sgi_f) v = rf3() * 0.05f;
            auto sg_q = quant_q8_0(sg_f, SFF, H);
            auto su_q = quant_q8_0(su_f, SFF, H);
            auto sd_q = quant_q8_0(sd_f, H, SFF);
            std::vector<float> ref3(M3 * H);
            std::memcpy(ref3.data(), out_ref.data(), M3 * H * sizeof(float));
            for (uint32_t t = 0; t < M3; ++t) {
                float sdot = 0.0f;
                for (uint32_t d = 0; d < H; ++d) sdot += x[t * H + d] * sgi_f[d];
                const float sc = 1.0f / (1.0f + std::exp(-sdot));
                std::vector<float> sa(SFF, 0.0f);
                for (uint32_t r = 0; r < SFF; ++r) {
                    float gv = 0.0f, uv = 0.0f;
                    for (uint32_t d = 0; d < H; ++d) {
                        gv += x[t * H + d] * sg_f[r * H + d];
                        uv += x[t * H + d] * su_f[r * H + d];
                    }
                    sa[r] = (gv / (1.0f + std::exp(-gv))) * uv;
                }
                for (uint32_t d = 0; d < H; ++d) {
                    float dv = 0.0f;
                    for (uint32_t r = 0; r < SFF; ++r) dv += sa[r] * sd_f[d * SFF + r];
                    ref3[t * H + d] += sc * dv;
                }
            }
            auto bsg = upload(sg_q.data(), sg_q.size());
            auto bsu = upload(su_q.data(), su_q.size());
            auto bsd = upload(sd_q.data(), sd_q.size());
            auto bsgi = upload(sgi_f.data(), sgi_f.size() * sizeof(float));
            auto bo3 = upload(nullptr, M3 * H * sizeof(float));
            si::MoeFusedParams mp3 = mp;
            mp3.M = M3;
            mp3.shexp_ff = SFF;
            mp3.shexp_dtype = si::DType::Q8_0;
            CHECK(cuda_dev->op_moe_fused_ffn(st, *bx, *bl, *bg, *bu, *bd, *bo3, mp3,
                                             bsg.get(), bsu.get(), bsd.get(), bsgi.get()).is_ok(),
                  "cuda op_moe_fused_ffn M=3 PRMT IQ4_XS + preq Q8_0 shexp ok");
            CHECK(st.synchronize().is_ok(), "sync moe m3 ok");
            std::vector<float> got3(M3 * H);
            CHECK(cuda_dev->copy_from_device(got3.data(), *bo3, 0u, got3.size() * sizeof(float)).is_ok(), "d2h moe m3 ok");
            double n3 = 0.0, d3 = 0.0;
            for (std::size_t i = 0; i < ref3.size(); ++i) {
                const double df = got3[i] - ref3[i];
                n3 += df * df;
                d3 += static_cast<double>(ref3[i]) * ref3[i];
            }
            const double rel3 = std::sqrt(n3 / (d3 + 1e-12));
            std::printf("Qwen4Exp cuda:0 op_moe_fused_ffn M=3 (PRMT IQ4_XS + preq Q8_0 shexp) rel=%.5f\n", rel3);
            CHECK(rel3 < 0.015, "op_moe_fused_ffn M=3 PRMT IQ4_XS + preq shexp parity");
        }

        // 3c. Verify M=40 (32 <= M < 64) grouped NVFP4 / INT8 MMA MoE parity (reusing M=80 weights/inputs)
        {
            const uint32_t M40 = 40u;
            auto bo40 = upload(nullptr, static_cast<std::size_t>(M40) * H * sizeof(float));
            si::MoeFusedParams mp40 = mp;
            mp40.M = M40;
            CHECK(cuda_dev->op_moe_fused_ffn(st, *bx, *bl, *bg, *bu, *bd, *bo40, mp40).is_ok(),
                  "cuda op_moe_fused_ffn M=40 IQ3_XXS/IQ4_XS ok");
            CHECK(st.synchronize().is_ok(), "sync moe m40 ok");
            std::vector<float> got40(static_cast<std::size_t>(M40) * H);
            CHECK(cuda_dev->copy_from_device(got40.data(), *bo40, 0u, got40.size() * sizeof(float)).is_ok(),
                  "d2h moe m40 ok");
            double dot40 = 0.0, nr40 = 0.0, ng40 = 0.0;
            for (std::size_t i = 0; i < got40.size(); ++i) {
                dot40 += static_cast<double>(got40[i]) * out_ref[i];
                nr40  += static_cast<double>(out_ref[i]) * out_ref[i];
                ng40  += static_cast<double>(got40[i]) * got40[i];
            }
            const double cos40 = dot40 / (std::sqrt(nr40 * ng40) + 1e-12);
            std::printf("Qwen4Exp cuda:0 op_moe_fused_ffn M=40 (grouped M>=32 MMA) cos=%.5f\n", cos40);
            CHECK(cos40 > 0.95, "op_moe_fused_ffn M=40 grouped MMA parity");
        }
    }

    // (d) op_ple_gate_conv_add rolling ConvHist parity across seq_len < hlen (1, 2) and seq_len >= hlen (8)
    {
        const uint32_t H = 128u, HC = 4u, HN = HC * H, wid = 4u, dil = 2u;
        const uint32_t hlen = (wid - 1u) * dil; // 6
        uint32_t sp = 0x243f6a88u;
        auto rfp = [&]() {
            sp = sp * 1664525u + 1013904223u;
            return (static_cast<float>(sp >> 8u) / 16777216.0f) * 2.0f - 1.0f;
        };
        std::vector<float> wk(HN), wq(HN), wc(HN), wconv(HN * wid);
        for (float& v : wk) v = 0.8f + 0.2f * rfp();
        for (float& v : wq) v = 0.8f + 0.2f * rfp();
        for (float& v : wc) v = 0.8f + 0.2f * rfp();
        for (float& v : wconv) v = 0.25f * rfp();

        si::PleState cpu_st{};
        cpu_st.ngram = dil;
        cpu_st.heads = 1u;
        cpu_st.head_dim = 16u;
        cpu_st.hidden_size = H;
        cpu_st.hc_count = HC;
        cpu_st.conv_width = wid;
        cpu_st.dilation = dil;
        cpu_st.eos_token_id = 0;
        cpu_st.reset();
        for (float& v : cpu_st.conv_hist) v = 0.3f * rfp();

        auto bwk   = upload(wk.data(), wk.size() * sizeof(float));
        auto bwq   = upload(wq.data(), wq.size() * sizeof(float));
        auto bwc   = upload(wc.data(), wc.size() * sizeof(float));
        auto bwcv  = upload(wconv.data(), wconv.size() * sizeof(float));
        auto bhist = upload(cpu_st.conv_hist.data(), cpu_st.conv_hist.size() * sizeof(float));

        for (uint32_t seq : {1u, 2u, 8u}) {
            std::vector<float> kp(seq * HN), vp(seq * H), h_cpu(seq * HN);
            for (float& v : kp) v = 0.5f * rfp();
            for (float& v : vp) v = 0.5f * rfp();
            for (float& v : h_cpu) v = 0.5f * rfp();
            std::vector<float> h_gpu_in = h_cpu;

            si::ple_gate_conv_add_f32(cpu_st, seq, kp.data(), vp.data(),
                                      wk.data(), wq.data(), wc.data(), wconv.data(),
                                      1e-6f, /*norm_add_one=*/true, h_cpu.data());

            auto bkp = upload(kp.data(), kp.size() * sizeof(float));
            auto bvp = upload(vp.data(), vp.size() * sizeof(float));
            auto bh  = upload(h_gpu_in.data(), h_gpu_in.size() * sizeof(float));
            const si::PleGpuParams pp{
                .seq_len = seq, .hidden_dim = H, .hc_count = HC,
                .conv_width = wid, .dilation = dil, .rms_eps = 1e-6f, .add_one = true,
            };
            CHECK(cuda_dev->op_ple_gate_conv_add(st, *bkp, *bvp, *bwk, *bwq, *bwc, *bwcv, *bhist, *bh, pp).is_ok(),
                  "cuda op_ple_gate_conv_add ok");
            CHECK(st.synchronize().is_ok(), "sync ple ok");
            std::vector<float> h_gpu(seq * HN), hist_gpu(HN * hlen);
            CHECK(cuda_dev->copy_from_device(h_gpu.data(), *bh, 0u, h_gpu.size() * sizeof(float)).is_ok(), "d2h ple h");
            CHECK(cuda_dev->copy_from_device(hist_gpu.data(), *bhist, 0u, hist_gpu.size() * sizeof(float)).is_ok(),
                  "d2h ple hist");
            double hn_err = 0.0, hn_ref = 0.0, ch_err = 0.0, ch_ref = 0.0;
            for (std::size_t i = 0; i < h_cpu.size(); ++i) {
                const double d = h_gpu[i] - h_cpu[i];
                hn_err += d * d; hn_ref += static_cast<double>(h_cpu[i]) * h_cpu[i];
            }
            for (std::size_t i = 0; i < cpu_st.conv_hist.size(); ++i) {
                const double d = hist_gpu[i] - cpu_st.conv_hist[i];
                ch_err += d * d; ch_ref += static_cast<double>(cpu_st.conv_hist[i]) * cpu_st.conv_hist[i];
            }
            const double rel_h = std::sqrt(hn_err / (hn_ref + 1e-12));
            const double rel_c = std::sqrt(ch_err / (ch_ref + 1e-12));
            std::printf("Qwen4Exp cuda:0 op_ple_gate_conv_add seq=%u (hlen=%u) rel_h=%.6f rel_hist=%.6f\n",
                        seq, hlen, rel_h, rel_c);
            CHECK(rel_h < 1e-4 && rel_c < 1e-4, "op_ple_gate_conv_add rolling ConvHist parity");
        }
    }
}

} // namespace

void test_uma_ple_ram_headroom() {
    constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
    const uint64_t ple_10g   = 10987ULL * 1024ULL * 1024ULL;  // ~10.73 GiB Qwen4-35B IQ4_NL PLE
    const uint64_t trunk_13g = 13260ULL * 1024ULL * 1024ULL;  // ~12.95 GiB Qwen4-35B UD-IQ2_XS trunk
    const uint64_t uma_15g   = 15700ULL * 1024ULL * 1024ULL;  // ~15.33 GiB 780M UMA

    // 1. 32 GiB UMA APU with 20 GiB MemAvailable: MUST keep large PLE as zero-copy mmap
    //    so GPU trunk fits 100% in Regime 1 VRAM instead of spilling 10/40 layers to NVMe!
    CHECK(!si::should_preload_ple_to_ram(ple_10g, 20ULL * kGiB, trunk_13g, uma_15g, true),
          "32 GiB UMA APU must keep 10.73 GiB PLE mmap'd to preserve GPU trunk Regime 1");

    // 2. Discrete GPU (separate VRAM) with 20 GiB free host RAM: still preloads PLE to RAM!
    CHECK(si::should_preload_ple_to_ram(ple_10g, 20ULL * kGiB, trunk_13g, 16ULL * kGiB, false),
          "Discrete GPU with 20 GiB free RAM still preloads 10.73 GiB PLE to host RAM");

    // 3. High-RAM UMA APU (e.g. 128 GiB Strix Halo with 64 GiB free RAM): preloads PLE AND fits GPU trunk!
    CHECK(si::should_preload_ple_to_ram(ple_10g, 64ULL * kGiB, trunk_13g, 96ULL * kGiB, true),
          "High-RAM UMA APU with 64 GiB free RAM preloads PLE to host RAM");

    // 4. Small PLE (<= 64 MiB, e.g. Gemma 4 E2B/E4B or unit tests): always preloads to RAM
    CHECK(si::should_preload_ple_to_ram(32ULL * 1024ULL * 1024ULL, 4ULL * kGiB, trunk_13g, uma_15g, true),
          "Small <= 64 MiB PLE always preloads to RAM on UMA");

    // 5. Discrete GPU Regime 2 (24 GiB trunk > 16 GiB VRAM -> 8 GiB overflow experts need host RAM):
    //    With 20 GiB free RAM, experts MUST get RAM priority over 10.73 GiB PLE!
    CHECK(!si::should_preload_ple_to_ram(ple_10g, 20ULL * kGiB, 24ULL * kGiB, 16ULL * kGiB, false),
          "Discrete GPU Regime 2 must prioritize overflow MoE experts in RAM over PLE");

    // 6. UMA APU Regime 2 (20 GiB trunk > 15.3 GiB UMA -> 4.7 GiB overflow experts need host RAM):
    //    With 28 GiB free RAM (28 < 10.73 + 2 + 20), experts MUST get RAM priority over PLE!
    CHECK(!si::should_preload_ple_to_ram(ple_10g, 28ULL * kGiB, 20ULL * kGiB, uma_15g, true),
          "UMA APU Regime 2 must reserve full trunk (VRAM + RAM experts) over PLE");
}

void test_ple_parallel_gather_parity() {
    // Allocate a >16 MiB F32 PLE table so ple_hash_and_gather_f32 executes its ThreadPool parallel path,
    // and confirm bit-exact parity against single-token sequential gather!
    const uint32_t hd = 64u;
    const uint64_t num_rows = 70000u; // 70000 * 64 * 4 = 17.92 MiB > 16 MiB parallel threshold
    std::vector<float> table_f32(static_cast<std::size_t>(num_rows) * hd);
    for (std::size_t i = 0; i < table_f32.size(); ++i) {
        table_f32[i] = static_cast<float>((i * 2654435761u) & 0xFFFFu) * 1e-4f - 3.0f;
    }
    si::PleTableView tbl{};
    tbl.data = table_f32.data();
    tbl.dtype = si::DType::F32;
    tbl.num_rows = num_rows;
    tbl.row_dim = hd;
    tbl.row_bytes = hd * sizeof(float);

    si::ModelConfig cfg{};
    cfg.hidden_size = 128u;
    cfg.hc_count = 2u;
    cfg.ple_ngram_size = 3u;
    cfg.ple_heads_per_ngram = 2u;
    cfg.ple_conv_kernel = 4u;
    cfg.ple_embed_dim = hd;
    cfg.ple_eos_token_id = 2;

    const std::vector<int64_t> mults = {17, 31, 73};
    const std::vector<int64_t> vsizes = {17000, 17000, 17000, 17000};
    const std::vector<int64_t> offs = {0, 17000, 34000, 51000};
    const std::vector<int32_t> toks = {10, 42, 7, 100, 2, 55, 88, 99, 13, 21, 34, 55, 89, 144, 233, 377};

    si::PleState st_batch{}, st_seq{};
    st_batch.init(cfg);
    st_seq.init(cfg);

    const uint32_t ed = st_batch.embed_dim();
    std::vector<float> out_batch(toks.size() * ed, 0.0f);
    std::vector<float> out_seq(toks.size() * ed, 0.0f);

    si::ple_hash_and_gather_f32(st_batch, tbl, toks, mults, vsizes, offs, out_batch.data());
    for (std::size_t t = 0; t < toks.size(); ++t) {
        si::ple_hash_and_gather_f32(st_seq, tbl, std::span<const int32_t>(&toks[t], 1),
                                    mults, vsizes, offs, out_seq.data() + t * ed);
    }
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < out_batch.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(out_batch[i] - out_seq[i]));
    }
    CHECK(max_diff == 0.0f, "parallel PLE gather bit-exact parity vs sequential");
    CHECK(st_batch.tok_hist == st_seq.tok_hist, "parallel PLE rolling tok_hist parity");
}

static void test_f32_n1_batched_gemm_parity() {
    si::DeviceRegistry reg;
    CHECK(reg.discover().is_ok(), "f32_n1 discover ok");
    si::Device* cuda = nullptr;
    for (si::Device* d : reg.devices()) {
        if (d->info().id.rfind("cuda:", 0) == 0) { cuda = d; break; }
    }
    if (!cuda) return;
    constexpr uint32_t K = 2048u;
    std::vector<float> b(K);
    for (uint32_t k = 0u; k < K; ++k) {
        b[k] = std::sin(static_cast<float>(k) * 0.017f) * 0.25f;
    }
    auto db = cuda->allocate(K * sizeof(float), si::MemDomain::DeviceLocal);
    CHECK(db.is_ok(), "f32_n1 alloc B");
    if (!db) return;
    CHECK(cuda->copy_to_device(**db, 0, b.data(), K * sizeof(float)).is_ok(), "f32_n1 upload B");
    for (uint32_t M : {1u, 3u, 17u, 91u}) {
        std::vector<float> a(static_cast<std::size_t>(M) * K);
        for (std::size_t i = 0; i < a.size(); ++i) {
            a[i] = std::cos(static_cast<float>(i) * 0.013f) * 0.5f;
        }
        auto da = cuda->allocate(a.size() * sizeof(float), si::MemDomain::DeviceLocal);
        auto dc = cuda->allocate(M * sizeof(float), si::MemDomain::DeviceLocal);
        CHECK(da.is_ok() && dc.is_ok(), "f32_n1 alloc A/C");
        if (!da || !dc) return;
        CHECK(cuda->copy_to_device(**da, 0, a.data(), a.size() * sizeof(float)).is_ok(), "f32_n1 upload A");
        for (float beta : {0.0f, 0.35f}) {
            constexpr float alpha = 1.25f;
            std::vector<float> c_init(M);
            for (uint32_t m = 0u; m < M; ++m) c_init[m] = -0.3f + 0.07f * static_cast<float>(m);
            CHECK(cuda->copy_to_device(**dc, 0, c_init.data(), M * sizeof(float)).is_ok(), "f32_n1 upload C");
            CHECK(cuda->op_gemm(cuda->default_stream(), **da, **db, **dc,
                                {.M = M, .N = 1u, .K = K, .trans_b = true,
                                 .alpha = alpha, .beta = beta, .b_dtype = si::DType::F32}).is_ok(),
                  "f32_n1 cuda op_gemm");
            std::vector<float> got(M, 0.0f);
            CHECK(cuda->copy_from_device(got.data(), **dc, 0, M * sizeof(float)).is_ok(), "f32_n1 read C");
            float max_diff = 0.0f;
            for (uint32_t m = 0u; m < M; ++m) {
                double dot = 0.0;
                for (uint32_t k = 0u; k < K; ++k) dot += static_cast<double>(a[static_cast<std::size_t>(m) * K + k]) * b[k];
                const float ref = alpha * static_cast<float>(dot) + (beta != 0.0f ? beta * c_init[m] : 0.0f);
                max_diff = std::max(max_diff, std::fabs(got[m] - ref));
            }
            CHECK(max_diff < 1e-4f, "f32_n1 batched GEMM parity vs FP64 ref");
        }
    }
    std::printf("Qwen4Exp cuda:0 F32 N=1 batched GEMM parity (M=1/3/17/91, beta=0/0.35) OK\n");
}

int main() {
    test_ple_hash_and_conv();
    test_uma_ple_ram_headroom();
    test_ple_parallel_gather_parity();
    test_gdn_qwen4_sigmoid_and_neg_exp();
    test_iq4_xs_lop3_e2m1_mapping();
    test_synthetic_qwen4exp_end_to_end();
    test_cuda_prefill_hc_gdn_moe_parity();
    test_f32_n1_batched_gemm_parity();
    if (g_fails == 0) {
        std::printf("test_qwen4exp: ALL PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "test_qwen4exp: %d FAILURE(S)\n", g_fails);
    return 1;
}
