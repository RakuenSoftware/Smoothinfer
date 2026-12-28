#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "arch/transformer.h"
#include "core/json.h"
#include "hal/registry.h"
#include "model/model_config.h"
#include "plan/planner.h"
#include "runtime/scheduler.h"
#include "server/api.h"

namespace fs = std::filesystem;

namespace {

#define SI_CHECK(cond, msg)                                                                  \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " << (msg) << "\n";  \
            return 1;                                                                        \
        }                                                                                    \
    } while (0)

struct TensorDesc {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<float> data;
};

void write_safetensors(const fs::path& path, const std::vector<TensorDesc>& tensors) {
    std::ostringstream hdr;
    hdr << "{";
    uint64_t off = 0;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        const uint64_t nbytes = static_cast<uint64_t>(t.data.size()) * sizeof(float);
        if (i > 0) hdr << ",";
        hdr << "\"" << t.name << "\":{\"dtype\":\"F32\",\"shape\":[";
        for (std::size_t d = 0; d < t.shape.size(); ++d) {
            if (d > 0) hdr << ",";
            hdr << t.shape[d];
        }
        hdr << "],\"data_offsets\":[" << off << "," << (off + nbytes) << "]}";
        off += nbytes;
    }
    hdr << "}";
    std::string hs = hdr.str();
    while ((hs.size() % 8u) != 0u) hs.push_back(' ');
    const uint64_t hlen = hs.size();
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hs.data(), static_cast<std::streamsize>(hs.size()));
    for (const auto& t : tensors) {
        if (!t.data.empty()) {
            f.write(reinterpret_cast<const char*>(t.data.data()),
                    static_cast<std::streamsize>(t.data.size() * sizeof(float)));
        }
    }
}

void write_text(const fs::path& path, const std::string& txt) {
    fs::create_directories(path.parent_path());
    std::ofstream f(path);
    f << txt;
}

std::vector<float> rand_vec(std::mt19937& rng, std::size_t n, float scale = 0.25f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

std::vector<float> rand_pos_vec(std::mt19937& rng, std::size_t n, float lo = 0.8f, float hi = 1.2f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9f;
    float mx = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

// ============================================================================
// Independent double-precision mathematical reference oracles
// ============================================================================
void ref_rmsnorm(const float* x, const float* w, float* out, uint32_t rows, uint32_t cols, float eps) {
    for (uint32_t r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (uint32_t c = 0; c < cols; ++c) ss += static_cast<double>(x[r * cols + c]) * x[r * cols + c];
        const double inv = 1.0 / std::sqrt(ss / cols + eps);
        for (uint32_t c = 0; c < cols; ++c) {
            out[r * cols + c] = static_cast<float>(x[r * cols + c] * inv * (w ? w[c] : 1.0));
        }
    }
}

void ref_layernorm(const float* x, const float* w, const float* b, float* out, uint32_t rows, uint32_t cols, float eps) {
    for (uint32_t r = 0; r < rows; ++r) {
        double mean = 0.0;
        for (uint32_t c = 0; c < cols; ++c) mean += x[r * cols + c];
        mean /= cols;
        double var = 0.0;
        for (uint32_t c = 0; c < cols; ++c) {
            const double d = x[r * cols + c] - mean;
            var += d * d;
        }
        const double inv = 1.0 / std::sqrt(var / cols + eps);
        for (uint32_t c = 0; c < cols; ++c) {
            double v = (x[r * cols + c] - mean) * inv;
            if (w) v *= w[c];
            if (b) v += b[c];
            out[r * cols + c] = static_cast<float>(v);
        }
    }
}

std::vector<float> ref_linear(const std::vector<float>& x, const std::vector<float>& w,
                              const std::vector<float>* b, uint32_t M, uint32_t N, uint32_t K) {
    std::vector<float> out(static_cast<std::size_t>(M) * N, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            double acc = (b && !b->empty()) ? (*b)[n] : 0.0;
            for (uint32_t k = 0; k < K; ++k) acc += static_cast<double>(x[m * K + k]) * w[n * K + k];
            out[m * N + n] = static_cast<float>(acc);
        }
    }
    return out;
}

void ref_rope_neox(std::vector<float>& x, uint32_t T, uint32_t nh, uint32_t hd, float theta) {
    const uint32_t half = hd / 2u;
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t h = 0; h < nh; ++h) {
            float* v = x.data() + (t * nh + h) * hd;
            for (uint32_t i = 0; i < half; ++i) {
                const double inv_freq = 1.0 / std::pow(static_cast<double>(theta), static_cast<double>(2u * i) / hd);
                const double ang = t * inv_freq;
                const double cs = std::cos(ang), sn = std::sin(ang);
                const double x0 = v[i], x1 = v[i + half];
                v[i]        = static_cast<float>(x0 * cs - x1 * sn);
                v[i + half] = static_cast<float>(x0 * sn + x1 * cs);
            }
        }
    }
}

std::vector<float> ref_sdpa(const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v,
                            uint32_t T, uint32_t nh, uint32_t nkv, uint32_t hd,
                            bool causal, uint32_t sliding_window) {
    std::vector<float> out(static_cast<std::size_t>(T) * nh * hd, 0.0f);
    const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
    const uint32_t rep = nh / nkv;
    for (uint32_t tq = 0; tq < T; ++tq) {
        uint32_t lo = 0, hi = T;
        if (causal) {
            hi = tq + 1u;
            if (sliding_window > 0u && hi > sliding_window) lo = hi - sliding_window;
        } else if (sliding_window > 0u && T > sliding_window) {
            const uint32_t hw = sliding_window / 2u;
            lo = (tq > hw) ? (tq - hw) : 0u;
            hi = std::min<uint32_t>(T, tq + hw + 1u);
        }
        for (uint32_t h = 0; h < nh; ++h) {
            const uint32_t kvh = h / rep;
            const float* qv = q.data() + (tq * nh + h) * hd;
            std::vector<double> sc(hi - lo);
            double mx = -1e30;
            for (uint32_t tk = lo; tk < hi; ++tk) {
                const float* kv = k.data() + (tk * nkv + kvh) * hd;
                double dp = 0.0;
                for (uint32_t d = 0; d < hd; ++d) dp += static_cast<double>(qv[d]) * kv[d];
                dp *= scale;
                sc[tk - lo] = dp;
                mx = std::max(mx, dp);
            }
            double es = 0.0;
            for (double& s : sc) { s = std::exp(s - mx); es += s; }
            float* ov = out.data() + (tq * nh + h) * hd;
            for (uint32_t tk = lo; tk < hi; ++tk) {
                const double pr = sc[tk - lo] / es;
                const float* vv = v.data() + (tk * nkv + kvh) * hd;
                for (uint32_t d = 0; d < hd; ++d) ov[d] += static_cast<float>(pr * vv[d]);
            }
        }
    }
    return out;
}

std::vector<float> ref_l2_norm(std::vector<float> v) {
    double sq = 0.0;
    for (float x : v) sq += static_cast<double>(x) * x;
    const double inv = (sq > 1e-24) ? (1.0 / std::sqrt(sq)) : 1.0;
    for (float& x : v) x = static_cast<float>(x * inv);
    return v;
}

float ref_cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    return static_cast<float>(dot / std::sqrt(na * nb));
}

float ref_gelu_exact(float x) {
    return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475244f));
}

std::vector<si::Device*> collect_test_devices(si::DeviceRegistry& reg) {
    std::vector<si::Device*> out;
    for (si::Device* d : reg.devices()) {
        if (!d) continue;
        if (d->info().backend_name == "cpu" || d->info().backend_name == "vulkan" ||
            d->info().backend_name == "cuda" || d->info().backend_name == "hip") {
            out.push_back(d);
        }
    }
    return out;
}

// ============================================================================
// Synthetic Qwen3 builder (used for Qwen3-Embedding, Jina-Reranker-v3.5, Qwen3-Reranker)
// ============================================================================
struct TinyQwen3Weights {
    uint32_t V = 64, H = 32, FF = 64, L = 2, NH = 4, NKV = 2, HD = 8;
    float eps = 1e-6f, theta = 10000.0f;
    std::vector<uint32_t> layer_sw; // 0 = global, >0 = sliding window
    std::vector<float> embed, out_norm, lm_head;
    struct Layer {
        std::vector<float> anorm, wq, wk, wv, wo, qn, kn, fnorm, fg, fu, fd;
    };
    std::vector<Layer> layers;

    std::vector<float> ref_hidden(const std::vector<int32_t>& toks) const {
        const uint32_t T = static_cast<uint32_t>(toks.size());
        std::vector<float> h(static_cast<std::size_t>(T) * H, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            std::memcpy(h.data() + t * H, embed.data() + static_cast<std::size_t>(toks[t]) * H, H * sizeof(float));
        }
        for (uint32_t l = 0; l < L; ++l) {
            const auto& ly = layers[l];
            std::vector<float> xn(T * H);
            ref_rmsnorm(h.data(), ly.anorm.data(), xn.data(), T, H, eps);
            auto q = ref_linear(xn, ly.wq, nullptr, T, NH * HD, H);
            auto k = ref_linear(xn, ly.wk, nullptr, T, NKV * HD, H);
            auto v = ref_linear(xn, ly.wv, nullptr, T, NKV * HD, H);
            ref_rmsnorm(q.data(), ly.qn.data(), q.data(), T * NH, HD, eps);
            ref_rmsnorm(k.data(), ly.kn.data(), k.data(), T * NKV, HD, eps);
            ref_rope_neox(q, T, NH, HD, theta);
            ref_rope_neox(k, T, NKV, HD, theta);
            const uint32_t sw = (l < layer_sw.size()) ? layer_sw[l] : 0u;
            auto ao = ref_sdpa(q, k, v, T, NH, NKV, HD, true, sw);
            auto po = ref_linear(ao, ly.wo, nullptr, T, H, NH * HD);
            for (std::size_t i = 0; i < h.size(); ++i) h[i] += po[i];

            ref_rmsnorm(h.data(), ly.fnorm.data(), xn.data(), T, H, eps);
            auto g = ref_linear(xn, ly.fg, nullptr, T, FF, H);
            auto u = ref_linear(xn, ly.fu, nullptr, T, FF, H);
            std::vector<float> act(T * FF);
            for (std::size_t i = 0; i < act.size(); ++i) {
                const double sig = 1.0 / (1.0 + std::exp(-static_cast<double>(g[i])));
                act[i] = static_cast<float>(g[i] * sig * u[i]);
            }
            auto dn = ref_linear(act, ly.fd, nullptr, T, H, FF);
            for (std::size_t i = 0; i < h.size(); ++i) h[i] += dn[i];
        }
        std::vector<float> out(T * H);
        ref_rmsnorm(h.data(), out_norm.data(), out.data(), T, H, eps);
        return out;
    }
};

TinyQwen3Weights make_tiny_qwen3(uint32_t seed, uint32_t L, bool with_lm_head,
                                 std::vector<uint32_t> sw = {}) {
    std::mt19937 rng(seed);
    TinyQwen3Weights w;
    w.L = L;
    w.layer_sw = std::move(sw);
    w.embed = rand_vec(rng, w.V * w.H);
    w.out_norm = rand_pos_vec(rng, w.H);
    if (with_lm_head) w.lm_head = rand_vec(rng, w.V * w.H);
    w.layers.resize(L);
    for (uint32_t l = 0; l < L; ++l) {
        auto& ly = w.layers[l];
        ly.anorm = rand_pos_vec(rng, w.H);
        ly.wq = rand_vec(rng, (w.NH * w.HD) * w.H);
        ly.wk = rand_vec(rng, (w.NKV * w.HD) * w.H);
        ly.wv = rand_vec(rng, (w.NKV * w.HD) * w.H);
        ly.wo = rand_vec(rng, w.H * (w.NH * w.HD));
        ly.qn = rand_pos_vec(rng, w.HD);
        ly.kn = rand_pos_vec(rng, w.HD);
        ly.fnorm = rand_pos_vec(rng, w.H);
        ly.fg = rand_vec(rng, w.FF * w.H);
        ly.fu = rand_vec(rng, w.FF * w.H);
        ly.fd = rand_vec(rng, w.H * w.FF);
    }
    return w;
}

std::vector<TensorDesc> qwen3_tensors(const TinyQwen3Weights& w) {
    std::vector<TensorDesc> ts;
    ts.push_back({"model.embed_tokens.weight", {w.V, w.H}, w.embed});
    ts.push_back({"model.norm.weight", {w.H}, w.out_norm});
    if (!w.lm_head.empty()) ts.push_back({"lm_head.weight", {w.V, w.H}, w.lm_head});
    for (uint32_t l = 0; l < w.L; ++l) {
        const auto& ly = w.layers[l];
        const std::string p = "model.layers." + std::to_string(l) + ".";
        ts.push_back({p + "input_layernorm.weight", {w.H}, ly.anorm});
        ts.push_back({p + "self_attn.q_proj.weight", {w.NH * w.HD, w.H}, ly.wq});
        ts.push_back({p + "self_attn.k_proj.weight", {w.NKV * w.HD, w.H}, ly.wk});
        ts.push_back({p + "self_attn.v_proj.weight", {w.NKV * w.HD, w.H}, ly.wv});
        ts.push_back({p + "self_attn.o_proj.weight", {w.H, w.NH * w.HD}, ly.wo});
        ts.push_back({p + "self_attn.q_norm.weight", {w.HD}, ly.qn});
        ts.push_back({p + "self_attn.k_norm.weight", {w.HD}, ly.kn});
        ts.push_back({p + "post_attention_layernorm.weight", {w.H}, ly.fnorm});
        ts.push_back({p + "mlp.gate_proj.weight", {w.FF, w.H}, ly.fg});
        ts.push_back({p + "mlp.up_proj.weight", {w.FF, w.H}, ly.fu});
        ts.push_back({p + "mlp.down_proj.weight", {w.H, w.FF}, ly.fd});
    }
    return ts;
}

void write_basic_tokenizer(const fs::path& dir, const std::vector<std::string>& extra_specials = {}) {
    std::vector<std::string> vocab = {
        "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>",
        "yes", "no", "paris", "france", "berlin", "germany", "capital", "cat", "dog",
        " ", "\n", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
        "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
        "0", "1", "2", "3", "4", "5", ":", "<", ">", "/", "\"", "=", ".", ",", "?", "-"
    };
    for (const auto& sp : extra_specials) vocab.push_back(sp);
    while (vocab.size() < 64) vocab.push_back("tok_" + std::to_string(vocab.size()));
    std::ostringstream tj;
    tj << R"({"model":{"type":"BPE","vocab":{)";
    for (std::size_t i = 0; i < vocab.size(); ++i) {
        if (i > 0) tj << ",";
        std::string esc;
        for (char c : vocab[i]) {
            if (c == '"') esc += "\\\"";
            else if (c == '\\') esc += "\\\\";
            else if (c == '\n') esc += "\\n";
            else esc.push_back(c);
        }
        tj << "\"" << esc << "\":" << i;
    }
    tj << R"(},"merges":[]},"added_tokens":[)";
    bool first = true;
    for (std::size_t i = 0; i < vocab.size(); ++i) {
        if (vocab[i].size() >= 3 && vocab[i].front() == '<' && vocab[i].back() == '>') {
            if (!first) tj << ",";
            first = false;
            tj << R"({"id":)" << i << R"(,"content":")" << vocab[i] << R"(","special":true})";
        }
    }
    tj << "]}";
    write_text(dir / "tokenizer.json", tj.str());
}

// Minimal GGUF v3 writer for testing qwen3.pooling_type = 3 (Last)
void write_u32(std::ofstream& f, uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
void write_u64(std::ofstream& f, uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); }
void write_f32(std::ofstream& f, float v)    { f.write(reinterpret_cast<const char*>(&v), 4); }
void write_gstr(std::ofstream& f, const std::string& s) {
    write_u64(f, s.size());
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void write_qwen3_embed_gguf(const fs::path& path) {
    std::ofstream f(path, std::ios::binary);
    f.write("GGUF", 4);
    write_u32(f, 3); // version
    write_u64(f, 0); // tensors
    write_u64(f, 8); // kv pairs
    auto kv_str = [&](const std::string& k, const std::string& v) { write_gstr(f, k); write_u32(f, 8); write_gstr(f, v); };
    auto kv_u32 = [&](const std::string& k, uint32_t v)           { write_gstr(f, k); write_u32(f, 4); write_u32(f, v); };
    auto kv_f32 = [&](const std::string& k, float v)              { write_gstr(f, k); write_u32(f, 6); write_f32(f, v); };
    kv_str("general.architecture", "qwen3");
    kv_str("general.name", "Qwen3-Embedding-8B");
    kv_u32("qwen3.block_count", 36);
    kv_u32("qwen3.embedding_length", 4096);
    kv_u32("qwen3.feed_forward_length", 12288);
    kv_u32("qwen3.attention.head_count", 32);
    kv_u32("qwen3.attention.head_count_kv", 8);
    kv_u32("qwen3.pooling_type", 3); // Last-token pooling!
    (void)kv_f32;
}

// ============================================================================
// Test 1: Qwen3-Embedding-8B style (Last-token pooling, auto-EOS, MRL dimensions,
//         PoolingType::None multi-vector, missing lm_head, GGUF pooling_type=3)
// ============================================================================
int test_qwen3_embedding(const fs::path& tmp, const std::vector<si::Device*>& devs) {
    const fs::path dir = tmp / "Qwen3-Embedding-8B-tiny";
    fs::create_directories(dir / "1_Pooling");
    const auto w = make_tiny_qwen3(101, 2, /*with_lm_head=*/false);
    write_safetensors(dir / "model.safetensors", qwen3_tensors(w));
    write_basic_tokenizer(dir);
    write_text(dir / "config.json", R"({
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 8, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
        "eos_token_id": 0, "bos_token_id": 1, "tie_word_embeddings": false
    })");
    write_text(dir / "modules.json", R"([
        {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
        {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
        {"idx": 2, "name": "2", "path": "", "type": "sentence_transformers.models.Normalize"}
    ])");
    write_text(dir / "1_Pooling/config.json", R"({
        "word_embedding_dimension": 32,
        "pooling_mode_cls_token": false,
        "pooling_mode_mean_tokens": false,
        "pooling_mode_lasttoken": true
    })");

    auto ar_or = si::load_model_archive(dir.string());
    SI_CHECK(ar_or.is_ok(), "Qwen3-Embedding load_model_archive failed: " + ar_or.status().to_string());
    const auto& cfg = (*ar_or)->config;
    SI_CHECK(cfg.is_encoder_only, "Qwen3-Embedding must set is_encoder_only");
    SI_CHECK(cfg.pooling_type == si::ModelConfig::PoolingType::Last, "Qwen3-Embedding must detect PoolingType::Last");
    SI_CHECK(cfg.append_eos_for_embed, "Qwen3-Embedding must enable append_eos_for_embed");
    SI_CHECK(!cfg.tie_word_embeddings, "Qwen3-Embedding without lm_head must not force tie_word_embeddings");

    const std::vector<int32_t> toks = {7, 8, 11}; // EOS=0 will be auto-appended!
    std::vector<int32_t> toks_eos = toks;
    toks_eos.push_back(0);
    const auto ref_h = w.ref_hidden(toks_eos);
    const std::size_t last_off = (toks_eos.size() - 1u) * w.H;
    const std::vector<float> ref_raw_last(ref_h.begin() + last_off, ref_h.begin() + last_off + w.H);
    const auto ref_full = ref_l2_norm(ref_raw_last);
    const auto ref_mrl8 = ref_l2_norm(std::vector<float>(ref_raw_last.begin(), ref_raw_last.begin() + 8));

    for (si::Device* d : devs) {
        auto plan_or = si::PlacementPlanner::plan((*ar_or)->config, {d});
        SI_CHECK(plan_or.is_ok(), "Qwen3-Embedding plan failed on " + d->info().id);
        auto m_or = si::TransformerModel::load(**ar_or, *plan_or, 64);
        SI_CHECK(m_or.is_ok(), "Qwen3-Embedding load failed on " + d->info().id + ": " + m_or.status().to_string());
        auto& m = **m_or;

        // 1. Default embed() -> Last-token + auto-EOS + L2 norm
        auto e_or = m.embed(toks);
        SI_CHECK(e_or.is_ok(), "Qwen3-Embedding embed() failed on " + d->info().id);
        const float diff = max_abs_diff(*e_or, ref_full);
        SI_CHECK(diff < 1e-4f, "Qwen3-Embedding oracle mismatch on " + d->info().id + ": " + std::to_string(diff));

        // 2. Matryoshka (MRL) dimensions=8 BEFORE L2 norm
        si::TransformerModel::EmbedOptions mrl_opts;
        mrl_opts.dimensions = 8;
        auto mrl_or = m.embed_ex(toks, mrl_opts);
        SI_CHECK(mrl_or.is_ok() && mrl_or->embedding.size() == 8u, "Qwen3-Embedding MRL failed");
        const float mrl_diff = max_abs_diff(mrl_or->embedding, ref_mrl8);
        SI_CHECK(mrl_diff < 1e-4f, "Qwen3-Embedding MRL mismatch: " + std::to_string(mrl_diff));
        double sq = 0.0;
        for (float v : mrl_or->embedding) sq += static_cast<double>(v) * v;
        SI_CHECK(std::fabs(sq - 1.0) < 1e-4, "MRL embedding must be unit-normalized after truncation");

        // 3. PoolingType::None -> per-token multi-vector embeddings
        si::TransformerModel::EmbedOptions mv_opts;
        mv_opts.pooling = si::ModelConfig::PoolingType::None;
        auto mv_or = m.embed_ex(toks, mv_opts);
        SI_CHECK(mv_or.is_ok() && mv_or->token_embeddings.size() == toks_eos.size(), "Multi-vector pooling failed");
        SI_CHECK(max_abs_diff(mv_or->token_embeddings.back(), ref_full) < 1e-4f, "Multi-vector last token mismatch");

        // 4. Packed multi-sequence embed_batch_ex parity (Last, Mean, None + multi-chunk split!)
        const float btol = (d->info().id.rfind("cuda:", 0) == 0) ? 2.5e-3f : 1e-4f;
        const std::vector<std::vector<int32_t>> bseqs = {
            toks, {4, 7, 11}, {5, 6, 8, 9, 10, 12}, {3, 14, 15, 16, 17}, {6, 9}
        };
        float b_last_d = 0.0f, b_mean_d = 0.0f, b_none_d = 0.0f, b_mc_d = 0.0f;
        for (auto pm : {si::ModelConfig::PoolingType::Last, si::ModelConfig::PoolingType::Mean, si::ModelConfig::PoolingType::None}) {
            si::TransformerModel::EmbedOptions bo;
            bo.pooling = pm;
            if (pm == si::ModelConfig::PoolingType::Last) bo.dimensions = 8;
            auto bat = m.embed_batch_ex(bseqs, bo);
            SI_CHECK(bat.is_ok() && bat->size() == bseqs.size(), "Qwen3 embed_batch_ex failed");
            for (std::size_t i = 0; i < bseqs.size(); ++i) {
                auto seq = m.embed_ex(bseqs[i], bo);
                SI_CHECK(seq.is_ok(), "Qwen3 sequential embed_ex failed");
                if (pm == si::ModelConfig::PoolingType::None) {
                    SI_CHECK((*bat)[i].token_embeddings.size() == seq->token_embeddings.size(), "Qwen3 batch None token count mismatch");
                    for (std::size_t t = 0; t < seq->token_embeddings.size(); ++t) {
                        b_none_d = std::max(b_none_d, max_abs_diff((*bat)[i].token_embeddings[t], seq->token_embeddings[t]));
                    }
                } else {
                    const float md = max_abs_diff((*bat)[i].embedding, seq->embedding);
                    if (pm == si::ModelConfig::PoolingType::Last) b_last_d = std::max(b_last_d, md);
                    else b_mean_d = std::max(b_mean_d, md);
                }
            }
        }
        // Multi-chunk split verification (forces 3 packed chunks!)
        setenv("SI_RERANK_BATCH_TOKENS", "10", 1);
        auto bat_mc = m.embed_batch_ex(bseqs);
        unsetenv("SI_RERANK_BATCH_TOKENS");
        SI_CHECK(bat_mc.is_ok() && bat_mc->size() == bseqs.size(), "Qwen3 multi-chunk embed_batch_ex failed");
        for (std::size_t i = 0; i < bseqs.size(); ++i) {
            auto seq = m.embed_ex(bseqs[i]);
            SI_CHECK(seq.is_ok(), "Qwen3 seq failed");
            b_mc_d = std::max(b_mc_d, max_abs_diff((*bat_mc)[i].embedding, seq->embedding));
        }
        SI_CHECK(b_last_d < btol && b_mean_d < btol && b_none_d < btol && b_mc_d < btol,
                 "Qwen3 embed_batch_ex parity mismatch on " + d->info().id);

        // 5. Calling forward() without lm_head returns crisp error (no crash)
        auto fwd_or = m.forward(toks, 0);
        SI_CHECK(!fwd_or.is_ok(), "forward() on encoder-only model without lm_head should return error");

        std::cout << "  [OK] Qwen3-Embedding (" << d->info().id << "): full_diff=" << diff
                  << " mrl8_diff=" << mrl_diff << " batch(last=" << b_last_d << ",mean=" << b_mean_d
                  << ",none=" << b_none_d << ",mchunk=" << b_mc_d << ")\n";
    }

    // 5. Verify GGUF qwen3.pooling_type = 3 parsing
    const fs::path gpath = tmp / "qwen3-embed-8b.gguf";
    write_qwen3_embed_gguf(gpath);
    auto gar_or = si::load_model_archive(gpath.string());
    SI_CHECK(gar_or.is_ok(), "GGUF qwen3.pooling_type load failed");
    SI_CHECK((*gar_or)->config.pooling_type == si::ModelConfig::PoolingType::Last, "GGUF pooling_type=3 must map to Last");
    SI_CHECK((*gar_or)->config.is_encoder_only && (*gar_or)->config.append_eos_for_embed, "GGUF Qwen3-Embedding flags mismatch");
    std::cout << "  [OK] GGUF Qwen3-Embedding-8B pooling_type=3 metadata parsed\n";
    return 0;
}

// ============================================================================
// Test 2: Jina Reranker v3.5 (Qwen3 + 3L2G SWA/Global + sibling projector.safetensors + LBNL)
// ============================================================================
int test_jina_reranker_v35(const fs::path& tmp, const std::vector<si::Device*>& devs) {
    const fs::path dir = tmp / "jina-reranker-v3.5-tiny";
    fs::create_directories(dir);
    // 5 layers in exact 3L2G pattern: [SWA, SWA, SWA, FULL, FULL] with sliding_window = 4
    const auto w = make_tiny_qwen3(202, 5, /*with_lm_head=*/false, {4, 4, 4, 0, 0});
    write_safetensors(dir / "model.safetensors", qwen3_tensors(w));

    // Sibling projector.safetensors: 32 -> 16 -> 16 (ReLU, no bias, exact Jina v3.5 layout!)
    std::mt19937 prng(2025);
    const uint32_t P_HID = 16, P_OUT = 16;
    const auto p0 = rand_vec(prng, P_HID * w.H, 0.35f);
    const auto p2 = rand_vec(prng, P_OUT * P_HID, 0.35f);
    write_safetensors(dir / "projector.safetensors", {
        {"0.weight", {P_HID, w.H}, p0},
        {"2.weight", {P_OUT, P_HID}, p2},
    });
    write_basic_tokenizer(dir, {"<|embed_token|>", "<|rerank_token|>"});
    write_text(dir / "config.json", R"({
        "architectures": ["JinaForRanking"],
        "model_type": "qwen3",
        "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
        "num_hidden_layers": 5, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 8, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
        "sliding_window": 4,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention", "full_attention"],
        "tie_word_embeddings": false
    })");

    auto ar_or = si::load_model_archive(dir.string());
    SI_CHECK(ar_or.is_ok(), "Jina Reranker v3.5 load_model_archive failed: " + ar_or.status().to_string());
    const auto& cfg = (*ar_or)->config;
    SI_CHECK(cfg.has_jina_projector, "Jina Reranker v3.5 must auto-load sibling projector.safetensors");
    SI_CHECK(cfg.rerank_mode == si::ModelConfig::RerankMode::JinaLbnl, "Jina Reranker v3.5 must select JinaLbnl");
    SI_CHECK(cfg.layer_window(0) == 4 && cfg.layer_window(2) == 4 && cfg.layer_window(3) == 0 && cfg.layer_window(4) == 0,
             "Jina Reranker v3.5 3L2G SWA/Global layer_types schedule mismatch");

    // Token-level LBNL oracle test (seq_len=10 > sliding_window=4 so SWA is genuinely exercised!)
    const std::vector<int32_t> seq = {1, 7, 8, 57, 9, 10, 57, 12, 57, 58};
    const std::vector<uint32_t> dpos = {3, 6, 8};
    const uint32_t qpos = 9;
    const auto ref_h = w.ref_hidden(seq);
    auto ref_proj = [&](uint32_t pos) {
        std::vector<float> x(ref_h.begin() + pos * w.H, ref_h.begin() + (pos + 1u) * w.H);
        auto mid = ref_linear(x, p0, nullptr, 1, P_HID, w.H);
        for (float& v : mid) v = std::max(0.0f, v);
        return ref_linear(mid, p2, nullptr, 1, P_OUT, P_HID);
    };
    const auto rq = ref_proj(qpos);
    std::vector<float> ref_scores;
    for (uint32_t dp : dpos) ref_scores.push_back(ref_cosine(rq, ref_proj(dp)));

    for (si::Device* d : devs) {
        auto plan_or = si::PlacementPlanner::plan((*ar_or)->config, {d});
        SI_CHECK(plan_or.is_ok(), "Jina Reranker v3.5 plan failed");
        auto m_or = si::TransformerModel::load(**ar_or, *plan_or, 1024);
        SI_CHECK(m_or.is_ok(), "Jina Reranker v3.5 load failed: " + m_or.status().to_string());
        auto& m = **m_or;

        auto sc_or = m.rerank_jina_lbnl_tokens(seq, dpos, qpos);
        SI_CHECK(sc_or.is_ok(), "rerank_jina_lbnl_tokens failed on " + d->info().id);
        const float diff = max_abs_diff(*sc_or, ref_scores);
        SI_CHECK(diff < 1e-4f, "Jina Reranker v3.5 LBNL oracle mismatch on " + d->info().id + ": " + std::to_string(diff));

        // Full string-level rerank() with real <|embed_token|>/<|rerank_token|> + sanitization + multi-block chunking
        auto rr_or = m.rerank("capital france", {"paris <|embed_token|>france", "berlin germany", "cat dog"});
        SI_CHECK(rr_or.is_ok() && rr_or->results.size() == 3u, "Jina Reranker v3.5 string rerank failed: " + rr_or.status().to_string());
        SI_CHECK(rr_or->results[0].score >= rr_or->results[1].score &&
                 rr_or->results[1].score >= rr_or->results[2].score, "Results must be sorted descending");
        si::TransformerModel::RerankOptions ro_chunk;
        ro_chunk.max_length = 220;
        auto rrc_or = m.rerank("capital france", {"paris france", "berlin germany", "cat dog"}, ro_chunk);
        SI_CHECK(rrc_or.is_ok() && rrc_or->results.size() == 3u, "Jina Reranker v3.5 chunked rerank failed: " + rrc_or.status().to_string());
        std::cout << "  [OK] Jina-Reranker-v3.5 3L2G+LBNL (" << d->info().id << "): score_diff=" << diff << "\n";
    }
    return 0;
}

// ============================================================================
// Test 3: Qwen3-Reranker-8B style (yes/no logit sigmoid scoring + descending sort)
// ============================================================================
int test_qwen3_reranker(const fs::path& tmp, const std::vector<si::Device*>& devs) {
    const fs::path dir = tmp / "Qwen3-Reranker-8B-tiny";
    fs::create_directories(dir);
    const auto w = make_tiny_qwen3(303, 2, /*with_lm_head=*/true);
    write_safetensors(dir / "model.safetensors", qwen3_tensors(w));
    write_basic_tokenizer(dir);
    write_text(dir / "config.json", R"({
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 8, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
        "eos_token_id": 0, "bos_token_id": 1, "tie_word_embeddings": false
    })");

    auto ar_or = si::load_model_archive(dir.string());
    SI_CHECK(ar_or.is_ok(), "Qwen3-Reranker load_model_archive failed");
    SI_CHECK((*ar_or)->config.rerank_mode == si::ModelConfig::RerankMode::QwenYesNo,
             "Qwen3-Reranker must auto-detect QwenYesNo mode");

    const std::string query = "capital france";
    const std::vector<std::string> docs = {"paris france", "berlin germany"};
    const std::string inst = "retrieve relevant passages";

    // Build exact reference scores using tokenizer + oracle
    si::Tokenizer tok((*ar_or)->tokenizer);
    const int32_t yes_id = tok.token_to_id("yes");
    const int32_t no_id = tok.token_to_id("no");
    SI_CHECK(yes_id == 5 && no_id == 6, "Expected yes=5, no=6 in tokenizer");
    std::vector<float> ref_scores(docs.size());
    std::vector<float> ref_raw(docs.size());
    for (std::size_t i = 0; i < docs.size(); ++i) {
        std::string prompt =
            "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
            "<|im_start|>user\n<Instruct>: " + inst + "\n<Query>: " + query + "\n<Document>: " + docs[i] +
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        auto ids = tok.encode(prompt, false);
        auto rh = w.ref_hidden(ids);
        std::vector<float> last_h(rh.begin() + (ids.size() - 1u) * w.H, rh.end());
        auto lg = ref_linear(last_h, w.lm_head, nullptr, 1, w.V, w.H);
        const double d = static_cast<double>(lg[yes_id]) - static_cast<double>(lg[no_id]);
        ref_raw[i] = static_cast<float>(d);
        ref_scores[i] = static_cast<float>(1.0 / (1.0 + std::exp(-d)));
    }

    for (si::Device* d : devs) {
        auto plan_or = si::PlacementPlanner::plan((*ar_or)->config, {d});
        auto m_or = si::TransformerModel::load(**ar_or, *plan_or, 1024);
        SI_CHECK(m_or.is_ok(), "Qwen3-Reranker load failed on " + d->info().id);
        si::TransformerModel::RerankOptions ro;
        ro.instruction = inst;
        auto rr_or = (*m_or)->rerank(query, docs, ro);
        SI_CHECK(rr_or.is_ok() && rr_or->results.size() == 2u, "Qwen3-Reranker rerank failed: " + rr_or.status().to_string());
        float max_d = 0.0f, max_raw_d = 0.0f;
        for (const auto& item : rr_or->results) {
            max_d = std::max(max_d, std::fabs(item.score - ref_scores[item.index]));
            max_raw_d = std::max(max_raw_d, std::fabs(item.raw_score - ref_raw[item.index]));
        }
        SI_CHECK(max_d < 1e-4f, "Qwen3-Reranker yes/no oracle mismatch on " + d->info().id + ": " + std::to_string(max_d));
        SI_CHECK(max_raw_d < 1e-3f, "Qwen3-Reranker raw_score mismatch on " + d->info().id + ": " + std::to_string(max_raw_d));
        SI_CHECK(rr_or->results[0].score >= rr_or->results[1].score, "Qwen3-Reranker must sort descending");

        // Verify raw_scores mode (apply_sigmoid = false) returns unsaturated raw log-odds directly in score
        ro.apply_sigmoid = false;
        auto rraw_or = (*m_or)->rerank(query, docs, ro);
        SI_CHECK(rraw_or.is_ok() && rraw_or->results.size() == 2u, "Qwen3-Reranker raw_scores failed");
        for (const auto& item : rraw_or->results) {
            SI_CHECK(std::fabs(item.score - ref_raw[item.index]) < 1e-3f, "raw_scores must return raw log-odds");
            SI_CHECK(std::fabs(item.score - item.raw_score) < 1e-6f, "score must equal raw_score when apply_sigmoid=false");
        }
        // Verify 11-document varying-length single-sweep packed batching + multi-chunk batching
        // against exact mathematical oracle AND against sequential fallback (SI_DISABLE_RERANK_BATCH=1)!
        const std::vector<std::string> docs11 = {
            "paris france",
            "berlin germany",
            "paris is the capital of france in europe",
            "tokyo japan",
            "france capital city paris river seine",
            "london uk",
            "madrid spain",
            "rome italy ancient history",
            "paris france capital",
            "lisbon portugal",
            "vienna austria music"
        };
        std::vector<float> ref_raw11(docs11.size());
        for (std::size_t i = 0; i < docs11.size(); ++i) {
            std::string prompt =
                "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
                "<|im_start|>user\n<Instruct>: " + inst + "\n<Query>: " + query + "\n<Document>: " + docs11[i] +
                "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
            auto ids = tok.encode(prompt, false);
            auto rh = w.ref_hidden(ids);
            std::vector<float> last_h(rh.begin() + (ids.size() - 1u) * w.H, rh.end());
            auto lg = ref_linear(last_h, w.lm_head, nullptr, 1, w.V, w.H);
            ref_raw11[i] = static_cast<float>(static_cast<double>(lg[yes_id]) - static_cast<double>(lg[no_id]));
        }
        ro.apply_sigmoid = false;
        unsetenv("SI_DISABLE_RERANK_BATCH");
        setenv("SI_RERANK_BATCH_TOKENS", "4096", 1);
        auto b11_or = (*m_or)->rerank(query, docs11, ro);
        SI_CHECK(b11_or.is_ok() && b11_or->results.size() == 11u, "Qwen3-Reranker 11-doc single-sweep batch failed");
        float max_b11 = 0.0f;
        for (const auto& item : b11_or->results) {
            max_b11 = std::max(max_b11, std::fabs(item.raw_score - ref_raw11[item.index]));
        }
        SI_CHECK(max_b11 < 1e-3f, "Qwen3-Reranker 11-doc batched oracle mismatch on " + d->info().id + ": " + std::to_string(max_b11));

        // Force multi-chunk batching (small token budget -> multiple packed chunks)
        setenv("SI_RERANK_BATCH_TOKENS", "96", 1);
        auto mc11_or = (*m_or)->rerank(query, docs11, ro);
        SI_CHECK(mc11_or.is_ok() && mc11_or->results.size() == 11u, "Qwen3-Reranker 11-doc multi-chunk batch failed");
        float max_mc11 = 0.0f;
        for (const auto& item : mc11_or->results) {
            max_mc11 = std::max(max_mc11, std::fabs(item.raw_score - ref_raw11[item.index]));
        }
        SI_CHECK(max_mc11 < 1e-3f, "Qwen3-Reranker 11-doc multi-chunk mismatch on " + d->info().id + ": " + std::to_string(max_mc11));

        // Verify sequential fallback matches batched 11-doc scores
        unsetenv("SI_RERANK_BATCH_TOKENS");
        setenv("SI_DISABLE_RERANK_BATCH", "1", 1);
        auto seq11_or = (*m_or)->rerank(query, docs11, ro);
        unsetenv("SI_DISABLE_RERANK_BATCH");
        SI_CHECK(seq11_or.is_ok() && seq11_or->results.size() == 11u, "Qwen3-Reranker 11-doc sequential fallback failed");
        std::vector<float> by_idx_b(11), by_idx_s(11);
        for (const auto& it : b11_or->results) by_idx_b[it.index] = it.raw_score;
        for (const auto& it : seq11_or->results) by_idx_s[it.index] = it.raw_score;
        float batch_vs_seq = 0.0f;
        for (std::size_t i = 0; i < 11u; ++i) batch_vs_seq = std::max(batch_vs_seq, std::fabs(by_idx_b[i] - by_idx_s[i]));
        SI_CHECK(batch_vs_seq < 1e-3f, "Batched vs sequential rerank mismatch on " + d->info().id + ": " + std::to_string(batch_vs_seq));

        std::cout << "  [OK] Qwen3-Reranker yes/no + raw_scores + 11-doc single-sweep batch (" << d->info().id
                  << "): max_diff=" << max_d << " raw11=" << max_b11 << " mchunk=" << max_mc11
                  << " vs_seq=" << batch_vs_seq << "\n";
    }
    return 0;
}

// ============================================================================
// Test 4: Jina Embeddings v3 (Bidirectional XLM-RoBERTa + RoPE + Post-LN +
//         mixer.Wqkv + [up,gate] mlp.gated_layers + inline multi-task LoRA!)
// ============================================================================
int test_jina_embeddings_v3(const fs::path& tmp, const std::vector<si::Device*>& devs) {
    const fs::path dir = tmp / "jina-embeddings-v3-tiny";
    fs::create_directories(dir);
    std::mt19937 rng(404);
    const uint32_t V = 64, H = 32, FF = 48, NH = 4, HD = 8, NTASKS = 2, RANK = 4;
    const float eps = 1e-5f, theta = 20000.0f;

    auto emb = rand_vec(rng, V * H);
    auto eln_w = rand_pos_vec(rng, H), eln_b = rand_vec(rng, H, 0.1f);
    auto wqkv = rand_vec(rng, (3 * H) * H), bqkv = rand_vec(rng, 3 * H, 0.1f);
    auto wqkv_la = rand_vec(rng, NTASKS * RANK * H, 0.3f);
    auto wqkv_lb = rand_vec(rng, NTASKS * (3 * H) * RANK, 0.3f);
    auto wo = rand_vec(rng, H * H), bo = rand_vec(rng, H, 0.1f);
    auto n1_w = rand_pos_vec(rng, H), n1_b = rand_vec(rng, H, 0.1f);
    auto gu = rand_vec(rng, (2 * FF) * H), bgu = rand_vec(rng, 2 * FF, 0.1f); // [up, gate] order!
    auto gu_la = rand_vec(rng, NTASKS * RANK * H, 0.3f);
    auto gu_lb = rand_vec(rng, NTASKS * (2 * FF) * RANK, 0.3f);
    auto fdn = rand_vec(rng, H * FF), bfdn = rand_vec(rng, H, 0.1f);
    auto n2_w = rand_pos_vec(rng, H), n2_b = rand_vec(rng, H, 0.1f);

    write_safetensors(dir / "model.safetensors", {
        {"roberta.embeddings.word_embeddings.weight", {V, H}, emb},
        {"roberta.emb_ln.weight", {H}, eln_w},
        {"roberta.emb_ln.bias", {H}, eln_b},
        {"roberta.encoder.layers.0.mixer.Wqkv.parametrizations.weight.original", {3 * H, H}, wqkv},
        {"roberta.encoder.layers.0.mixer.Wqkv.bias", {3 * H}, bqkv},
        {"roberta.encoder.layers.0.mixer.Wqkv.parametrizations.weight.0.lora_A", {NTASKS, RANK, H}, wqkv_la},
        {"roberta.encoder.layers.0.mixer.Wqkv.parametrizations.weight.0.lora_B", {NTASKS, 3 * H, RANK}, wqkv_lb},
        {"roberta.encoder.layers.0.mixer.out_proj.parametrizations.weight.original", {H, H}, wo},
        {"roberta.encoder.layers.0.mixer.out_proj.bias", {H}, bo},
        {"roberta.encoder.layers.0.norm1.weight", {H}, n1_w},
        {"roberta.encoder.layers.0.norm1.bias", {H}, n1_b},
        {"roberta.encoder.layers.0.mlp.gated_layers.parametrizations.weight.original", {2 * FF, H}, gu},
        {"roberta.encoder.layers.0.mlp.gated_layers.bias", {2 * FF}, bgu},
        {"roberta.encoder.layers.0.mlp.gated_layers.parametrizations.weight.0.lora_A", {NTASKS, RANK, H}, gu_la},
        {"roberta.encoder.layers.0.mlp.gated_layers.parametrizations.weight.0.lora_B", {NTASKS, 2 * FF, RANK}, gu_lb},
        {"roberta.encoder.layers.0.mlp.wo.parametrizations.weight.original", {H, FF}, fdn},
        {"roberta.encoder.layers.0.mlp.wo.bias", {H}, bfdn},
        {"roberta.encoder.layers.0.norm2.weight", {H}, n2_w},
        {"roberta.encoder.layers.0.norm2.bias", {H}, n2_b},
    });
    write_basic_tokenizer(dir);
    write_text(dir / "config.json", R"({
        "model_type": "xlm-roberta",
        "vocab_size": 64, "hidden_size": 32, "intermediate_size": 48,
        "num_hidden_layers": 1, "num_attention_heads": 4,
        "layer_norm_eps": 1e-5, "rotary_emb_base": 20000.0,
        "lora_adaptations": ["retrieval.query", "retrieval.passage"],
        "lora_rank": 4, "lora_alpha": 4.0
    })");

    auto ar_or = si::load_model_archive(dir.string());
    SI_CHECK(ar_or.is_ok(), "Jina-v3 load_model_archive failed: " + ar_or.status().to_string());
    const auto& cfg = (*ar_or)->config;
    SI_CHECK(cfg.arch == "jina_v3" && cfg.use_bidirectional_attn && cfg.post_layernorm && cfg.lora_task_names.size() == 2u,
             "Jina-v3 config detection mismatch");

    auto ref_jina_v3 = [&](const std::vector<int32_t>& toks, int task_id) {
        const uint32_t T = static_cast<uint32_t>(toks.size());
        std::vector<float> h(T * H);
        for (uint32_t t = 0; t < T; ++t) std::memcpy(h.data() + t * H, emb.data() + toks[t] * H, H * sizeof(float));
        ref_layernorm(h.data(), eln_w.data(), eln_b.data(), h.data(), T, H, eps);

        auto add_lora = [&](std::vector<float>& y, const std::vector<float>& x,
                            const std::vector<float>& la, const std::vector<float>& lb, uint32_t N, uint32_t K) {
            if (task_id < 0) return;
            std::vector<float> a_t(la.begin() + task_id * RANK * K, la.begin() + (task_id + 1) * RANK * K);
            std::vector<float> b_t(lb.begin() + task_id * N * RANK, lb.begin() + (task_id + 1) * N * RANK);
            auto mid = ref_linear(x, a_t, nullptr, T, RANK, K);
            auto dlt = ref_linear(mid, b_t, nullptr, T, N, RANK);
            for (std::size_t i = 0; i < y.size(); ++i) y[i] += dlt[i];
        };
        auto qkv = ref_linear(h, wqkv, &bqkv, T, 3 * H, H);
        add_lora(qkv, h, wqkv_la, wqkv_lb, 3 * H, H);
        std::vector<float> q(T * H), k(T * H), v(T * H);
        for (uint32_t t = 0; t < T; ++t) {
            std::memcpy(q.data() + t * H, qkv.data() + t * 3 * H + 0 * H, H * sizeof(float));
            std::memcpy(k.data() + t * H, qkv.data() + t * 3 * H + 1 * H, H * sizeof(float));
            std::memcpy(v.data() + t * H, qkv.data() + t * 3 * H + 2 * H, H * sizeof(float));
        }
        ref_rope_neox(q, T, NH, HD, theta);
        ref_rope_neox(k, T, NH, HD, theta);
        auto ao = ref_sdpa(q, k, v, T, NH, NH, HD, /*causal=*/false, 0u);
        auto po = ref_linear(ao, wo, &bo, T, H, H);
        for (std::size_t i = 0; i < h.size(); ++i) h[i] += po[i];
        ref_layernorm(h.data(), n1_w.data(), n1_b.data(), h.data(), T, H, eps);

        auto fgu = ref_linear(h, gu, &bgu, T, 2 * FF, H);
        add_lora(fgu, h, gu_la, gu_lb, 2 * FF, H);
        std::vector<float> act(T * FF);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t d = 0; d < FF; ++d) {
                const float up_v = fgu[t * 2 * FF + d];
                const float gt_v = fgu[t * 2 * FF + FF + d];
                act[t * FF + d] = up_v * ref_gelu_exact(gt_v);
            }
        }
        auto dn = ref_linear(act, fdn, &bfdn, T, H, FF);
        for (std::size_t i = 0; i < h.size(); ++i) h[i] += dn[i];
        ref_layernorm(h.data(), n2_w.data(), n2_b.data(), h.data(), T, H, eps);

        std::vector<float> mean(H, 0.0f);
        for (uint32_t t = 0; t < T; ++t)
            for (uint32_t d = 0; d < H; ++d) mean[d] += h[t * H + d] / static_cast<float>(T);
        return ref_l2_norm(mean);
    };

    const std::vector<int32_t> toks = {7, 8, 9, 10};
    const auto ref_base = ref_jina_v3(toks, -1);
    const auto ref_q    = ref_jina_v3(toks, 0);
    const auto ref_p    = ref_jina_v3(toks, 1);
    SI_CHECK(max_abs_diff(ref_q, ref_p) > 1e-2f, "Query vs passage LoRA must be distinct");

    for (si::Device* d : devs) {
        auto plan_or = si::PlacementPlanner::plan((*ar_or)->config, {d});
        auto m_or = si::TransformerModel::load(**ar_or, *plan_or, 64);
        SI_CHECK(m_or.is_ok(), "Jina-v3 load failed on " + d->info().id + ": " + m_or.status().to_string());
        auto& m = **m_or;

        si::TransformerModel::EmbedOptions o_base, o_q, o_p;
        o_q.task = "retrieval.query";
        o_p.task = "retrieval.passage";
        auto eb = m.embed_ex(toks, o_base);
        auto eq = m.embed_ex(toks, o_q);
        auto ep = m.embed_ex(toks, o_p);
        SI_CHECK(eb.is_ok() && eq.is_ok() && ep.is_ok(), "Jina-v3 embed_ex failed");
        const float db = max_abs_diff(eb->embedding, ref_base);
        const float dq = max_abs_diff(eq->embedding, ref_q);
        const float dp = max_abs_diff(ep->embedding, ref_p);
        SI_CHECK(db < 1e-4f && dq < 1e-4f && dp < 1e-4f,
                 "Jina-v3 oracle mismatch on " + d->info().id + " (" + std::to_string(db) + "," + std::to_string(dq) + "," + std::to_string(dp) + ")");
        SI_CHECK(max_abs_diff(eq->embedding, ep->embedding) > 1e-2f, "Jina-v3 task LoRA had no effect");

        // Packed multi-sequence embed_batch_ex parity with inline Jina-v3 Task LoRA (Post-LN + non-gated GELU)
        const float btol = (d->info().id.rfind("cuda:", 0) == 0) ? 2.5e-3f : 1e-4f;
        const std::vector<std::vector<int32_t>> jseqs = {toks, {1, 5, 9, 2}, {1, 4, 6, 7, 8, 10, 2}, {1, 11, 12, 2}};
        float jb_diff = 0.0f;
        for (const auto& opts_t : {o_q, o_p}) {
            auto jb = m.embed_batch_ex(jseqs, opts_t);
            SI_CHECK(jb.is_ok() && jb->size() == jseqs.size(), "Jina-v3 embed_batch_ex failed");
            for (std::size_t i = 0; i < jseqs.size(); ++i) {
                auto js = m.embed_ex(jseqs[i], opts_t);
                SI_CHECK(js.is_ok(), "Jina-v3 seq embed_ex failed");
                jb_diff = std::max(jb_diff, max_abs_diff((*jb)[i].embedding, js->embedding));
            }
        }
        SI_CHECK(jb_diff < btol, "Jina-v3 embed_batch_ex parity mismatch on " + d->info().id + ": " + std::to_string(jb_diff));
        std::cout << "  [OK] Jina-Embeddings-v3 (" << d->info().id << "): base=" << db
                  << " query=" << dq << " passage=" << dp << " batch_lora=" << jb_diff << "\n";
    }
    return 0;
}

// ============================================================================
// Test 5: BERT/BGE Cross-Encoder + 2_Dense + WordPiece + ModernBERT Pre-LN Local SWA
// ============================================================================
int test_bert_and_modernbert(const fs::path& tmp, const std::vector<si::Device*>& devs) {
    // Part A: BERT Cross-Encoder & Bi-Encoder with WordPiece vocab.txt, pos_emb, token_type_emb,
    //         Post-LN, non-gated exact GELU, pooler + classifier, and 2_Dense!
    {
        const fs::path dir = tmp / "bert-bge-tiny";
        fs::create_directories(dir / "1_Pooling");
        fs::create_directories(dir / "2_Dense");
        std::mt19937 rng(505);
        const uint32_t V = 32, H = 32, FF = 64, NH = 4, HD = 8, MAXP = 64, D_OUT = 16;
        const float eps = 1e-12f;

        auto wemb = rand_vec(rng, V * H), pemb = rand_vec(rng, MAXP * H), temb = rand_vec(rng, 2 * H);
        auto eln_w = rand_pos_vec(rng, H), eln_b = rand_vec(rng, H, 0.1f);
        auto wq = rand_vec(rng, H * H), bq = rand_vec(rng, H, 0.1f);
        auto wk = rand_vec(rng, H * H), bk = rand_vec(rng, H, 0.1f);
        auto wv = rand_vec(rng, H * H), bv = rand_vec(rng, H, 0.1f);
        auto wo = rand_vec(rng, H * H), bo = rand_vec(rng, H, 0.1f);
        auto n1_w = rand_pos_vec(rng, H), n1_b = rand_vec(rng, H, 0.1f);
        auto fup = rand_vec(rng, FF * H), bfup = rand_vec(rng, FF, 0.1f);
        auto fdn = rand_vec(rng, H * FF), bfdn = rand_vec(rng, H, 0.1f);
        auto n2_w = rand_pos_vec(rng, H), n2_b = rand_vec(rng, H, 0.1f);
        auto pool_w = rand_vec(rng, H * H), pool_b = rand_vec(rng, H, 0.1f);
        auto cls_w = rand_vec(rng, 1 * H), cls_b = rand_vec(rng, 1, 0.1f);
        auto d2_w = rand_vec(rng, D_OUT * H), d2_b = rand_vec(rng, D_OUT, 0.1f);

        write_safetensors(dir / "model.safetensors", {
            {"bert.embeddings.word_embeddings.weight", {V, H}, wemb},
            {"bert.embeddings.position_embeddings.weight", {MAXP, H}, pemb},
            {"bert.embeddings.token_type_embeddings.weight", {2, H}, temb},
            {"bert.embeddings.LayerNorm.weight", {H}, eln_w},
            {"bert.embeddings.LayerNorm.bias", {H}, eln_b},
            {"bert.encoder.layer.0.attention.self.query.weight", {H, H}, wq},
            {"bert.encoder.layer.0.attention.self.query.bias", {H}, bq},
            {"bert.encoder.layer.0.attention.self.key.weight", {H, H}, wk},
            {"bert.encoder.layer.0.attention.self.key.bias", {H}, bk},
            {"bert.encoder.layer.0.attention.self.value.weight", {H, H}, wv},
            {"bert.encoder.layer.0.attention.self.value.bias", {H}, bv},
            {"bert.encoder.layer.0.attention.output.dense.weight", {H, H}, wo},
            {"bert.encoder.layer.0.attention.output.dense.bias", {H}, bo},
            {"bert.encoder.layer.0.attention.output.LayerNorm.weight", {H}, n1_w},
            {"bert.encoder.layer.0.attention.output.LayerNorm.bias", {H}, n1_b},
            {"bert.encoder.layer.0.intermediate.dense.weight", {FF, H}, fup},
            {"bert.encoder.layer.0.intermediate.dense.bias", {FF}, bfup},
            {"bert.encoder.layer.0.output.dense.weight", {H, FF}, fdn},
            {"bert.encoder.layer.0.output.dense.bias", {H}, bfdn},
            {"bert.encoder.layer.0.output.LayerNorm.weight", {H}, n2_w},
            {"bert.encoder.layer.0.output.LayerNorm.bias", {H}, n2_b},
            {"bert.pooler.dense.weight", {H, H}, pool_w},
            {"bert.pooler.dense.bias", {H}, pool_b},
            {"classifier.weight", {1, H}, cls_w},
            {"classifier.bias", {1}, cls_b},
        });
        write_safetensors(dir / "2_Dense/model.safetensors", {
            {"linear.weight", {D_OUT, H}, d2_w},
            {"linear.bias", {D_OUT}, d2_b},
        });
        write_text(dir / "1_Pooling/config.json", R"({"pooling_mode_cls_token":true,"pooling_mode_mean_tokens":false})");
        write_text(dir / "2_Dense/config.json", R"({"in_features":32,"out_features":16,"activation_function":"torch.nn.modules.linear.Identity"})");
        write_text(dir / "vocab.txt",
                   "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nparis\nfrance\nberlin\ngermany\ncapital\nplay\n##ing\nthe\nof\n");
        write_text(dir / "config.json", R"({
            "architectures": ["BertForSequenceClassification"],
            "model_type": "bert",
            "vocab_size": 32, "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 1, "num_attention_heads": 4,
            "max_position_embeddings": 64, "type_vocab_size": 2,
            "layer_norm_eps": 1e-12, "hidden_act": "gelu"
        })");

        auto ar_or = si::load_model_archive(dir.string());
        SI_CHECK(ar_or.is_ok(), "BERT load_model_archive failed: " + ar_or.status().to_string());
        const auto& cfg = (*ar_or)->config;
        SI_CHECK(cfg.use_bidirectional_attn && cfg.post_layernorm && cfg.non_gated_gelu_ffn &&
                 cfg.has_abs_pos_emb && cfg.has_token_type_emb && cfg.has_dense_head && cfg.has_classifier_head,
                 "BERT config flags mismatch");

        // Verify WordPiece tokenizer ("playing" -> ["play", "##ing"])
        si::Tokenizer wp((*ar_or)->tokenizer);
        auto wp_ids = wp.encode("playing paris", false);
        SI_CHECK(wp_ids.size() == 3 && wp_ids[0] == 10 && wp_ids[1] == 11 && wp_ids[2] == 5,
                 "WordPiece tokenization of 'playing paris' failed");

        auto ref_bert = [&](const std::vector<int32_t>& ids, const std::vector<int32_t>& segs) {
            const uint32_t T = static_cast<uint32_t>(ids.size());
            std::vector<float> h(T * H);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t d = 0; d < H; ++d) {
                    h[t * H + d] = wemb[ids[t] * H + d] + pemb[t * H + d] + temb[segs[t] * H + d];
                }
            }
            ref_layernorm(h.data(), eln_w.data(), eln_b.data(), h.data(), T, H, eps);
            auto q = ref_linear(h, wq, &bq, T, H, H);
            auto k = ref_linear(h, wk, &bk, T, H, H);
            auto v = ref_linear(h, wv, &bv, T, H, H);
            auto ao = ref_sdpa(q, k, v, T, NH, NH, HD, /*causal=*/false, 0u);
            auto po = ref_linear(ao, wo, &bo, T, H, H);
            for (std::size_t i = 0; i < h.size(); ++i) h[i] += po[i];
            ref_layernorm(h.data(), n1_w.data(), n1_b.data(), h.data(), T, H, eps);
            auto up = ref_linear(h, fup, &bfup, T, FF, H);
            for (float& x : up) x = ref_gelu_exact(x);
            auto dn = ref_linear(up, fdn, &bfdn, T, H, FF);
            for (std::size_t i = 0; i < h.size(); ++i) h[i] += dn[i];
            ref_layernorm(h.data(), n2_w.data(), n2_b.data(), h.data(), T, H, eps);
            return h;
        };

        // 1. Bidirectional CLS + 2_Dense embedding oracle (also verify future token affects token 0!)
        const std::vector<int32_t> t1 = {2, 5, 6, 3};
        const std::vector<int32_t> t2 = {2, 5, 8, 3}; // Only token 2 differs! Under causal, token 0 would be identical!
        auto h1 = ref_bert(t1, {0, 0, 0, 0});
        auto ref_cls_d2 = ref_l2_norm(ref_linear(std::vector<float>(h1.begin(), h1.begin() + H), d2_w, &d2_b, 1, D_OUT, H));

        // 2. Cross-encoder pair oracle: [CLS] capital france [SEP] paris france [SEP]
        const std::vector<int32_t> pair_ids  = {2, 9, 6, 3, 5, 6, 3};
        const std::vector<int32_t> pair_segs = {0, 0, 0, 0, 1, 1, 1};
        auto hp = ref_bert(pair_ids, pair_segs);
        auto pooled = ref_linear(std::vector<float>(hp.begin(), hp.begin() + H), pool_w, &pool_b, 1, H, H);
        for (float& x : pooled) x = std::tanh(x);
        auto logit = ref_linear(pooled, cls_w, &cls_b, 1, 1, H);
        const float ref_ce_score = static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(logit[0]))));

        for (si::Device* d : devs) {
            auto plan_or = si::PlacementPlanner::plan((*ar_or)->config, {d});
            auto m_or = si::TransformerModel::load(**ar_or, *plan_or, 64);
            SI_CHECK(m_or.is_ok(), "BERT load failed on " + d->info().id + ": " + m_or.status().to_string());
            auto& m = **m_or;

            auto e1 = m.embed(t1);
            auto e2 = m.embed(t2);
            SI_CHECK(e1.is_ok() && e2.is_ok(), "BERT embed failed");
            SI_CHECK(e1->size() == D_OUT, "2_Dense output dim must be 16");
            const float ediff = max_abs_diff(*e1, ref_cls_d2);
            SI_CHECK(ediff < 1e-4f, "BERT CLS+2_Dense oracle mismatch on " + d->info().id + ": " + std::to_string(ediff));
            SI_CHECK(max_abs_diff(*e1, *e2) > 1e-3f, "Bidirectional attention broken: future token did not change [CLS]!");

            auto rr = m.rerank("capital france", {"paris france"});
            SI_CHECK(rr.is_ok() && rr->results.size() == 1u, "BERT Cross-Encoder rerank failed");
            const float cdiff = std::fabs(rr->results[0].score - ref_ce_score);
            SI_CHECK(cdiff < 1e-4f, "BERT Cross-Encoder oracle mismatch on " + d->info().id + ": " + std::to_string(cdiff));

            // Packed multi-sequence BERT embed_batch_ex (CLS + 2_Dense) & 5-doc Cross-Encoder rerank parity!
            const float btol = (d->info().id.rfind("cuda:", 0) == 0) ? 2.5e-3f : 1e-4f;
            const std::vector<std::vector<int32_t>> b_seqs = {t1, t2, {1, 4, 6, 2}, {1, 5, 7, 8, 9, 2}};
            auto b_bat = m.embed_batch_ex(b_seqs);
            SI_CHECK(b_bat.is_ok() && b_bat->size() == b_seqs.size(), "BERT embed_batch_ex failed");
            float be_diff = 0.0f;
            for (std::size_t i = 0; i < b_seqs.size(); ++i) {
                auto b_seq = m.embed_ex(b_seqs[i]);
                SI_CHECK(b_seq.is_ok(), "BERT seq embed_ex failed");
                be_diff = std::max(be_diff, max_abs_diff((*b_bat)[i].embedding, b_seq->embedding));
            }
            SI_CHECK(be_diff < btol, "BERT embed_batch_ex parity mismatch on " + d->info().id + ": " + std::to_string(be_diff));

            const std::vector<std::string> ce_docs = {"paris france", "berlin germany", "capital", "france paris capital", "dog cat"};
            auto ce_bat = m.rerank("capital france", ce_docs);
            setenv("SI_DISABLE_RERANK_BATCH", "1", 1);
            auto ce_seq = m.rerank("capital france", ce_docs);
            unsetenv("SI_DISABLE_RERANK_BATCH");
            SI_CHECK(ce_bat.is_ok() && ce_seq.is_ok() && ce_bat->results.size() == ce_docs.size(), "BERT 5-doc Cross-Encoder failed");
            float ce_bdiff = 0.0f;
            for (std::size_t i = 0; i < ce_docs.size(); ++i) {
                for (const auto& s_it : ce_seq->results) {
                    if (s_it.index == ce_bat->results[i].index) {
                        ce_bdiff = std::max(ce_bdiff, std::fabs(ce_bat->results[i].raw_score - s_it.raw_score));
                    }
                }
            }
            SI_CHECK(ce_bdiff < btol, "BERT batched Cross-Encoder parity mismatch on " + d->info().id + ": " + std::to_string(ce_bdiff));
            std::cout << "  [OK] BERT/BGE Cross-Encoder + 2_Dense + WordPiece (" << d->info().id
                      << "): emb_diff=" << ediff << " ce_diff=" << cdiff
                      << " batch_emb=" << be_diff << " batch_ce5=" << ce_bdiff << "\n";
        }
    }

    // Part B: ModernBERT Pre-LN + alternating global/local symmetric bidirectional SWA
    {
        const fs::path dir = tmp / "modernbert-tiny";
        fs::create_directories(dir);
        std::mt19937 rng(606);
        const uint32_t V = 64, H = 32, FF = 48, NH = 4, HD = 8;
        const float eps = 1e-5f;

        auto emb = rand_vec(rng, V * H);
        auto eln_w = rand_pos_vec(rng, H), fn_w = rand_pos_vec(rng, H);
        auto an1_w = rand_pos_vec(rng, H);
        struct ML { std::vector<float> wqkv, wo, mn, wi, fwo; };
        std::vector<ML> ls(2);
        for (int l = 0; l < 2; ++l) {
            ls[l].wqkv = rand_vec(rng, 3 * H * H);
            ls[l].wo   = rand_vec(rng, H * H);
            ls[l].mn   = rand_pos_vec(rng, H);
            ls[l].wi   = rand_vec(rng, 2 * FF * H);
            ls[l].fwo  = rand_vec(rng, H * FF);
        }
        std::vector<TensorDesc> ts = {
            {"model.embeddings.tok_embeddings.weight", {V, H}, emb},
            {"model.embeddings.norm.weight", {H}, eln_w},
            {"model.layers.0.attn.Wqkv.weight", {3 * H, H}, ls[0].wqkv},
            {"model.layers.0.attn.Wo.weight", {H, H}, ls[0].wo},
            {"model.layers.0.mlp_norm.weight", {H}, ls[0].mn},
            {"model.layers.0.mlp.Wi.weight", {2 * FF, H}, ls[0].wi},
            {"model.layers.0.mlp.Wo.weight", {H, FF}, ls[0].fwo},
            {"model.layers.1.attn_norm.weight", {H}, an1_w},
            {"model.layers.1.attn.Wqkv.weight", {3 * H, H}, ls[1].wqkv},
            {"model.layers.1.attn.Wo.weight", {H, H}, ls[1].wo},
            {"model.layers.1.mlp_norm.weight", {H}, ls[1].mn},
            {"model.layers.1.mlp.Wi.weight", {2 * FF, H}, ls[1].wi},
            {"model.layers.1.mlp.Wo.weight", {H, FF}, ls[1].fwo},
            {"model.final_norm.weight", {H}, fn_w},
        };
        write_safetensors(dir / "model.safetensors", ts);
        write_basic_tokenizer(dir);
        write_text(dir / "config.json", R"({
            "model_type": "modernbert",
            "vocab_size": 64, "hidden_size": 32, "intermediate_size": 48,
            "num_hidden_layers": 2, "num_attention_heads": 4,
            "norm_eps": 1e-5, "local_attention": 4, "global_attn_every_n_layers": 2,
            "global_rope_theta": 160000.0, "local_rope_theta": 10000.0
        })");

        auto ar_or = si::load_model_archive(dir.string());
        SI_CHECK(ar_or.is_ok(), "ModernBERT load_model_archive failed");
        const auto& cfg = (*ar_or)->config;
        SI_CHECK(cfg.use_bidirectional_attn && cfg.use_layernorm && !cfg.post_layernorm &&
                 cfg.layer_window(0) == 0 && cfg.layer_window(1) == 4, "ModernBERT config mismatch");

        const std::vector<int32_t> toks = {7, 8, 9, 10, 11, 12}; // T=6 > local_attention=4!
        const uint32_t T = static_cast<uint32_t>(toks.size());
        std::vector<float> h(T * H);
        for (uint32_t t = 0; t < T; ++t) std::memcpy(h.data() + t * H, emb.data() + toks[t] * H, H * sizeof(float));
        ref_layernorm(h.data(), eln_w.data(), nullptr, h.data(), T, H, eps);
        for (int l = 0; l < 2; ++l) {
            std::vector<float> an = h;
            if (l == 1) ref_layernorm(h.data(), an1_w.data(), nullptr, an.data(), T, H, eps);
            auto qkv = ref_linear(an, ls[l].wqkv, nullptr, T, 3 * H, H);
            std::vector<float> q(T * H), k(T * H), v(T * H);
            for (uint32_t t = 0; t < T; ++t) {
                std::memcpy(q.data() + t * H, qkv.data() + t * 3 * H + 0 * H, H * sizeof(float));
                std::memcpy(k.data() + t * H, qkv.data() + t * 3 * H + 1 * H, H * sizeof(float));
                std::memcpy(v.data() + t * H, qkv.data() + t * 3 * H + 2 * H, H * sizeof(float));
            }
            ref_rope_neox(q, T, NH, HD, l == 0 ? 160000.0f : 10000.0f);
            ref_rope_neox(k, T, NH, HD, l == 0 ? 160000.0f : 10000.0f);
            auto ao = ref_sdpa(q, k, v, T, NH, NH, HD, /*causal=*/false, l == 0 ? 0u : 4u);
            auto po = ref_linear(ao, ls[l].wo, nullptr, T, H, H);
            for (std::size_t i = 0; i < h.size(); ++i) h[i] += po[i];

            std::vector<float> mn(T * H);
            ref_layernorm(h.data(), ls[l].mn.data(), nullptr, mn.data(), T, H, eps);
            auto wi = ref_linear(mn, ls[l].wi, nullptr, T, 2 * FF, H);
            std::vector<float> act(T * FF);
            for (uint32_t t = 0; t < T; ++t)
                for (uint32_t d = 0; d < FF; ++d)
                    act[t * FF + d] = ref_gelu_exact(wi[t * 2 * FF + d]) * wi[t * 2 * FF + FF + d];
            auto dn = ref_linear(act, ls[l].fwo, nullptr, T, H, FF);
            for (std::size_t i = 0; i < h.size(); ++i) h[i] += dn[i];
        }
        ref_layernorm(h.data(), fn_w.data(), nullptr, h.data(), T, H, eps);
        std::vector<float> ref_mean(H, 0.0f);
        for (uint32_t t = 0; t < T; ++t)
            for (uint32_t d = 0; d < H; ++d) ref_mean[d] += h[t * H + d] / static_cast<float>(T);
        ref_mean = ref_l2_norm(ref_mean);

        for (si::Device* d : devs) {
            auto plan_or = si::PlacementPlanner::plan((*ar_or)->config, {d});
            auto m_or = si::TransformerModel::load(**ar_or, *plan_or, 64);
            SI_CHECK(m_or.is_ok(), "ModernBERT load failed on " + d->info().id + ": " + m_or.status().to_string());
            auto e_or = (*m_or)->embed(toks);
            SI_CHECK(e_or.is_ok(), "ModernBERT embed failed");
            const float diff = max_abs_diff(*e_or, ref_mean);
            SI_CHECK(diff < 1e-4f, "ModernBERT Pre-LN+SWA oracle mismatch on " + d->info().id + ": " + std::to_string(diff));

            const float btol = (d->info().id.rfind("cuda:", 0) == 0) ? 2.5e-3f : 1e-4f;
            const std::vector<std::vector<int32_t>> mseqs = {
                toks, {1, 3, 5, 2}, {1, 4, 6, 7, 8, 9, 10, 11, 2}, {1, 2, 3, 4, 5, 6, 7, 2}
            };
            auto mbat = (*m_or)->embed_batch_ex(mseqs);
            SI_CHECK(mbat.is_ok() && mbat->size() == mseqs.size(), "ModernBERT embed_batch_ex failed");
            float mb_diff = 0.0f;
            for (std::size_t i = 0; i < mseqs.size(); ++i) {
                auto mseq = (*m_or)->embed_ex(mseqs[i]);
                SI_CHECK(mseq.is_ok(), "ModernBERT seq embed_ex failed");
                mb_diff = std::max(mb_diff, max_abs_diff((*mbat)[i].embedding, mseq->embedding));
            }
            SI_CHECK(mb_diff < btol, "ModernBERT embed_batch_ex parity mismatch on " + d->info().id + ": " + std::to_string(mb_diff));
            std::cout << "  [OK] ModernBERT Pre-LN + symmetric SWA (" << d->info().id << "): diff=" << diff
                      << " batch_swa=" << mb_diff << "\n";
        }
    }
    return 0;
}

// ============================================================================
// Test 6: HTTP API E2E (/v1/embeddings MRL/base64/multi-vector & /v1/rerank)
// ============================================================================
class CaptureWriter final : public si::HttpResponseWriter {
public:
    int status = 0;
    std::string body;
    bool send_response(int status_code, std::string_view, std::string_view b) override {
        status = status_code;
        body = std::string(b);
        return true;
    }
    bool begin_sse(int s) override { status = s; return true; }
    bool write_sse(std::string_view d) override { body.append(d); return true; }
};

int test_http_api(const fs::path& tmp, si::DeviceRegistry& reg) {
    si::Device* cpu = nullptr; for (si::Device* d : reg.devices()) { if (d && d->info().id == "cpu:0") { cpu = d; break; } }
    SI_CHECK(cpu != nullptr, "cpu:0 missing");

    auto ear = si::load_model_archive((tmp / "Qwen3-Embedding-8B-tiny").string());
    auto rar = si::load_model_archive((tmp / "jina-reranker-v3.5-tiny").string());
    auto qar = si::load_model_archive((tmp / "Qwen3-Reranker-8B-tiny").string());
    SI_CHECK(ear.is_ok() && rar.is_ok() && qar.is_ok(), "API test model load failed");
    auto eplan = si::PlacementPlanner::plan((*ear)->config, {cpu});
    auto rplan = si::PlacementPlanner::plan((*rar)->config, {cpu});
    auto qplan = si::PlacementPlanner::plan((*qar)->config, {cpu});
    auto em = si::TransformerModel::load(**ear, *eplan, 128);
    auto rm = si::TransformerModel::load(**rar, *rplan, 1024);
    auto qm = si::TransformerModel::load(**qar, *qplan, 1024);
    SI_CHECK(em.is_ok() && rm.is_ok() && qm.is_ok(), "API TransformerModel load failed");

    si::FleetScheduler sched;
    SI_CHECK(sched.add_model("qwen3-embed-8b", "embeddings", std::move(*em)).is_ok(), "add embed model failed");
    SI_CHECK(sched.add_model("jina-reranker-v3.5", "rerank", std::move(*rm)).is_ok(), "add jina rerank model failed");
    SI_CHECK(sched.add_model("qwen3-reranker-8b", "rerank", std::move(*qm)).is_ok(), "add qwen3 rerank model failed");
    si::ApiRouter router(reg, sched);

    // 1. POST /v1/embeddings with batch input + Matryoshka dimensions=12 + instruction
    {
        si::HttpRequest req;
        req.method = "POST";
        req.path = "/v1/embeddings";
        req.body = R"({"model":"qwen3-embed-8b","input":["paris france","berlin germany"],"dimensions":12,"instruction":"search query"})";
        CaptureWriter w;
        router.handle(req, w);
        SI_CHECK(w.status == 200, "/v1/embeddings status != 200: " + w.body);
        auto j = si::parse_json(w.body);
        SI_CHECK(j && j->is_object(), "/v1/embeddings invalid JSON");
        const auto* data = j->find("data");
        SI_CHECK(data && data->is_array() && data->as_array().size() == 2u, "Expected 2 embeddings");
        const auto* e0 = data->as_array()[0].find("embedding");
        SI_CHECK(e0 && e0->is_array() && e0->as_array().size() == 12u, "Expected MRL dim=12");
    }

    // 2. POST /v1/embeddings with encoding_format="base64"
    {
        si::HttpRequest req;
        req.method = "POST";
        req.path = "/v1/embeddings";
        req.body = R"({"model":"qwen3-embed-8b","input":"paris","dimensions":8,"encoding_format":"base64"})";
        CaptureWriter w;
        router.handle(req, w);
        SI_CHECK(w.status == 200, "/v1/embeddings base64 status != 200: " + w.body);
        auto j = si::parse_json(w.body);
        const auto* e0 = j->find("data")->as_array()[0].find("embedding");
        // 8 floats = 32 bytes -> ceil(32/3)*4 = 44 base64 chars
        SI_CHECK(e0 && e0->is_string() && e0->as_string().size() == 44u, "Expected 44-char base64 for 8 floats");
    }

    // 3. POST /v1/rerank with top_n=2 & return_documents=true
    {
        si::HttpRequest req;
        req.method = "POST";
        req.path = "/v1/rerank";
        req.body = R"({"model":"jina-reranker-v3.5","query":"capital france","documents":["paris france","berlin germany","cat dog"],"top_n":2,"return_documents":true})";
        CaptureWriter w;
        router.handle(req, w);
        SI_CHECK(w.status == 200, "/v1/rerank status != 200: " + w.body);
        auto j = si::parse_json(w.body);
        SI_CHECK(j && j->is_object(), "/v1/rerank invalid JSON");
        const auto* results = j->find("results");
        SI_CHECK(results && results->is_array() && results->as_array().size() == 2u, "Expected top_n=2 rerank results");
        const double s0 = results->as_array()[0].find("relevance_score")->as_double();
        const double s1 = results->as_array()[1].find("relevance_score")->as_double();
        SI_CHECK(s0 >= s1, "/v1/rerank results must be sorted descending");
        SI_CHECK(results->as_array()[0].find("document") != nullptr, "return_documents=true must include document");
        SI_CHECK(results->as_array()[0].find("raw_score") != nullptr, "/v1/rerank must include raw_score");
    }

    // 4. POST /v1/rerank on Qwen3-Reranker with raw_scores=true + max_length
    {
        si::HttpRequest req;
        req.method = "POST";
        req.path = "/v1/rerank";
        req.body = R"({"model":"qwen3-reranker-8b","query":"capital france","documents":["paris france","berlin germany"],"raw_scores":true,"max_length":256})";
        CaptureWriter w;
        router.handle(req, w);
        SI_CHECK(w.status == 200, "/v1/rerank raw_scores status != 200: " + w.body);
        auto j = si::parse_json(w.body);
        const auto* results = j->find("results");
        SI_CHECK(results && results->is_array() && results->as_array().size() == 2u, "Expected 2 qwen3 rerank results");
        const double rel = results->as_array()[0].find("relevance_score")->as_double();
        const double raw = results->as_array()[0].find("raw_score")->as_double();
        SI_CHECK(std::fabs(rel - raw) < 1e-5, "raw_scores=true must set relevance_score == raw_score");
    }

    sched.shutdown();
    std::cout << "  [OK] HTTP API E2E (/v1/embeddings MRL/base64 + /v1/rerank Jina v3.5)\n";
    return 0;
}

} // namespace

int main() {
    si::EngineConfig ecfg;
    si::DeviceRegistry reg;
    if (auto dst = reg.discover(ecfg); !dst) {
        std::cerr << "Device discovery failed: " << dst.to_string() << "\n";
        return 1;
    }
    auto devs = collect_test_devices(reg);
    if (devs.empty()) {
        std::cerr << "No test devices discovered\n";
        return 1;
    }

    const fs::path tmp = fs::temp_directory_path() / "si_test_encoders_embedders_rerankers";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp);

    int rc = 0;
    rc |= test_qwen3_embedding(tmp, devs);
    rc |= test_jina_reranker_v35(tmp, devs);
    rc |= test_qwen3_reranker(tmp, devs);
    rc |= test_jina_embeddings_v3(tmp, devs);
    rc |= test_bert_and_modernbert(tmp, devs);
    rc |= test_http_api(tmp, reg);

    fs::remove_all(tmp, ec);
    if (rc == 0) {
        std::cout << "ALL ENCODER / EMBEDDER / RERANKER TESTS PASSED!\n";
    }
    return rc;
}
