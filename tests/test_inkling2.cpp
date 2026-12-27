#include <algorithm>
#define SI_CHECK(cond) do { \
    if (!(cond)) { \
        std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": " #cond "\n"; \
        std::exit(1); \
    } \
} while (0)

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "arch/transformer.h"
#include "core/timer.h"
#include "hal/registry.h"
#include "model/chat_template.h"
#include "model/model_config.h"
#include "plan/planner.h"
#include "smoothinfer/quant.h"

namespace {

using namespace si;

// ============================================================================
// Minimal SafeTensors writer for synthetic Inkling 2 checkpoints
// ============================================================================
struct StEntry {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> bytes;
};

static void write_safetensors(const std::filesystem::path& path, const std::vector<StEntry>& entries) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        if (i > 0) hdr += ",";
        hdr += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
        for (std::size_t d = 0; d < e.shape.size(); ++d) {
            if (d > 0) hdr += ",";
            hdr += std::to_string(e.shape[d]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + e.bytes.size()) + "]}";
        off += e.bytes.size();
    }
    hdr += "}";
    uint64_t hdr_len = hdr.size();
    std::ofstream ofs(path, std::ios::binary);
    SI_CHECK(ofs.good());
    ofs.write(reinterpret_cast<const char*>(&hdr_len), 8);
    ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& e : entries) {
        ofs.write(reinterpret_cast<const char*>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
    }
    ofs.close();
}

static StEntry make_f32(const std::string& name, std::vector<uint64_t> shape, const std::vector<float>& vals) {
    StEntry e{name, "F32", std::move(shape), std::vector<uint8_t>(vals.size() * 4)};
    std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
    return e;
}

static StEntry make_bf16(const std::string& name, std::vector<uint64_t> shape, const std::vector<float>& vals,
                         std::vector<float>* out_quantized = nullptr) {
    StEntry e{name, "BF16", std::move(shape), std::vector<uint8_t>(vals.size() * 2)};
    auto* dst = reinterpret_cast<uint16_t*>(e.bytes.data());
    if (out_quantized) out_quantized->resize(vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) {
        uint32_t u = 0;
        std::memcpy(&u, &vals[i], 4);
        // RNE to BF16
        uint32_t lsb = (u >> 16u) & 1u;
        uint16_t b = static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16u);
        dst[i] = b;
        if (out_quantized) (*out_quantized)[i] = bf16_to_f32(b);
    }
    return e;
}

// ============================================================================
// Independent Float32 Reference Implementation matching mkinkling2golden.py op-for-op
// ============================================================================
struct RefInkling2 {
    uint32_t L, H, nh, nkv, hd, d_rel, E, top_k, FF, kconv, block, window, extent;
    uint32_t cs, ce, np, vocab, unpadded_vocab, rank;
    float eps, qk_clip, rel_clip, log_floor, log_alpha, route_scale, gate_cap, up_cap, final_cap;
    std::vector<bool> is_full;
    std::unordered_map<std::string, std::vector<float>> W;

    static std::vector<float> rms(const std::vector<float>& x, uint32_t T, uint32_t D, float eps,
                                  const std::vector<float>* w = nullptr) {
        std::vector<float> y(static_cast<std::size_t>(T) * D);
        for (uint32_t t = 0; t < T; ++t) {
            double ss = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                double v = x[t * D + d];
                ss += v * v;
            }
            float ir = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(D) + static_cast<double>(eps)));
            for (uint32_t d = 0; d < D; ++d) {
                y[t * D + d] = x[t * D + d] * ir * (w ? (*w)[d] : 1.0f);
            }
        }
        return y;
    }

    static std::vector<float> matmul_nt(const std::vector<float>& A, const std::vector<float>& B,
                                        uint32_t M, uint32_t N, uint32_t K) {
        std::vector<float> C(static_cast<std::size_t>(M) * N, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                double s = 0.0;
                for (uint32_t k = 0; k < K; ++k) s += static_cast<double>(A[m * K + k]) * B[n * K + k];
                C[m * N + n] = static_cast<float>(s);
            }
        }
        return C;
    }

    std::vector<std::vector<float>> mix(const std::vector<std::vector<float>>& states,
                                        const std::vector<float>& query, uint32_t T, uint32_t Q) const {
        const uint32_t N = static_cast<uint32_t>(states.size());
        std::vector<std::vector<float>> s(N);
        for (uint32_t i = 0; i < N; ++i) s[i] = rms(states[i], T, H, eps);
        std::vector<std::vector<float>> outs(Q, std::vector<float>(static_cast<std::size_t>(T) * H, 0.0f));
        const float inv_sqh = 1.0f / std::sqrt(static_cast<float>(H));
        for (uint32_t q = 0; q < Q; ++q) {
            for (uint32_t t = 0; t < T; ++t) {
                std::vector<float> sc(N);
                float mx = -1e30f;
                for (uint32_t i = 0; i < N; ++i) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < H; ++d) dot += s[i][t * H + d] * query[q * H + d];
                    sc[i] = static_cast<float>(dot) * inv_sqh;
                    mx = std::max(mx, sc[i]);
                }
                float sum = 0.0f;
                for (uint32_t i = 0; i < N; ++i) { sc[i] = std::exp(sc[i] - mx); sum += sc[i]; }
                for (uint32_t i = 0; i < N; ++i) {
                    float p = sc[i] / sum;
                    for (uint32_t d = 0; d < H; ++d) outs[q][t * H + d] += p * s[i][t * H + d];
                }
            }
        }
        return outs;
    }

    std::vector<float> conv(const std::vector<float>& x, uint32_t T, uint32_t C,
                            const std::string& pfx, const std::vector<float>* dyn_in = nullptr) const {
        const auto& taps = W.at(pfx + ".taps"); // [kconv, C] row = lag
        std::vector<float> dyn;
        uint32_t heads = 0;
        if (dyn_in) {
            const auto& wp = W.at(pfx + ".weight_proj");
            heads = static_cast<uint32_t>(wp.size() / (static_cast<std::size_t>(kconv) * H));
            dyn = matmul_nt(*dyn_in, wp, T, heads * kconv, H);
        }
        const float inv_n = 1.0f / std::sqrt(static_cast<float>((dyn_in ? 2u : 1u) * kconv + 1u));
        std::vector<float> out(static_cast<std::size_t>(T) * C, 0.0f);
        const uint32_t hdim = (heads > 0) ? (C / heads) : C;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t c = 0; c < C; ++c) {
                float acc = 0.0f;
                const uint32_t h = (heads > 0) ? (c / hdim) : 0;
                for (uint32_t lag = 0; lag < kconv; ++lag) {
                    if (t >= lag) {
                        float xs = x[(t - lag) * C + c];
                        float w = taps[lag * C + c] + (dyn_in ? dyn[(t * heads + h) * kconv + lag] : 0.0f);
                        acc += xs * w;
                    }
                }
                out[t * C + c] = (x[t * C + c] + acc) * inv_n;
            }
        }
        return out;
    }

    std::vector<float> control(const std::vector<float>& x, const std::vector<float>& msg,
                               uint32_t T, uint32_t l, const std::string& which) const {
        auto rx = rms(x, T, H, eps);
        auto rm = rms(msg, T, H, eps);
        std::vector<float> cat(static_cast<std::size_t>(T) * 2u * H);
        for (uint32_t t = 0; t < T; ++t) {
            std::memcpy(&cat[t * 2u * H], &rx[t * H], H * 4);
            std::memcpy(&cat[t * 2u * H + H], &rm[t * H], H * 4);
        }
        const std::string p = "l" + std::to_string(l) + ".ctrl." + which + ".";
        auto g = matmul_nt(cat, W.at(p + "down"), T, rank, 2u * H);
        auto gn = matmul_nt(g, W.at(p + "gain"), T, H, rank);
        auto fg = matmul_nt(g, W.at(p + "forget"), T, H, rank);
        std::vector<float> out(static_cast<std::size_t>(T) * H);
        for (std::size_t i = 0; i < out.size(); ++i) {
            out[i] = x[i] - std::tanh(fg[i]) * x[i] + std::tanh(gn[i]) * msg[i];
        }
        return out;
    }

    std::vector<float> run_layer(uint32_t l, uint32_t T, const std::vector<float>& cur,
                                 std::vector<std::vector<float>>& blocks,
                                 const std::vector<std::vector<float>>* msgs) const {
        const bool full = is_full[l];
        const std::string lp = "l" + std::to_string(l) + ".";
        std::vector<float> inp = cur;
        std::vector<float> ins[3];
        if (l > 0) {
            auto st = blocks;
            st.push_back(cur);
            auto mixed = mix(st, W.at("attn_q." + std::to_string(l - 1)), T, full ? 3u : 1u);
            ins[0] = mixed[0];
            ins[1] = full ? mixed[1] : mixed[0];
            ins[2] = full ? mixed[2] : mixed[0];
        } else {
            ins[0] = ins[1] = ins[2] = cur;
        }
        if (msgs) {
            ins[0] = control(ins[0], (*msgs)[0], T, l, "attn");
            ins[1] = control(ins[1], (*msgs)[1], T, l, "k");
            ins[2] = control(ins[2], (*msgs)[2], T, l, "v");
        }
        if (full) {
            ins[0] = rms(ins[0], T, H, eps, &W.at(lp + "q_norm"));
            ins[1] = rms(ins[1], T, H, eps, &W.at(lp + "k_norm"));
            ins[2] = rms(ins[2], T, H, eps, &W.at(lp + "v_norm"));
        } else {
            ins[0] = rms(ins[0], T, H, eps, &W.at(lp + "attn_norm"));
            ins[1] = rms(ins[1], T, H, eps, &W.at(lp + "attn_norm"));
            ins[2] = rms(ins[2], T, H, eps, &W.at(lp + "attn_norm"));
        }

        auto q = matmul_nt(ins[0], W.at(lp + "wq"), T, nh * hd, H);
        auto k = conv(matmul_nt(ins[1], W.at(lp + "wk"), T, nkv * hd, H), T, nkv * hd, lp + "k_sconv", full ? &ins[1] : nullptr);
        auto v = conv(matmul_nt(ins[2], W.at(lp + "wv"), T, nkv * hd, H), T, nkv * hd, lp + "v_sconv", full ? &ins[2] : nullptr);
        auto r = matmul_nt(ins[0], W.at(lp + "wr"), T, nh * d_rel, H);
        auto sink = matmul_nt(ins[0], W.at(lp + "sink"), T, nh, H);
        auto gate = matmul_nt(ins[0], W.at(lp + "gate"), T, nh * hd, H);

        // Clip Q, K, R, norm V, log-tau
        const auto& qs = W.at(lp + "q_scale");
        const auto& rs = W.at(lp + "r_scale");
        for (uint32_t t = 0; t < T; ++t) {
            float tau = 1.0f;
            if (full && log_floor > 0.0f) {
                float ratio = static_cast<float>(t + 1u) / log_floor;
                if (ratio > 1.0f) tau = 1.0f + log_alpha * std::log(ratio);
            }
            for (uint32_t h = 0; h < nh; ++h) {
                double qss = 0.0;
                for (uint32_t d = 0; d < hd; ++d) {
                    q[(t * nh + h) * hd + d] *= qs[h * hd + d];
                    double val = q[(t * nh + h) * hd + d];
                    qss += val * val;
                }
                float qm = tau * std::min(1.0f, std::max(0.0f, qk_clip / (static_cast<float>(std::sqrt(qss)) + 1e-6f)));
                for (uint32_t d = 0; d < hd; ++d) q[(t * nh + h) * hd + d] *= qm;

                double rss = 0.0;
                for (uint32_t d = 0; d < d_rel; ++d) {
                    r[(t * nh + h) * d_rel + d] *= rs[h * d_rel + d];
                    double val = r[(t * nh + h) * d_rel + d];
                    rss += val * val;
                }
                float rm = tau * std::min(1.0f, std::max(0.0f, rel_clip / (static_cast<float>(std::sqrt(rss)) + 1e-6f)));
                for (uint32_t d = 0; d < d_rel; ++d) r[(t * nh + h) * d_rel + d] *= rm;
            }
            for (uint32_t kh = 0; kh < nkv; ++kh) {
                double kss = 0.0, vss = 0.0;
                for (uint32_t d = 0; d < hd; ++d) {
                    double kv = k[(t * nkv + kh) * hd + d];
                    double vv = v[(t * nkv + kh) * hd + d];
                    kss += kv * kv;
                    vss += vv * vv;
                }
                float km = std::min(1.0f, std::max(0.0f, qk_clip / (static_cast<float>(std::sqrt(kss)) + 1e-6f)));
                float vir = 1.0f / std::sqrt(static_cast<float>(vss / hd) + eps);
                for (uint32_t d = 0; d < hd; ++d) {
                    k[(t * nkv + kh) * hd + d] *= km;
                    v[(t * nkv + kh) * hd + d] *= vir;
                }
            }
        }

        // Attention with relative bias + sink + sigmoid(gate)
        const uint32_t ext = full ? extent : window;
        const auto& rel_proj = W.at(lp + "rel_proj"); // [d_rel, ext]
        const uint32_t gqa = nh / nkv;
        std::vector<float> ao(static_cast<std::size_t>(T) * nh * hd, 0.0f);
        const float inv_sqhd = 1.0f / std::sqrt(static_cast<float>(hd));
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t j0 = (!full && t + 1u > window) ? (t + 1u - window) : 0u;
            for (uint32_t h = 0; h < nh; ++h) {
                const uint32_t kh = h / gqa;
                std::vector<float> sc(t + 1u - j0);
                float mx = sink[t * nh + h];
                for (uint32_t j = j0; j <= t; ++j) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < hd; ++d) dot += q[(t * nh + h) * hd + d] * k[(j * nkv + kh) * hd + d];
                    double bias = 0.0;
                    uint32_t dist = t - j;
                    if (dist < ext) {
                        for (uint32_t dr = 0; dr < d_rel; ++dr) bias += r[(t * nh + h) * d_rel + dr] * rel_proj[dr * ext + dist];
                    }
                    sc[j - j0] = static_cast<float>(dot) * inv_sqhd + static_cast<float>(bias);
                    mx = std::max(mx, sc[j - j0]);
                }
                double denom = std::exp(static_cast<double>(sink[t * nh + h] - mx));
                for (float& s : sc) { s = std::exp(s - mx); denom += s; }
                for (uint32_t d = 0; d < hd; ++d) {
                    double acc = 0.0;
                    for (uint32_t j = j0; j <= t; ++j) acc += sc[j - j0] * v[(j * nkv + kh) * hd + d];
                    float gv = gate[(t * nh + h) * hd + d];
                    ao[(t * nh + h) * hd + d] = static_cast<float>(acc / denom) / (1.0f + std::exp(-gv));
                }
            }
        }
        auto a = conv(matmul_nt(ao, W.at(lp + "wo"), T, H, nh * hd), T, H, lp + "attn_sconv");
        std::vector<float> next_cur(static_cast<std::size_t>(T) * H);
        if (l % block == 0u) {
            blocks.push_back(inp);
            next_cur = a;
        } else {
            for (std::size_t i = 0; i < next_cur.size(); ++i) next_cur[i] = inp[i] + a[i];
        }

        // MLP input AttnRes + controller + norm + MoE + mlp_sconv
        std::vector<float> ffn_in = next_cur;
        auto st2 = blocks;
        st2.push_back(next_cur);
        auto m = mix(st2, W.at("mlp_q." + std::to_string(l)), T, 1u)[0];
        if (msgs) m = control(m, (*msgs)[3], T, l, "mlp");
        m = rms(m, T, H, eps, &W.at(lp + "mlp_norm"));

        auto rlogits = matmul_nt(m, W.at(lp + "router"), T, E, H);
        const auto& rbias = W.at(lp + "router_bias");
        std::vector<float> moe_out(static_cast<std::size_t>(T) * H, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<float> pr(E), sc(E);
            std::vector<uint32_t> idx(E);
            std::iota(idx.begin(), idx.end(), 0u);
            for (uint32_t e = 0; e < E; ++e) {
                pr[e] = 1.0f / (1.0f + std::exp(-rlogits[t * E + e]));
                sc[e] = pr[e] + rbias[e];
            }
            std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(),
                              [&](uint32_t i, uint32_t j) { return sc[i] != sc[j] ? sc[i] > sc[j] : i < j; });
            float wsum = 0.0f;
            for (uint32_t k_i = 0; k_i < top_k; ++k_i) wsum += pr[idx[k_i]];
            std::vector<float> xt(m.begin() + t * H, m.begin() + (t + 1) * H);
            for (uint32_t k_i = 0; k_i < top_k; ++k_i) {
                uint32_t e = idx[k_i];
                float w = pr[e] / (wsum + 1e-20f) * route_scale;
                auto g = matmul_nt(xt, W.at(lp + "eg." + std::to_string(e)), 1, FF, H);
                auto u = matmul_nt(xt, W.at(lp + "eu." + std::to_string(e)), 1, FF, H);
                std::vector<float> act(FF);
                for (uint32_t d = 0; d < FF; ++d) {
                    float gc = (gate_cap > 0) ? gate_cap * std::tanh(g[d] / gate_cap) : g[d];
                    float a_v = gc / (1.0f + std::exp(-g[d]));
                    float uc = (up_cap > 0) ? up_cap * std::tanh(u[d] / up_cap) : u[d];
                    act[d] = a_v * uc;
                }
                auto y = matmul_nt(act, W.at(lp + "ed." + std::to_string(e)), 1, H, FF);
                for (uint32_t d = 0; d < H; ++d) moe_out[t * H + d] += w * y[d];
            }
        }
        auto y = conv(moe_out, T, H, lp + "mlp_sconv");
        for (std::size_t i = 0; i < next_cur.size(); ++i) next_cur[i] = ffn_in[i] + y[i];
        return next_cur;
    }

    std::vector<float> forward_last_logits(const std::vector<int32_t>& ids) const {
        const uint32_t T = static_cast<uint32_t>(ids.size());
        const auto& emb = W.at("embed");
        std::vector<float> cur(static_cast<std::size_t>(T) * H);
        for (uint32_t t = 0; t < T; ++t) {
            std::memcpy(&cur[t * H], &emb[static_cast<std::size_t>(ids[t]) * H], H * 4);
        }
        cur = rms(cur, T, H, eps, &W.at("embed_norm"));
        std::vector<std::vector<float>> blocks;
        for (uint32_t l = 0; l < cs; ++l) cur = run_layer(l, T, cur, blocks, nullptr);
        auto prelude = cur;
        auto pblocks = blocks;
        for (uint32_t pss = 0; pss < np; ++pss) {
            std::vector<std::vector<float>> bank;
            if (pss > 0) {
                for (std::size_t bi = pblocks.size() + 1; bi < blocks.size(); ++bi) bank.push_back(blocks[bi]);
                bank.push_back(cur);
                cur = prelude;
                blocks = pblocks;
            }
            for (uint32_t l = cs; l < ce; ++l) {
                std::vector<std::vector<float>> msgs;
                if (pss > 0) msgs = mix(bank, W.at("msg_q." + std::to_string(l)), T, 4u);
                cur = run_layer(l, T, cur, blocks, pss > 0 ? &msgs : nullptr);
            }
        }
        for (uint32_t l = ce; l < L; ++l) cur = run_layer(l, T, cur, blocks, nullptr);
        auto fin = blocks;
        fin.push_back(cur);
        auto h = rms(mix(fin, W.at("output_q"), T, 1u)[0], T, H, eps, &W.at("norm"));
        std::vector<float> last_h(h.begin() + (T - 1) * H, h.end());
        auto logits = matmul_nt(last_h, W.at("unembed"), 1, unpadded_vocab, H);
        if (final_cap > 0.0f) {
            for (float& v : logits) v = final_cap * std::tanh(v / final_cap);
        }
        return logits;
    }
};

static double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    SI_CHECK(a.size() == b.size());
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return std::sqrt(num / std::max(den, 1e-18));
}

static int argmax_idx(const std::vector<float>& v) {
    return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin());
}

static void test_chat_template() {
    auto res = ChatTemplateRenderer::render(
        "", "inkling2",
        {{"system", "You are helpful."}, {"user", "Hello!"}},
        true);
    SI_CHECK(res.prompt.find("<|message_system|><|content_text|>You are helpful.<|end_message|>") != std::string::npos);
    SI_CHECK(res.prompt.find("<|message_user|><|content_text|>Hello!<|end_message|>") != std::string::npos);
    SI_CHECK(res.prompt.find("<|message_model|>") != std::string::npos);
    SI_CHECK(!res.stop_sequences.empty());
    std::cout << "  [OK] Inkling 2 chat template formatting\n";
}

// Build a synthetic looped Inkling 2 Mini safetensors checkpoint (BF16 or NVFP4 experts)
static void build_synthetic_inkling2_ckpt(const std::filesystem::path& dir, bool nvfp4_experts, RefInkling2& ref) {
    std::filesystem::create_directories(dir);
    std::mt19937 rng(nvfp4_experts ? 202604u : 202602u);
    auto rand_vec = [&](std::size_t n, float scale) {
        std::normal_distribution<float> dist(0.0f, scale);
        std::vector<float> v(n);
        for (float& x : v) x = dist(rng);
        return v;
    };

    ref.L = 6; ref.H = 64; ref.nh = 4; ref.nkv = 2; ref.hd = 32; ref.d_rel = 8;
    ref.E = 4; ref.top_k = 2; ref.FF = 64; ref.kconv = 4; ref.block = 2;
    ref.window = 6; ref.extent = 8; ref.cs = 2; ref.ce = 4; ref.np = 3;
    ref.vocab = 48; ref.unpadded_vocab = 37; ref.rank = 16;
    ref.eps = 1e-6f; ref.qk_clip = 4.0f; ref.rel_clip = 3.0f;
    ref.log_floor = 4.0f; ref.log_alpha = 0.25f; ref.route_scale = 1.5f;
    ref.gate_cap = 6.0f; ref.up_cap = 8.0f; ref.final_cap = 30.0f;
    ref.is_full = {false, true, false, true, false, true}; // local: [0, 2, 4], full: [1, 3, 5]

    // Write config.json matching Inkling 2 Mini schema
    std::ofstream cf(dir / "config.json");
    cf << R"({
      "model_type": "inkling2_loop",
      "hidden_size": 64,
      "num_hidden_layers": 6,
      "num_attention_heads": 4,
      "num_key_value_heads": 2,
      "head_dim": 32,
      "swa_head_dim": 32,
      "d_rel": 8,
      "rel_extent": 8,
      "sliding_window_size": 6,
      "local_layer_ids": [0, 2, 4],
      "n_layers_per_attn_res_block": 2,
      "sconv_kernel_size": 4,
      "qk_l2_clip_threshold": 4.0,
      "rel_l2_clip_threshold": 3.0,
      "log_scaling_n_floor": 4.0,
      "log_scaling_alpha": 0.25,
      "n_routed_experts": 4,
      "num_experts_per_tok": 2,
      "moe_intermediate_size": 64,
      "route_scale": 1.5,
      "mlp_gate_softcap": 6.0,
      "mlp_up_softcap": 8.0,
      "final_logit_softcapping": 30.0,
      "vocab_size": 48,
      "unpadded_vocab_size": 37,
      "rms_norm_eps": 1e-6,
      "tie_word_embeddings": false,
      "loop_config": {"core_start": 2, "core_end": 4, "num_passes": 3, "gate_rank": 16}
    })";
    cf.close();

    std::vector<StEntry> entries;
    const std::string pfx = "model.llm.";

    auto add_bf16 = [&](const std::string& st_name, const std::string& ref_key, std::vector<uint64_t> sh, float sc) {
        std::size_t n = 1; for (auto d : sh) n *= d;
        std::vector<float> q;
        entries.push_back(make_bf16(pfx + st_name, std::move(sh), rand_vec(n, sc), &q));
        if (!ref_key.empty()) ref.W[ref_key] = std::move(q);
    };
    auto add_f32 = [&](const std::string& st_name, const std::string& ref_key, std::vector<uint64_t> sh, std::vector<float> v) {
        entries.push_back(make_f32(pfx + st_name, std::move(sh), v));
        if (!ref_key.empty()) ref.W[ref_key] = std::move(v);
    };

    add_bf16("embed.weight", "embed", {ref.vocab, ref.H}, 0.5f);
    {
        auto v = rand_vec(ref.H, 0.1f); for (float& x : v) x += 1.0f;
        add_f32("embed_norm.weight", "embed_norm", {ref.H}, v);
        auto vn = rand_vec(ref.H, 0.1f); for (float& x : vn) x += 1.0f;
        add_f32("norm.weight", "norm", {ref.H}, vn);
    }
    {
        std::vector<float> q;
        entries.push_back(make_bf16(pfx + "unembed.weight", {ref.vocab, ref.H}, rand_vec(ref.vocab * ref.H, 0.25f), &q));
        ref.W["unembed"] = std::vector<float>(q.begin(), q.begin() + static_cast<std::size_t>(ref.unpadded_vocab) * ref.H);
    }
    add_f32("attn_res.output_query", "output_q", {1, ref.H}, rand_vec(ref.H, 0.2f));

    // Cross-pass queries
    const uint32_t core_len = ref.ce - ref.cs;
    auto cpq = rand_vec(2u * core_len * ref.H, 0.2f);
    auto cpkv = rand_vec(2u * core_len * ref.H, 0.2f);
    add_f32("middle_cycle_cross_pass_queries", "", {2u * core_len, ref.H}, cpq);
    add_f32("middle_cycle_cross_pass_kv_queries", "", {2u * core_len, ref.H}, cpkv);
    for (uint32_t i = 0; i < core_len; ++i) {
        std::vector<float> mq(4u * ref.H);
        std::memcpy(&mq[0 * ref.H], &cpq[(2 * i) * ref.H], ref.H * 4);
        std::memcpy(&mq[1 * ref.H], &cpkv[(2 * i) * ref.H], ref.H * 4);
        std::memcpy(&mq[2 * ref.H], &cpkv[(2 * i + 1) * ref.H], ref.H * 4);
        std::memcpy(&mq[3 * ref.H], &cpq[(2 * i + 1) * ref.H], ref.H * 4);
        ref.W["msg_q." + std::to_string(ref.cs + i)] = std::move(mq);
    }

    for (uint32_t l = 0; l < ref.L; ++l) {
        const std::string lp = "layers." + std::to_string(l) + ".";
        const std::string ap = lp + "attn.";
        const std::string rk = "l" + std::to_string(l) + ".";
        const bool full = ref.is_full[l];
        const uint32_t ext = full ? ref.extent : ref.window;
        const uint32_t qdim = ref.nh * ref.hd;
        const uint32_t kvdim = ref.nkv * ref.hd;

        if (l > 0) {
            uint32_t nq = full ? 3u : 1u;
            auto v = rand_vec(nq * ref.H, 0.2f);
            if (full) add_f32("attn_res.attn_queries." + std::to_string(l - 1), "attn_q." + std::to_string(l - 1), {3, ref.H}, v);
            else      add_f32("attn_res.attn_queries." + std::to_string(l - 1), "attn_q." + std::to_string(l - 1), {ref.H}, v);
        }
        add_f32("attn_res.mlp_queries." + std::to_string(l), "mlp_q." + std::to_string(l), {1, ref.H}, rand_vec(ref.H, 0.2f));

        if (l >= ref.cs && l < ref.ce) {
            for (const char* w : {"attn", "k", "v", "mlp"}) {
                const std::string cp = lp + "controllers." + w + ".";
                const std::string cr = rk + "ctrl." + w + ".";
                add_bf16(cp + "down_weight",   cr + "down",   {ref.rank, 2u * ref.H}, 0.15f);
                add_bf16(cp + "gain_weight",   cr + "gain",   {ref.H, ref.rank}, 0.15f);
                add_bf16(cp + "forget_weight", cr + "forget", {ref.H, ref.rank}, 0.15f);
            }
        }

        auto mk_norm = [&](const std::string& stn, const std::string& rkn) {
            auto v = rand_vec(ref.H, 0.1f); for (float& x : v) x += 1.0f;
            add_f32(stn, rkn, {ref.H}, v);
        };
        if (full) {
            mk_norm(lp + "q_input_norm.weight", rk + "q_norm");
            mk_norm(lp + "k_input_norm.weight", rk + "k_norm");
            mk_norm(lp + "v_input_norm.weight", rk + "v_norm");
        } else {
            mk_norm(lp + "attn_norm.weight", rk + "attn_norm");
        }
        mk_norm(lp + "mlp_norm.weight", rk + "mlp_norm");

        add_bf16(ap + "wq_du.weight", rk + "wq", {qdim, ref.H}, 0.18f);
        add_bf16(ap + "wk_dv.weight", rk + "wk", {kvdim, ref.H}, 0.18f);
        add_bf16(ap + "wv_dv.weight", rk + "wv", {kvdim, ref.H}, 0.18f);
        add_bf16(ap + "wr_du.weight", rk + "wr", {ref.nh * ref.d_rel, ref.H}, 0.18f);
        add_bf16(ap + "attn_sink_proj.weight", rk + "sink", {ref.nh, ref.H}, 0.15f);
        add_bf16(ap + "gate_attn.weight", rk + "gate", {qdim, ref.H}, 0.18f);
        add_bf16(ap + "wo_ud.weight", rk + "wo", {ref.H, qdim}, 0.18f);

        {
            auto qs = rand_vec(qdim, 0.2f); for (float& x : qs) x = std::abs(x) + 0.5f;
            add_f32(ap + "q_l2_clip.scale", rk + "q_scale", {ref.nh, ref.hd}, qs);
            auto rs = rand_vec(ref.nh * ref.d_rel, 0.2f); for (float& x : rs) x = std::abs(x) + 0.5f;
            add_f32(ap + "rel_l2_clip.scale", rk + "r_scale", {ref.nh, ref.d_rel}, rs);
        }
        add_f32(ap + "rel_logits_proj.proj", rk + "rel_proj", {ref.d_rel, ext}, rand_vec(ref.d_rel * ext, 0.2f));

        // Mix static_w on even layers and PyTorch conv1d weight [C, 1, kconv] on odd layers to test both!
        auto add_sconv = [&](const std::string& st_pfx, const std::string& ref_pfx, uint32_t C) {
            auto taps = rand_vec(ref.kconv * C, 0.15f);
            ref.W[ref_pfx + ".taps"] = taps;
            if ((l & 1u) == 0u) {
                add_f32(st_pfx + ".static_w", "", {ref.kconv, C}, taps);
            } else {
                std::vector<float> conv_w(C * ref.kconv);
                for (uint32_t c = 0; c < C; ++c) {
                    for (uint32_t lag = 0; lag < ref.kconv; ++lag) {
                        conv_w[c * ref.kconv + (ref.kconv - 1u - lag)] = taps[lag * C + c];
                    }
                }
                add_f32(st_pfx + ".weight", "", {C, 1, ref.kconv}, conv_w);
            }
        };
        add_sconv(ap + "k_sconv", rk + "k_sconv", kvdim);
        add_sconv(ap + "v_sconv", rk + "v_sconv", kvdim);
        add_sconv(lp + "attn_sconv", rk + "attn_sconv", ref.H);
        add_sconv(lp + "mlp_sconv", rk + "mlp_sconv", ref.H);
        if (full) {
            add_bf16(ap + "k_sconv.weight_proj", rk + "k_sconv.weight_proj", {ref.nkv * ref.kconv, ref.H}, 0.1f);
            add_bf16(ap + "v_sconv.weight_proj", rk + "v_sconv.weight_proj", {ref.nkv * ref.kconv, ref.H}, 0.1f);
        }

        // MoE router + bias
        add_f32(lp + "mlp.gate.weight", rk + "router", {ref.E, ref.H}, rand_vec(ref.E * ref.H, 0.25f));
        {
            std::vector<float> rb(ref.E);
            for (uint32_t e = 0; e < ref.E; ++e) {
                const uint32_t slot = (e + l) % ref.E;
                rb[e] = (slot == 0) ? 1.2f : (slot == 1 ? 0.8f : (slot == 2 ? -0.8f : -1.2f));
            }
            add_f32(lp + "mlp.gate.bias", rk + "router_bias", {ref.E}, rb);
        }

        // Routed experts: 3D interleaved w13_weight [E, 2*FF, H] and w2_weight [E, H, FF]
        if (!nvfp4_experts) {
            std::vector<float> w13_f(static_cast<std::size_t>(ref.E) * 2u * ref.FF * ref.H);
            std::vector<float> w2_f(static_cast<std::size_t>(ref.E) * ref.H * ref.FF);
            std::vector<float> w13_q, w2_q;
            w13_f = rand_vec(w13_f.size(), 0.18f);
            w2_f = rand_vec(w2_f.size(), 0.18f);
            entries.push_back(make_bf16(pfx + lp + "mlp.experts.w13_weight", {ref.E, 2u * ref.FF, ref.H}, w13_f, &w13_q));
            entries.push_back(make_bf16(pfx + lp + "mlp.experts.w2_weight",  {ref.E, ref.H, ref.FF}, w2_f, &w2_q));
            for (uint32_t e = 0; e < ref.E; ++e) {
                std::vector<float> eg(ref.FF * ref.H), eu(ref.FF * ref.H);
                for (uint32_t r = 0; r < ref.FF; ++r) {
                    std::memcpy(&eg[r * ref.H], &w13_q[(e * 2u * ref.FF + (2u * r + 0u)) * ref.H], ref.H * 4);
                    std::memcpy(&eu[r * ref.H], &w13_q[(e * 2u * ref.FF + (2u * r + 1u)) * ref.H], ref.H * 4);
                }
                ref.W[rk + "eg." + std::to_string(e)] = std::move(eg);
                ref.W[rk + "eu." + std::to_string(e)] = std::move(eu);
                ref.W[rk + "ed." + std::to_string(e)] = std::vector<float>(
                    w2_q.begin() + static_cast<std::size_t>(e) * ref.H * ref.FF,
                    w2_q.begin() + static_cast<std::size_t>(e + 1) * ref.H * ref.FF);
            }
        } else {
            // NVFP4 3D experts: U8 codes + F8_E4M3 scales + F32 _amax [E] + F32 _outer_scale_denominator [1]
            static constexpr float kE2M1[16] = {
                0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
            };
            auto build_nvfp4_3d = [&](const std::string& st_base, uint32_t N_raw, uint32_t K, bool is_w13) {
                StEntry e_w{pfx + st_base, "U8", {ref.E, N_raw, K / 2u}, std::vector<uint8_t>(ref.E * N_raw * (K / 2u))};
                StEntry e_s{pfx + st_base + "_scale", "F8_E4M3", {ref.E, N_raw, K / 16u}, std::vector<uint8_t>(ref.E * N_raw * (K / 16u))};
                std::vector<float> amax(ref.E);
                const float den = 2688.0f;
                for (uint32_t e = 0; e < ref.E; ++e) {
                    amax[e] = 80.0f + 15.0f * static_cast<float>(e);
                    const float d_exp = amax[e] / den;
                    std::vector<float> mat(N_raw * K);
                    for (uint32_t r = 0; r < N_raw; ++r) {
                        for (uint32_t g = 0; g < K / 16u; ++g) {
                            // Valid positive E4M3 codes (0x38 = 1.0, 0x3C = 1.5, 0x40 = 2.0)
                            const uint8_t sc_byte = static_cast<uint8_t>(0x30u + ((e + r + g) % 16u));
                            e_s.bytes[(e * N_raw + r) * (K / 16u) + g] = sc_byte;
                            const float sc_f = fp8_e4m3_to_f32(sc_byte) * d_exp;
                            for (uint32_t k = 0; k < 8u; ++k) {
                                uint8_t lo = static_cast<uint8_t>(rng() & 15u);
                                uint8_t hi = static_cast<uint8_t>(rng() & 15u);
                                e_w.bytes[(e * N_raw + r) * (K / 2u) + g * 8u + k] = static_cast<uint8_t>(lo | (hi << 4u));
                                mat[r * K + g * 16u + 2u * k + 0u] = kE2M1[lo] * sc_f;
                                mat[r * K + g * 16u + 2u * k + 1u] = kE2M1[hi] * sc_f;
                            }
                        }
                    }
                    if (is_w13) {
                        std::vector<float> eg(ref.FF * K), eu(ref.FF * K);
                        for (uint32_t r = 0; r < ref.FF; ++r) {
                            std::memcpy(&eg[r * K], &mat[(2u * r + 0u) * K], K * 4);
                            std::memcpy(&eu[r * K], &mat[(2u * r + 1u) * K], K * 4);
                        }
                        ref.W[rk + "eg." + std::to_string(e)] = std::move(eg);
                        ref.W[rk + "eu." + std::to_string(e)] = std::move(eu);
                    } else {
                        ref.W[rk + "ed." + std::to_string(e)] = std::move(mat);
                    }
                }
                entries.push_back(std::move(e_w));
                entries.push_back(std::move(e_s));
                entries.push_back(make_f32(pfx + st_base + "_amax", {ref.E}, amax));
                entries.push_back(make_f32(pfx + st_base + "_outer_scale_denominator", {1}, {den}));
            };
            build_nvfp4_3d(lp + "mlp.experts.w13_weight", 2u * ref.FF, ref.H, true);
            build_nvfp4_3d(lp + "mlp.experts.w2_weight",  ref.H, ref.FF, false);
        }
    }

    write_safetensors(dir / "model.safetensors", entries);
}

static void run_e2e_suite(DeviceRegistry& reg, bool nvfp4_experts) {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() /
                                      (nvfp4_experts ? "si_test_inkling2_nvfp4" : "si_test_inkling2_bf16");
    std::filesystem::remove_all(dir);
    RefInkling2 ref;
    build_synthetic_inkling2_ckpt(dir, nvfp4_experts, ref);

    auto arch_or = load_model_archive(dir.string());
    SI_CHECK(arch_or.is_ok());
    const auto& archive = **arch_or;
    SI_CHECK(archive.config.is_inkling2());
    SI_CHECK(archive.config.has_loop());
    SI_CHECK(archive.config.num_layer_apps() == 10u);
    SI_CHECK(archive.config.unpadded_vocab_size == 37u);

    const std::vector<int32_t> prompt = {1, 5, 12, 3, 29, 7, 18, 2, 33, 9, 14}; // 11 tokens (tests window=6, extent=8, log_floor=4!)
    const std::vector<int32_t> decode_toks = {4, 21, 11, 6};

    // Full-sequence reference logits at prefill end and after each decode step
    std::vector<int32_t> full_seq = prompt;
    const auto ref_prefill = ref.forward_last_logits(full_seq);
    std::vector<std::vector<float>> ref_dec;
    for (int32_t t : decode_toks) {
        full_seq.push_back(t);
        ref_dec.push_back(ref.forward_last_logits(full_seq));
    }

    Device* cpu = reg.find_device("cpu:0");
    SI_CHECK(cpu != nullptr);
    Device* cuda = reg.find_device("cuda:0");

    auto run_device = [&](const std::string& label, Device* attn_dev, Device* exp0_dev, Device* exp1_dev,
                          KVDType kv_dt, const std::vector<float>& ref_pf,
                          const std::vector<std::vector<float>>& ref_d, double tol, bool check_argmax) {
        PlacementPlan plan;
        plan.embed_device = attn_dev;
        plan.lm_head_device = attn_dev;
        plan.layers.resize(archive.config.num_layers);
        for (uint32_t l = 0; l < archive.config.num_layers; ++l) {
            plan.layers[l].attn_device = attn_dev;
            plan.layers[l].ffn_device = exp0_dev;
            plan.layers[l].expert_devices.resize(archive.config.num_experts);
            for (uint32_t e = 0; e < archive.config.num_experts; ++e) {
                plan.layers[l].expert_devices[e] = (e < archive.config.num_experts / 2u) ? exp0_dev : exp1_dev;
            }
        }
        auto model_or = TransformerModel::load(archive, plan, 64, kv_dt);
        if (!model_or) {
            std::cerr << "Load failed for " << label << ": " << model_or.status().message() << "\n";
            SI_CHECK(false);
        }
        auto& m = **model_or;
        SI_CHECK(m.has_recurrent_state());

        auto pf_or = m.forward(prompt, 0);
        SI_CHECK(pf_or.is_ok());
        SI_CHECK(pf_or->size() == 37u);
        const double pf_rel = rel_l2(*pf_or, ref_pf);

        uint32_t pos = static_cast<uint32_t>(prompt.size());
        std::vector<std::vector<float>> dec_outs;
        double max_dec_rel = 0.0;
        for (std::size_t s = 0; s < decode_toks.size(); ++s) {
            int32_t tok = decode_toks[s];
            auto d_or = m.forward(std::span<const int32_t>(&tok, 1), pos);
            SI_CHECK(d_or.is_ok());
            SI_CHECK(d_or->size() == 37u);
            const double d_rel = rel_l2(*d_or, ref_d[s]);
            max_dec_rel = std::max(max_dec_rel, d_rel);
            dec_outs.push_back(std::move(*d_or));
            ++pos;
        }

        // Verify reset_kv() zeroes all 40 sconv states & KV caches cleanly so re-running is bit-identical!
        m.reset_kv();
        auto pf2_or = m.forward(prompt, 0);
        SI_CHECK(pf2_or.is_ok());
        const double reset_diff = rel_l2(*pf2_or, *pf_or);

        std::cout << "  [Inkling2 " << (nvfp4_experts ? "NVFP4" : "BF16") << " " << label
                  << " kv=" << kv_dtype_name(kv_dt) << "] prefill_rel=" << pf_rel
                  << " max_dec_rel=" << max_dec_rel << " reset_rel=" << reset_diff
                  << " argmax=" << argmax_idx(*pf_or) << "==" << argmax_idx(ref_pf) << "\n";

        SI_CHECK(pf_rel < tol);
        SI_CHECK(max_dec_rel < tol);
        SI_CHECK(reset_diff < 1e-6);
        if (check_argmax) {
            SI_CHECK(argmax_idx(*pf_or) == argmax_idx(ref_pf));
            for (std::size_t s = 0; s < decode_toks.size(); ++s) {
                SI_CHECK(argmax_idx(dec_outs[s]) == argmax_idx(ref_d[s]));
            }
        }
        return std::make_pair(std::move(*pf_or), std::move(dec_outs));
    };

    const auto cpu_f32   = run_device("cpu:0", cpu, cpu, cpu, KVDType::F32,   ref_prefill, ref_dec, 1e-4, true);
    const auto cpu_f16   = run_device("cpu:0", cpu, cpu, cpu, KVDType::F16,   ref_prefill, ref_dec, 2e-2, true);
    const auto cpu_i8    = run_device("cpu:0", cpu, cpu, cpu, KVDType::I8,    ref_prefill, ref_dec, 1.5e-1, false);
    const auto cpu_nvfp4 = run_device("cpu:0", cpu, cpu, cpu, KVDType::NVFP4, ref_prefill, ref_dec, 1.5, false);
    (void)cpu_f32;

    if (cuda) {
        // 1. Exact M=1 step-by-step CUDA check (FP32 activations -> razor-tight < 5e-4 parity vs RefInkling2!)
        {
            PlacementPlan plan;
            plan.embed_device = cuda;
            plan.lm_head_device = cuda;
            plan.layers.resize(archive.config.num_layers);
            for (uint32_t l = 0; l < archive.config.num_layers; ++l) {
                plan.layers[l].attn_device = cuda;
                plan.layers[l].ffn_device = cuda;
                plan.layers[l].expert_devices.assign(archive.config.num_experts, cuda);
            }
            auto m_or = TransformerModel::load(archive, plan, 64, KVDType::F32);
            SI_CHECK(m_or.is_ok());
            std::vector<float> last_logits;
            for (uint32_t p = 0; p < prompt.size(); ++p) {
                int32_t tok = prompt[p];
                auto r = (*m_or)->forward(std::span<const int32_t>(&tok, 1), p);
                SI_CHECK(r.is_ok());
                last_logits = std::move(*r);
            }
            const double step_rel = rel_l2(last_logits, ref_prefill);
            std::cout << "  [Inkling2 " << (nvfp4_experts ? "NVFP4" : "BF16")
                      << " cuda:0 M=1-step-by-step kv=f32] rel=" << step_rel
                      << " argmax=" << argmax_idx(last_logits) << "==" << argmax_idx(ref_prefill) << "\n";
            SI_CHECK(step_rel < 5e-4);
            SI_CHECK(argmax_idx(last_logits) == argmax_idx(ref_prefill));
        }

        // 2. Batched M=11 prefill (uses BF16 cuBLAS Tensor Core activations on CUDA -> ~0.05 rounding, exact argmax!)
        const auto cuda_f32 = run_device("cuda:0 vs ref",           cuda, cuda, cuda, KVDType::F32,   ref_prefill,    ref_dec,         1e-1,  true);
        run_device("hybrid(cuda+cpu) vs ref",                       cuda, cuda, cpu,  KVDType::F32,   ref_prefill,    ref_dec,         1e-1,  true);
        // 3. Quantized KV checks on CUDA vs CUDA F32 (consistent BF16-TC GEMM path!)
        run_device("cuda:0 kv=f16 vs cuda:f32",                     cuda, cuda, cuda, KVDType::F16,   cuda_f32.first, cuda_f32.second, 6e-2,  true);
        run_device("cuda:0 kv=i8 vs cuda:f32",                      cuda, cuda, cuda, KVDType::I8,    cuda_f32.first, cuda_f32.second, 1.5e-1, false);
        run_device("cuda:0 kv=nvfp4 vs cuda:f32",                   cuda, cuda, cuda, KVDType::NVFP4, cuda_f32.first, cuda_f32.second, 1.5,   false);
        (void)cpu_f16; (void)cpu_i8; (void)cpu_nvfp4;
    }

    std::filesystem::remove_all(dir);
    std::cout << "  [OK] Inkling 2 Mini looped (" << (nvfp4_experts ? "NVFP4" : "BF16")
              << ") prefill+decode+reset+parity across CPU" << (cuda ? "+CUDA+Hybrid" : "") << "\n";
}

static void test_kv_quant_inkling2_attn(DeviceRegistry& reg) {
    Device* cpu = reg.find_device("cpu:0");
    Device* cuda = reg.find_device("cuda:0");
    SI_CHECK(cpu != nullptr);
    const uint32_t M = 9, nh = 4, nkv = 2, hd = 64, d_rel = 8, ext = 8;
    std::mt19937 rng(4242);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    auto mk = [&](std::size_t n, float bias = 0.0f) {
        std::vector<float> v(n);
        for (float& x : v) x = dist(rng) + bias;
        return v;
    };
    const auto q_init = mk(M * nh * hd);
    const auto qs_v   = mk(nh * hd, 1.0f);
    const auto k_v    = mk(M * nkv * hd);
    const auto v_v    = mk(M * nkv * hd);
    const auto r_init = mk(M * nh * d_rel);
    const auto rs_v   = mk(nh * d_rel, 1.0f);
    const auto rel_v  = mk(ext * d_rel);
    const auto sink_v = mk(M * nh);
    const auto gate_v = mk(M * nh * hd);

    auto run_one = [&](Device* d, KVDType kv_dt) {
        auto up = [&](const std::vector<float>& vec) {
            auto b = d->allocate(vec.size() * 4, MemDomain::DeviceLocal);
            SI_CHECK(b.is_ok());
            SI_CHECK(d->copy_to_device(**b, 0, vec.data(), vec.size() * 4).is_ok());
            return std::move(*b);
        };
        auto qb = up(q_init), qsb = up(qs_v), kb = up(k_v), vb = up(v_v);
        auto rb = up(r_init), rsb = up(rs_v), relb = up(rel_v), sinkb = up(sink_v), gateb = up(gate_v);
        const std::size_t kv_bytes = static_cast<std::size_t>(M) * nkv * kv_head_stride_bytes(kv_dt, hd);
        auto kc = d->allocate(kv_bytes, MemDomain::DeviceLocal); SI_CHECK(kc.is_ok());
        auto vc = d->allocate(kv_bytes, MemDomain::DeviceLocal); SI_CHECK(vc.is_ok());
        auto ob = d->allocate(M * nh * hd * 4, MemDomain::DeviceLocal); SI_CHECK(ob.is_ok());
        SI_CHECK(d->op_inkling2_l2clip_vnorm_kv_store(
            d->default_stream(), *qb, *qsb, *kb, *vb, *rb, *rsb, **kc, **vc,
            M, 0, nh, nkv, hd, d_rel, 4.0f, 3.0f, 4.0f, 0.25f, 1e-6f, kv_dt).is_ok());
        SI_CHECK(d->op_inkling2_attn_rel_sink(
            d->default_stream(), *qb, **kc, **vc, *rb, *relb, *sinkb, *gateb, **ob,
            M, M, 0, nh, nkv, hd, d_rel, ext, 0, kv_dt).is_ok());
        std::vector<float> out(M * nh * hd);
        SI_CHECK(d->copy_from_device(out.data(), **ob, 0, out.size() * 4).is_ok());
        return out;
    };

    const auto ref_f32 = run_one(cpu, KVDType::F32);
    const std::pair<KVDType, double> cases[] = {
        {KVDType::F32, 1e-6}, {KVDType::F16, 2e-3}, {KVDType::I8, 2e-2}, {KVDType::NVFP4, 1.2e-1}
    };
    for (auto [dt, tol] : cases) {
        auto c_out = run_one(cpu, dt);
        const double c_rel = rel_l2(c_out, ref_f32);
        SI_CHECK(c_rel < tol);
        if (cuda) {
            auto g_out = run_one(cuda, dt);
            const double cg_rel = rel_l2(g_out, c_out);
            SI_CHECK(cg_rel < 2e-3);
            std::cout << "  [Inkling2 Attn KV=" << kv_dtype_name(dt) << "] cpu_vs_f32=" << c_rel
                      << " cuda_vs_cpu=" << cg_rel << "\n";
        }
    }
    // Also verify Split-K decode path (M=1, seq_kv=320 >= 256) on CUDA vs CPU across F32/F16/I8/NVFP4!
    if (cuda) {
        const uint32_t S = 320;
        const auto q1 = mk(nh * hd), kS = mk(S * nkv * hd), vS = mk(S * nkv * hd), r1 = mk(nh * d_rel);
        const auto s1 = mk(nh), g1 = mk(nh * hd);
        auto run_sk = [&](Device* d, KVDType dt) {
            auto up = [&](const std::vector<float>& vec) {
                auto b = d->allocate(vec.size() * 4, MemDomain::DeviceLocal); SI_CHECK(b.is_ok());
                SI_CHECK(d->copy_to_device(**b, 0, vec.data(), vec.size() * 4).is_ok());
                return std::move(*b);
            };
            auto qb = up(q1), qsb = up(qs_v), kb = up(kS), vb = up(vS), rb = up(r1), rsb = up(rs_v);
            auto relb = up(rel_v), sb = up(s1), gb = up(g1);
            const std::size_t kvb = static_cast<std::size_t>(S) * nkv * kv_head_stride_bytes(dt, hd);
            auto kc = d->allocate(kvb, MemDomain::DeviceLocal); SI_CHECK(kc.is_ok());
            auto vc = d->allocate(kvb, MemDomain::DeviceLocal); SI_CHECK(vc.is_ok());
            auto ob = d->allocate(nh * hd * 4, MemDomain::DeviceLocal); SI_CHECK(ob.is_ok());
            // Store S-1 prefix KV + decode token at pos S-1
            auto qdummy = up(mk((S - 1) * nh * hd)), rdummy = up(mk((S - 1) * nh * d_rel));
            SI_CHECK(d->op_inkling2_l2clip_vnorm_kv_store(
                d->default_stream(), *qdummy, *qsb, *kb, *vb, *rdummy, *rsb, **kc, **vc,
                S - 1, 0, nh, nkv, hd, d_rel, 4.0f, 3.0f, 4.0f, 0.25f, 1e-6f, dt).is_ok());
            auto kl = up(std::vector<float>(kS.begin() + (S - 1) * nkv * hd, kS.end()));
            auto vl = up(std::vector<float>(vS.begin() + (S - 1) * nkv * hd, vS.end()));
            SI_CHECK(d->op_inkling2_l2clip_vnorm_kv_store(
                d->default_stream(), *qb, *qsb, *kl, *vl, *rb, *rsb, **kc, **vc,
                1, S - 1, nh, nkv, hd, d_rel, 4.0f, 3.0f, 4.0f, 0.25f, 1e-6f, dt).is_ok());
            SI_CHECK(d->op_inkling2_attn_rel_sink(
                d->default_stream(), *qb, **kc, **vc, *rb, *relb, *sb, *gb, **ob,
                1, S, S - 1, nh, nkv, hd, d_rel, ext, 0, dt).is_ok());
            std::vector<float> out(nh * hd);
            SI_CHECK(d->copy_from_device(out.data(), **ob, 0, out.size() * 4).is_ok());
            return out;
        };
        for (KVDType dt : {KVDType::F32, KVDType::F16, KVDType::I8, KVDType::NVFP4}) {
            auto c_o = run_sk(cpu, dt);
            auto g_o = run_sk(cuda, dt);
            const double drel = rel_l2(g_o, c_o);
            std::cout << "  [Inkling2 SplitK M=1 ctx=320 KV=" << kv_dtype_name(dt) << "] cuda_vs_cpu=" << drel << "\n";
            SI_CHECK(drel < 1e-4);
        }
    }
    // Tiled prefill attention parity (M=19 non-mult-4, hd=128, window=0 and window=12)
    if (cuda) {
        const uint32_t MP = 19, pnh = 4, pnkv = 2, phd = 128, pdrel = 16, pext = 32;
        auto qp = mk(MP * pnh * phd);
        auto kp = mk(MP * pnkv * phd);
        auto vp = mk(MP * pnkv * phd);
        auto rp = mk(MP * pnh * pdrel);
        auto rpp = mk(pext * pdrel);
        auto sp = mk(MP * pnh);
        auto gp = mk(MP * pnh * phd);
        auto run_pf = [&](Device* dev, KVDType dt, uint32_t win) {
            const std::size_t kvb = static_cast<std::size_t>(MP) * pnkv * kv_head_stride_bytes(dt, phd);
            auto qb = dev->allocate(qp.size() * 4, MemDomain::DeviceLocal); SI_CHECK(qb.is_ok());
            auto kb = dev->allocate(kp.size() * 4, MemDomain::DeviceLocal); SI_CHECK(kb.is_ok());
            auto vb = dev->allocate(vp.size() * 4, MemDomain::DeviceLocal); SI_CHECK(vb.is_ok());
            auto rb = dev->allocate(rp.size() * 4, MemDomain::DeviceLocal); SI_CHECK(rb.is_ok());
            auto rpb = dev->allocate(rpp.size() * 4, MemDomain::DeviceLocal); SI_CHECK(rpb.is_ok());
            auto sb = dev->allocate(sp.size() * 4, MemDomain::DeviceLocal); SI_CHECK(sb.is_ok());
            auto gb = dev->allocate(gp.size() * 4, MemDomain::DeviceLocal); SI_CHECK(gb.is_ok());
            auto kc = dev->allocate(kvb, MemDomain::DeviceLocal); SI_CHECK(kc.is_ok());
            auto vc = dev->allocate(kvb, MemDomain::DeviceLocal); SI_CHECK(vc.is_ok());
            auto ob = dev->allocate(qp.size() * 4, MemDomain::DeviceLocal); SI_CHECK(ob.is_ok());
            SI_CHECK(dev->copy_to_device(**qb, 0, qp.data(), qp.size() * 4).is_ok());
            SI_CHECK(dev->copy_to_device(**kb, 0, kp.data(), kp.size() * 4).is_ok());
            SI_CHECK(dev->copy_to_device(**vb, 0, vp.data(), vp.size() * 4).is_ok());
            SI_CHECK(dev->copy_to_device(**rb, 0, rp.data(), rp.size() * 4).is_ok());
            SI_CHECK(dev->copy_to_device(**rpb, 0, rpp.data(), rpp.size() * 4).is_ok());
            SI_CHECK(dev->copy_to_device(**sb, 0, sp.data(), sp.size() * 4).is_ok());
            SI_CHECK(dev->copy_to_device(**gb, 0, gp.data(), gp.size() * 4).is_ok());
            auto qsb = dev->allocate(pnh * phd * 4, MemDomain::DeviceLocal); SI_CHECK(qsb.is_ok());
            auto rsb = dev->allocate(pnh * pdrel * 4, MemDomain::DeviceLocal); SI_CHECK(rsb.is_ok());
            std::vector<float> qones(pnh * phd, 1.0f), rones(pnh * pdrel, 1.0f);
            SI_CHECK(dev->copy_to_device(**qsb, 0, qones.data(), qones.size() * 4).is_ok());
            SI_CHECK(dev->copy_to_device(**rsb, 0, rones.data(), rones.size() * 4).is_ok());
            SI_CHECK(dev->op_inkling2_l2clip_vnorm_kv_store(dev->default_stream(), **qb, **qsb, **kb, **vb, **rb, **rsb, **kc, **vc,
                                                           MP, 0, pnh, pnkv, phd, pdrel, 10.0f, 10.0f, 64.0f, 0.5f, 1e-6f, dt).is_ok());
            SI_CHECK(dev->op_inkling2_attn_rel_sink(dev->default_stream(), **qb, **kc, **vc, **rb, **rpb, **sb, **gb, **ob,
                                                    MP, MP, 0, pnh, pnkv, phd, pdrel, pext, win, dt).is_ok());
            SI_CHECK(dev->synchronize().is_ok());
            std::vector<float> out(qp.size());
            SI_CHECK(dev->copy_from_device(out.data(), **ob, 0, out.size() * 4).is_ok());
            return out;
        };
        for (uint32_t win : {0u, 12u}) {
            for (KVDType dt : {KVDType::F32, KVDType::F16, KVDType::I8, KVDType::NVFP4}) {
                auto c_o = run_pf(cpu, dt, win);
                auto g_o = run_pf(cuda, dt, win);
                const double drel = rel_l2(g_o, c_o);
                const double tol = (dt == KVDType::NVFP4) ? 2e-2 : 2e-3;
                std::cout << "  [Inkling2 Prefill M=19 hd=128 win=" << win << " KV=" << kv_dtype_name(dt) << "] cuda_vs_cpu=" << drel << "\n";
                SI_CHECK(drel < tol);
            }
        }
    }
    // Bit-exact CPU AVX2 dequantize_mxfp8_planar_row parity (including 0x7F/0xFF NaN -> 0 and E8M0 edge scales)
    {
        constexpr uint32_t DK = 256u;
        std::vector<uint8_t> dq_w(DK), dq_s(DK >> 5u);
        for (uint32_t i = 0; i < DK; ++i) dq_w[i] = static_cast<uint8_t>(i); // covers all 256 FP8 E4M3 codes incl. 0x7F/0xFF!
        const uint8_t edge_e[8] = {0u, 1u, 64u, 127u, 128u, 134u, 254u, 255u};
        for (uint32_t b = 0; b < 8u; ++b) dq_s[b] = edge_e[b];
        std::vector<float> got_dq(DK, -1.0f);
        dequantize_mxfp8_planar_row(dq_w.data(), dq_s.data(), got_dq.data(), DK);
        for (uint32_t i = 0; i < DK; ++i) {
            const float sc = ue8m0_to_f32(dq_s[i >> 5u]);
            const uint8_t q = dq_w[i];
            const float expected = (((q & 0x7Fu) == 0x7Fu) ? 0.0f : fp8_e4m3_to_f32(q)) * sc;
            if (std::isinf(expected)) {
                SI_CHECK(std::isinf(got_dq[i]) && std::signbit(got_dq[i]) == std::signbit(expected));
            } else {
                SI_CHECK(std::fabs(got_dq[i] - expected) <= 1e-7f * std::max(1.0f, std::fabs(expected)));
            }
        }
    }
    // Native CUDA MXFP8 GEMV (M=1, 7) & FP16 Tensor Core GEMM (M=19, 128) parity vs CPU
    if (cuda) {
        const uint32_t N = 131, K = 256;
        const std::size_t rb = K + (K >> 5u);
        std::vector<uint8_t> w_mxfp8(static_cast<std::size_t>(N) * rb);
        std::uniform_int_distribution<int> bdist(0, 255);
        std::uniform_int_distribution<int> edist(120, 130);
        for (uint32_t r = 0; r < N; ++r) {
            uint8_t* row = w_mxfp8.data() + static_cast<std::size_t>(r) * rb;
            for (uint32_t k = 0; k < K; ++k) {
                uint8_t q = static_cast<uint8_t>(bdist(rng));
                if ((q & 0x7Fu) == 0x7Fu) q = 0x38u;
                row[k] = q;
            }
            for (uint32_t b = 0; b < (K >> 5u); ++b) row[K + b] = static_cast<uint8_t>(edist(rng));
        }
        auto wc = cpu->allocate(w_mxfp8.size(), MemDomain::DeviceLocal); SI_CHECK(wc.is_ok());
        auto wg = cuda->allocate(w_mxfp8.size(), MemDomain::DeviceLocal); SI_CHECK(wg.is_ok());
        SI_CHECK(cpu->copy_to_device(**wc, 0, w_mxfp8.data(), w_mxfp8.size()).is_ok());
        SI_CHECK(cuda->copy_to_device(**wg, 0, w_mxfp8.data(), w_mxfp8.size()).is_ok());
        for (uint32_t M_t : {1u, 7u, 19u, 128u}) {
            auto a_v = mk(static_cast<std::size_t>(M_t) * K);
            auto ac = cpu->allocate(a_v.size() * 4, MemDomain::DeviceLocal); SI_CHECK(ac.is_ok());
            auto ag = cuda->allocate(a_v.size() * 4, MemDomain::DeviceLocal); SI_CHECK(ag.is_ok());
            auto cc = cpu->allocate(static_cast<std::size_t>(M_t) * N * 4, MemDomain::DeviceLocal); SI_CHECK(cc.is_ok());
            auto cg = cuda->allocate(static_cast<std::size_t>(M_t) * N * 4, MemDomain::DeviceLocal); SI_CHECK(cg.is_ok());
            SI_CHECK(cpu->copy_to_device(**ac, 0, a_v.data(), a_v.size() * 4).is_ok());
            SI_CHECK(cuda->copy_to_device(**ag, 0, a_v.data(), a_v.size() * 4).is_ok());
            GemmParams gp{.M = M_t, .N = N, .K = K, .trans_b = true, .alpha = 0.75f, .beta = 0.0f, .b_dtype = DType::MXFP8};
            SI_CHECK(cpu->op_gemm(cpu->default_stream(), **ac, **wc, **cc, gp).is_ok());
            SI_CHECK(cuda->op_gemm(cuda->default_stream(), **ag, **wg, **cg, gp).is_ok());
            SI_CHECK(cuda->synchronize().is_ok());
            std::vector<float> ref(static_cast<std::size_t>(M_t) * N), got(static_cast<std::size_t>(M_t) * N);
            SI_CHECK(cpu->copy_from_device(ref.data(), **cc, 0, ref.size() * 4).is_ok());
            SI_CHECK(cuda->copy_from_device(got.data(), **cg, 0, got.size() * 4).is_ok());
            const double drel = rel_l2(got, ref);
            std::cout << "  [Inkling2 MXFP8 GEMM M=" << M_t << " N=" << N << " K=" << K << "] cuda_vs_cpu=" << drel << "\n";
            SI_CHECK(drel < 3e-3);
        }
    }
    std::cout << "  [OK] Inkling 2 L2-clip + V-norm + KV-quant (F32/F16/I8/NVFP4) + rel-bias/sink + Split-K + FA2 TC Prefill + MXFP8 parity\n";
}

// Optional full-shape Inkling 2 Mini RTX 5080 kernel throughput microbenchmark (SI_BENCH_INKLING2=1)
static void bench_inkling2_full_shape(DeviceRegistry& reg) {
    const char* env = std::getenv("SI_BENCH_INKLING2");
    if (!env || env[0] != '1') return;
    Device* dev = reg.find_device("cuda:0");
    if (!dev) dev = reg.find_device("cpu:0");
    if (!dev) return;

    // Inkling 2 Mini typical dimensions: H=2048, nh=16, nkv=4, hd=128, d_rel=16, extent=1024, kconv=4, ctx=4096
    const uint32_t H = 2048, nh = 16, nkv = 4, hd = 128, d_rel = 16, ext = 1024, kconv = 4, ctx = 4096;
    auto alloc_f = [&](std::size_t n) {
        auto b = dev->allocate(n * sizeof(float), MemDomain::DeviceLocal);
        SI_CHECK(b.is_ok());
        std::vector<float> z(n, 0.05f);
        SI_CHECK(dev->copy_to_device(**b, 0, z.data(), n * sizeof(float)).is_ok());
        return std::move(*b);
    };

    auto q = alloc_f(nh * hd);
    auto qs = alloc_f(nh * hd);
    auto ksrc = alloc_f(nkv * hd);
    auto vsrc = alloc_f(nkv * hd);
    auto r = alloc_f(nh * d_rel);
    auto rs = alloc_f(nh * d_rel);
    auto relp = alloc_f(ext * d_rel);
    auto sink = alloc_f(nh);
    auto gate = alloc_f(nh * hd);
    auto out = alloc_f(nh * hd);
    auto taps = alloc_f(kconv * H);
    auto sstate = alloc_f((kconv - 1) * H);
    auto xh = alloc_f(H);
    auto yh = alloc_f(H);
    auto st0 = alloc_f(H), st1 = alloc_f(H), st2 = alloc_f(H), st3 = alloc_f(H);
    auto resq = alloc_f(3 * H);
    auto mixout = alloc_f(3 * H);
    const Buffer* sptrs[4] = {st0.get(), st1.get(), st2.get(), st3.get()};

    for (KVDType kv_dt : {KVDType::F16, KVDType::NVFP4}) {
        const std::size_t kv_bytes = static_cast<std::size_t>(ctx) * nkv * kv_head_stride_bytes(kv_dt, hd);
        auto kc = dev->allocate(kv_bytes, MemDomain::DeviceLocal); SI_CHECK(kc.is_ok());
        auto vc = dev->allocate(kv_bytes, MemDomain::DeviceLocal); SI_CHECK(vc.is_ok());
        SI_CHECK(dev->fill_zero(dev->default_stream(), **kc, 0, kv_bytes).is_ok());
        SI_CHECK(dev->fill_zero(dev->default_stream(), **vc, 0, kv_bytes).is_ok());

        // Warmup
        for (int i = 0; i < 10; ++i) {
            SI_CHECK(dev->op_inkling2_attn_rel_sink(dev->default_stream(), *q, **kc, **vc, *r, *relp, *sink, *gate, *out,
                                                 1, ctx, ctx - 1, nh, nkv, hd, d_rel, ext, 0, kv_dt).is_ok());
        }
        dev->synchronize();
        Timer t;
        const int iters = 200;
        for (int i = 0; i < iters; ++i) {
            SI_CHECK(dev->op_inkling2_attn_rel_sink(dev->default_stream(), *q, **kc, **vc, *r, *relp, *sink, *gate, *out,
                                                 1, ctx, ctx - 1, nh, nkv, hd, d_rel, ext, 0, kv_dt).is_ok());
        }
        dev->synchronize();
        const double ms = t.elapsed_ms() / iters;
        std::cout << "[Inkling2-Mini Bench " << dev->info().id << " kv=" << kv_dtype_name(kv_dt)
                  << " ctx=" << ctx << " M=1] attn_rel_sink=" << ms << "ms (48 apps=" << (ms * 48.0) << "ms)\n";
    }

    dev->synchronize();
    Timer ts;
    for (int i = 0; i < 480; ++i) {
        SI_CHECK(dev->op_inkling2_attn_res_mix(dev->default_stream(), sptrs, 4, *resq, *mixout, 1, 3, H, 1e-6f).is_ok());
        SI_CHECK(dev->op_inkling2_sconv_res(dev->default_stream(), *xh, *taps, nullptr, *sstate, *yh, 1, H, 0, kconv, true).is_ok());
    }
    dev->synchronize();
    const double aux_48 = ts.elapsed_ms() / 10.0;
    std::cout << "[Inkling2-Mini Bench " << dev->info().id
              << " M=1] 48x(attn_res_mix+sconv_res)=" << aux_48 << "ms\n";

    // Full-shape M=512 prefill tiled attention benchmark (ctx=512 and ctx=4096)
    const uint32_t MP = 512;
    auto qp = alloc_f(static_cast<std::size_t>(MP) * nh * hd);
    auto rp = alloc_f(static_cast<std::size_t>(MP) * nh * d_rel);
    auto sp = alloc_f(static_cast<std::size_t>(MP) * nh);
    auto gp = alloc_f(static_cast<std::size_t>(MP) * nh * hd);
    auto op = alloc_f(static_cast<std::size_t>(MP) * nh * hd);
    for (KVDType kv_dt : {KVDType::F16, KVDType::NVFP4}) {
        const std::size_t kv_bytes = static_cast<std::size_t>(ctx) * nkv * kv_head_stride_bytes(kv_dt, hd);
        auto kc = dev->allocate(kv_bytes, MemDomain::DeviceLocal); SI_CHECK(kc.is_ok());
        auto vc = dev->allocate(kv_bytes, MemDomain::DeviceLocal); SI_CHECK(vc.is_ok());
        SI_CHECK(dev->fill_zero(dev->default_stream(), **kc, 0, kv_bytes).is_ok());
        SI_CHECK(dev->fill_zero(dev->default_stream(), **vc, 0, kv_bytes).is_ok());
        for (uint32_t seq_len : {512u, 4096u}) {
            const uint32_t po = seq_len - MP;
            for (int i = 0; i < 3; ++i) {
                SI_CHECK(dev->op_inkling2_attn_rel_sink(dev->default_stream(), *qp, **kc, **vc, *rp, *relp, *sp, *gp, *op,
                                                     MP, seq_len, po, nh, nkv, hd, d_rel, ext, 0, kv_dt).is_ok());
            }
            dev->synchronize();
            Timer tp;
            const int iters = 20;
            for (int i = 0; i < iters; ++i) {
                SI_CHECK(dev->op_inkling2_attn_rel_sink(dev->default_stream(), *qp, **kc, **vc, *rp, *relp, *sp, *gp, *op,
                                                     MP, seq_len, po, nh, nkv, hd, d_rel, ext, 0, kv_dt).is_ok());
            }
            dev->synchronize();
            const double ms = tp.elapsed_ms() / iters;
            std::cout << "[Inkling2-Mini Bench " << dev->info().id << " kv=" << kv_dtype_name(kv_dt)
                      << " ctx=" << seq_len << " M=" << MP << "] attn_rel_sink=" << ms
                      << "ms (48 apps=" << (ms * 48.0) << "ms)\n";
        }
    }

    // Hybrid CPU+GPU NVFP4 SiTU MoE benchmark (6 experts on cuda:0 + 2 experts on cpu:0, Inkling 2 Mini H=2048, FF=1536)
    Device* cpu = reg.find_device("cpu:0");
    if (cpu && dev != cpu) {
        const uint32_t FF = 1536;
        const std::size_t wb_g = static_cast<std::size_t>(FF) * (H / 16u) * 9u;
        const std::size_t wb_d = static_cast<std::size_t>(H) * (FF / 16u) * 9u;
        auto mk_nvfp4 = [&](Device* d, std::size_t bytes) {
            auto b = d->allocate(bytes, MemDomain::DeviceLocal); SI_CHECK(b.is_ok());
            std::vector<uint8_t> raw(bytes, 0x22);
            SI_CHECK(d->copy_to_device(**b, 0, raw.data(), bytes).is_ok());
            return std::move(*b);
        };
        auto g_gpu = mk_nvfp4(dev, wb_g), u_gpu = mk_nvfp4(dev, wb_g), d_gpu = mk_nvfp4(dev, wb_d);
        auto g_cpu = mk_nvfp4(cpu, wb_g), u_cpu = mk_nvfp4(cpu, wb_g), d_cpu = mk_nvfp4(cpu, wb_d);
        auto xg = alloc_f(H), gg = alloc_f(FF), ug = alloc_f(FF), ag = alloc_f(FF), yg = alloc_f(H), moeg = alloc_f(H);
        auto xc = cpu->allocate(H * 4, MemDomain::DeviceLocal); SI_CHECK(xc.is_ok());
        auto gc = cpu->allocate(FF * 4, MemDomain::DeviceLocal); SI_CHECK(gc.is_ok());
        auto uc = cpu->allocate(FF * 4, MemDomain::DeviceLocal); SI_CHECK(uc.is_ok());
        auto ac = cpu->allocate(FF * 4, MemDomain::DeviceLocal); SI_CHECK(ac.is_ok());
        auto yc = cpu->allocate(H * 4, MemDomain::DeviceLocal); SI_CHECK(yc.is_ok());
        std::vector<float> zH(H, 0.05f);
        SI_CHECK(cpu->copy_to_device(**xc, 0, zH.data(), H * 4).is_ok());
        auto run_step = [&](int n_gpu, int n_cpu) {
            for (int e = 0; e < n_gpu; ++e) {
                SI_CHECK(dev->op_gemm(dev->default_stream(), *xg, *g_gpu, *gg, {.M=1,.N=FF,.K=H,.trans_b=true,.b_dtype=DType::NVFP4}).is_ok());
                SI_CHECK(dev->op_gemm(dev->default_stream(), *xg, *u_gpu, *ug, {.M=1,.N=FF,.K=H,.trans_b=true,.b_dtype=DType::NVFP4}).is_ok());
                SI_CHECK(dev->op_inkling2_situ_mul(dev->default_stream(), *gg, *ug, *ag, FF, 20.0f, 20.0f).is_ok());
                SI_CHECK(dev->op_gemm(dev->default_stream(), *ag, *d_gpu, *yg, {.M=1,.N=H,.K=FF,.trans_b=true,.b_dtype=DType::NVFP4}).is_ok());
                SI_CHECK(dev->op_scale_add(dev->default_stream(), *yg, *moeg, {.count=H,.scale=0.125f}).is_ok());
            }
            for (int e = 0; e < n_cpu; ++e) {
                SI_CHECK(cpu->op_gemm(cpu->default_stream(), **xc, *g_cpu, **gc, {.M=1,.N=FF,.K=H,.trans_b=true,.b_dtype=DType::NVFP4}).is_ok());
                SI_CHECK(cpu->op_gemm(cpu->default_stream(), **xc, *u_cpu, **uc, {.M=1,.N=FF,.K=H,.trans_b=true,.b_dtype=DType::NVFP4}).is_ok());
                SI_CHECK(cpu->op_inkling2_situ_mul(cpu->default_stream(), **gc, **uc, **ac, FF, 20.0f, 20.0f).is_ok());
                SI_CHECK(cpu->op_gemm(cpu->default_stream(), **ac, *d_cpu, **yc, {.M=1,.N=H,.K=FF,.trans_b=true,.b_dtype=DType::NVFP4}).is_ok());
            }
            dev->synchronize();
        };
        run_step(8, 0);
        Timer t8;
        for (int i = 0; i < 48; ++i) run_step(8, 0);
        const double ms_gpu8 = t8.elapsed_ms();
        run_step(6, 2);
        Timer t62;
        for (int i = 0; i < 48; ++i) run_step(6, 2);
        const double ms_hyb = t62.elapsed_ms();
        std::cout << "[Inkling2-Mini Bench NVFP4 MoE H=2048 FF=1536 top_k=8 M=1] 48x(8gpu)=" << ms_gpu8
                  << "ms  48x(6gpu+2cpu)=" << ms_hyb << "ms\n";

        // Full-shape MXFP8 (4 coda layers) M=1 decode & M=512 prefill + Hybrid 56gpu+8cpu M=512 prefill benchmark
        const std::size_t mx_g = static_cast<std::size_t>(FF) * (H + (H >> 5u));
        const std::size_t mx_d = static_cast<std::size_t>(H) * (FF + (FF >> 5u));
        auto mk_mxfp8 = [&](Device* d, std::size_t bytes) {
            auto b = d->allocate(bytes, MemDomain::DeviceLocal); SI_CHECK(b.is_ok());
            std::vector<uint8_t> raw(bytes, 0x38);
            SI_CHECK(d->copy_to_device(**b, 0, raw.data(), bytes).is_ok());
            return std::move(*b);
        };
        auto mxg_g = mk_mxfp8(dev, mx_g), mxu_g = mk_mxfp8(dev, mx_g), mxd_g = mk_mxfp8(dev, mx_d);
        auto mxg_c = mk_mxfp8(cpu, mx_g), mxu_c = mk_mxfp8(cpu, mx_g), mxd_c = mk_mxfp8(cpu, mx_d);
        const uint32_t M_exp = 64u;
        auto xmg = alloc_f(static_cast<std::size_t>(M_exp) * H);
        auto gmg = alloc_f(static_cast<std::size_t>(M_exp) * FF);
        auto umg = alloc_f(static_cast<std::size_t>(M_exp) * FF);
        auto amg = alloc_f(static_cast<std::size_t>(M_exp) * FF);
        auto ymg = alloc_f(static_cast<std::size_t>(M_exp) * H);
        auto xmc = cpu->allocate(static_cast<std::size_t>(M_exp) * H * 4, MemDomain::DeviceLocal); SI_CHECK(xmc.is_ok());
        auto gmc = cpu->allocate(static_cast<std::size_t>(M_exp) * FF * 4, MemDomain::DeviceLocal); SI_CHECK(gmc.is_ok());
        auto umc = cpu->allocate(static_cast<std::size_t>(M_exp) * FF * 4, MemDomain::DeviceLocal); SI_CHECK(umc.is_ok());
        auto amc = cpu->allocate(static_cast<std::size_t>(M_exp) * FF * 4, MemDomain::DeviceLocal); SI_CHECK(amc.is_ok());
        auto ymc = cpu->allocate(static_cast<std::size_t>(M_exp) * H * 4, MemDomain::DeviceLocal); SI_CHECK(ymc.is_ok());
        std::vector<float> zM(static_cast<std::size_t>(M_exp) * H, 0.05f);
        SI_CHECK(cpu->copy_to_device(**xmc, 0, zM.data(), zM.size() * 4).is_ok());

        auto run_mx_layer = [&](uint32_t me, int ng, int nc) {
            for (int e = 0; e < ng; ++e) {
                SI_CHECK(dev->op_gemm(dev->default_stream(), *xmg, *mxg_g, *gmg, {.M=me,.N=FF,.K=H,.trans_b=true,.b_dtype=DType::MXFP8}).is_ok());
                SI_CHECK(dev->op_gemm(dev->default_stream(), *xmg, *mxu_g, *umg, {.M=me,.N=FF,.K=H,.trans_b=true,.b_dtype=DType::MXFP8}).is_ok());
                SI_CHECK(dev->op_inkling2_situ_mul(dev->default_stream(), *gmg, *umg, *amg, static_cast<std::size_t>(me) * FF, 20.0f, 20.0f).is_ok());
                SI_CHECK(dev->op_gemm(dev->default_stream(), *amg, *mxd_g, *ymg, {.M=me,.N=H,.K=FF,.trans_b=true,.b_dtype=DType::MXFP8}).is_ok());
            }
            for (int e = 0; e < nc; ++e) {
                SI_CHECK(cpu->op_gemm(cpu->default_stream(), **xmc, *mxg_c, **gmc, {.M=me,.N=FF,.K=H,.trans_b=true,.b_dtype=DType::MXFP8}).is_ok());
                SI_CHECK(cpu->op_gemm(cpu->default_stream(), **xmc, *mxu_c, **umc, {.M=me,.N=FF,.K=H,.trans_b=true,.b_dtype=DType::MXFP8}).is_ok());
                SI_CHECK(cpu->op_inkling2_situ_mul(cpu->default_stream(), **gmc, **umc, **amc, static_cast<std::size_t>(me) * FF, 20.0f, 20.0f).is_ok());
                SI_CHECK(cpu->op_gemm(cpu->default_stream(), **amc, *mxd_c, **ymc, {.M=me,.N=H,.K=FF,.trans_b=true,.b_dtype=DType::MXFP8}).is_ok());
            }
            dev->synchronize();
        };
        run_mx_layer(1u, 8, 0);
        Timer tmx1; for (int i = 0; i < 4; ++i) run_mx_layer(1u, 8, 0);
        const double mx1_ms = tmx1.elapsed_ms();
        run_mx_layer(M_exp, 64, 0);
        Timer tmx512; for (int i = 0; i < 4; ++i) run_mx_layer(M_exp, 64, 0);
        const double mx512_gpu = tmx512.elapsed_ms();
        run_mx_layer(M_exp, 56, 8);
        Timer tmx512h; for (int i = 0; i < 4; ++i) run_mx_layer(M_exp, 56, 8);
        const double mx512_hyb = tmx512h.elapsed_ms();
        std::cout << "[Inkling2-Mini Bench MXFP8 MoE (4 coda layers, H=2048 FF=1536)] M=1(8gpu)=" << mx1_ms
                  << "ms  M=512(64gpu)=" << mx512_gpu << "ms  M=512(56gpu+8cpu hybrid)=" << mx512_hyb << "ms\n";
    }
}

} // namespace

int main() {
    DeviceRegistry reg;
    auto st = reg.discover();
    if (!st) {
        std::cerr << "discover failed: " << st.message() << "\n";
        return 1;
    }

    std::cout << "=== RUN test_inkling2 ===\n";
    test_chat_template();
    test_kv_quant_inkling2_attn(reg);
    run_e2e_suite(reg, false); // BF16 routed experts
    run_e2e_suite(reg, true);  // NVFP4 3D routed experts
    bench_inkling2_full_shape(reg);
    std::cout << "PASS test_inkling2\n";
    return 0;
}
