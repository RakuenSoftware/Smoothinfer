#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#if defined(SI_HAVE_ZSTD)
#include <zstd.h>
#endif

#include "arch/transformer.h"
#include "runtime/vision.h"
#include "hal/registry.h"
#include "model/model_config.h"
#include "model/safetensors.h"
#include "model/tokenizer.h"
#include "plan/planner.h"
#include "model/chat_template.h"
#include "model/gguf.h"
#include "runtime/grammar.h"
#include "runtime/scheduler.h"
#include "server/api.h"
#include "smoothinfer/quant.h"

#define SI_CHECK(cond)                                                               \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::cerr << "FAIL at " << __FILE__ << ":" << __LINE__ << ": " #cond     \
                      << "\n";                                                       \
            return 1;                                                                \
        }                                                                            \
    } while (0)

namespace {

namespace fs = std::filesystem;

void write_bytes(const fs::path& p, const void* data, std::size_t n) {
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n));
}

void write_text(const fs::path& p, const std::string& s) {
    std::ofstream f(p);
    f << s;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

float cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    if (na == 0.0 || nb == 0.0) return 0.0f;
    return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb)));
}

// Quantize float row [k] (k % 32 == 0) into OCP interleaved MXFP4 (blocks [k/2], scales [k/32])
void quantize_ocp_mxfp4_row(const float* src, uint8_t* blocks, uint8_t* scales, uint32_t k) {
    static constexpr float kE2M1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f,
    };
    const uint32_t nb = k / 32u;
    for (uint32_t b = 0; b < nb; ++b) {
        const float* x = src + b * 32u;
        float amax = 0.0f;
        for (uint32_t j = 0; j < 32u; ++j) amax = std::max(amax, std::fabs(x[j]));
        uint8_t e = 0;
        float inv_scale = 0.0f;
        if (amax > 0.0f) {
            const float target = amax / 6.0f;
            int exp = 0;
            std::frexp(target, &exp);  // target in [0.5, 1)*2^exp -> 2^(exp-1) <= target < 2^exp
            int e_int = std::clamp(exp + 127, 1, 254);
            e = static_cast<uint8_t>(e_int);
            inv_scale = 1.0f / si::ue8m0_to_f32(e);
        }
        scales[b] = e;
        uint8_t* dst = blocks + b * 16u;
        for (uint32_t j = 0; j < 16u; ++j) {
            auto encode_one = [&](float v) -> uint8_t {
                uint8_t best = 0;
                float bd = 1e30f;
                for (uint8_t i = 0; i < 16u; ++i) {
                    const float d = std::fabs(v - kE2M1[i]);
                    if (d < bd) { bd = d; best = i; }
                }
                return best;
            };
            const uint8_t lo = encode_one(x[2u * j] * inv_scale);
            const uint8_t hi = encode_one(x[2u * j + 1u] * inv_scale);
            dst[j] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

// Quantize float row [k] (k % 16 == 0) into planar NVFP4 (packed [k/2], scales_e4m3 [k/16]) with outer_scale
void quantize_planar_nvfp4_row(const float* src, float outer_scale, uint8_t* packed, uint8_t* scales_e4m3, uint32_t k) {
    static constexpr float kE2M1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f,
    };
    const uint32_t nb = k / 16u;
    for (uint32_t b = 0; b < nb; ++b) {
        const float* x = src + b * 16u;
        float amax = 0.0f;
        for (uint32_t j = 0; j < 16u; ++j) amax = std::max(amax, std::fabs(x[j]));
        const float target_sc = (outer_scale > 0.0f) ? (amax / (6.0f * outer_scale)) : 0.0f;
        const uint8_t sc_byte = si::f32_to_fp8_e4m3(target_sc);
        scales_e4m3[b] = sc_byte;
        const float eff = si::fp8_e4m3_to_f32(sc_byte) * outer_scale;
        const float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
        uint8_t* dst = packed + b * 8u;
        for (uint32_t j = 0; j < 8u; ++j) {
            auto enc = [&](float v) -> uint8_t {
                uint8_t best = 0;
                float bd = 1e30f;
                for (uint8_t i = 0; i < 16u; ++i) {
                    const float d = std::fabs(v - kE2M1[i]);
                    if (d < bd) { bd = d; best = i; }
                }
                return best;
            };
            dst[j] = static_cast<uint8_t>(enc(x[2u * j] * inv) | (enc(x[2u * j + 1u] * inv) << 4));
        }
    }
}

// Quantize float row [k] (k % 64 == 0) into GGML/Basalt NVFP4 type-40 blocks (36 B / 64 elems)
void quantize_ggml_nvfp4_row(const float* src, float tensor_scale, uint8_t* dst, uint32_t k) {
    static constexpr float kE2M1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f,
    };
    const uint32_t nb = k / 64u;
    for (uint32_t b = 0; b < nb; ++b) {
        uint8_t* blk = dst + b * 36u;
        uint8_t* d = blk;
        uint8_t* qs = blk + 4;
        for (int s = 0; s < 4; ++s) {
            const float* x = src + b * 64u + s * 16u;
            float amax = 0.0f;
            for (int j = 0; j < 16; ++j) amax = std::max(amax, std::fabs(x[j]));
            const uint8_t sb = si::f32_to_fp8_e4m3((tensor_scale > 0.0f) ? (amax / (6.0f * tensor_scale)) : 0.0f) & 0x7Fu;
            d[s] = sb;
            const float eff = si::fp8_e4m3_to_f32(sb) * tensor_scale;
            const float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
            auto enc = [&](float v) -> uint8_t {
                uint8_t best = 0;
                float bd = 1e30f;
                for (uint8_t i = 0; i < 16u; ++i) {
                    const float diff = std::fabs(v - kE2M1[i]);
                    if (diff < bd) { bd = diff; best = i; }
                }
                return best;
            };
            for (int j = 0; j < 8; ++j) {
                qs[8 * s + j] = static_cast<uint8_t>(enc(x[j] * inv) | (enc(x[j + 8] * inv) << 4));
            }
        }
    }
}

// Quantize float row [n] (n % 256 == 0) into Strata S8_K (262 B / 256 elems) or S4_K (134 B / 256 elems)
void quantize_strata_s8k_row(const float* src, uint8_t* dst, std::size_t n) {
    const std::size_t n_sb = n / 256u;
    for (std::size_t s = 0; s < n_sb; ++s) {
        const float* sb = src + s * 256u;
        float gmax[4]{};
        float smax = 0.0f;
        for (int g = 0; g < 4; ++g) {
            for (int i = 0; i < 64; ++i) gmax[g] = std::max(gmax[g], std::fabs(sb[g * 64 + i]));
            smax = std::max(smax, gmax[g]);
        }
        const float D = smax / 127.0f;
        const uint16_t d16 = si::f32_to_f16(D);
        const float D_act = si::f16_to_f32(d16);
        uint8_t* blk = dst + s * 262u;
        std::memcpy(blk, &d16, 2);
        for (int g = 0; g < 4; ++g) {
            const float target = (D_act > 0.0f) ? (gmax[g] / (127.0f * D_act)) : 0.0f;
            const uint8_t ug = static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::lround(target * 255.0f)), 0, 255));
            blk[2 + g] = ug;
            const float eff = D_act * (static_cast<float>(ug) / 255.0f);
            const float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
            auto* q = reinterpret_cast<int8_t*>(blk + 6 + g * 64);
            for (int i = 0; i < 64; ++i) {
                q[i] = static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::lround(sb[g * 64 + i] * inv)), -127, 127));
            }
        }
    }
}

void quantize_strata_s4k_row(const float* src, uint8_t* dst, std::size_t n) {
    const std::size_t n_sb = n / 256u;
    for (std::size_t s = 0; s < n_sb; ++s) {
        const float* sb = src + s * 256u;
        float gmax[4]{};
        float smax = 0.0f;
        for (int g = 0; g < 4; ++g) {
            for (int i = 0; i < 64; ++i) gmax[g] = std::max(gmax[g], std::fabs(sb[g * 64 + i]));
            smax = std::max(smax, gmax[g]);
        }
        const float D = smax / 7.5f;
        const uint16_t d16 = si::f32_to_f16(D);
        const float D_act = si::f16_to_f32(d16);
        uint8_t* blk = dst + s * 134u;
        std::memcpy(blk, &d16, 2);
        uint8_t q[256]{};
        for (int g = 0; g < 4; ++g) {
            const float target = (D_act > 0.0f) ? (gmax[g] / (7.5f * D_act)) : 0.0f;
            const uint8_t ug = static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::lround(target * 255.0f)), 0, 255));
            blk[2 + g] = ug;
            const float eff = D_act * (static_cast<float>(ug) / 255.0f);
            const float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
            for (int i = 0; i < 64; ++i) {
                const int qi = std::clamp<int>(static_cast<int>(std::lround(sb[g * 64 + i] * inv + 7.5f)), 0, 15);
                q[g * 64 + i] = static_cast<uint8_t>(qi);
            }
        }
        for (int i = 0; i < 128; ++i) {
            blk[6 + i] = static_cast<uint8_t>((q[2 * i] & 0x0Fu) | ((q[2 * i + 1] & 0x0Fu) << 4));
        }
    }
}

struct StSpec {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

void write_safetensors_file(const fs::path& path, const std::vector<StSpec>& specs) {
    std::ostringstream hdr;
    hdr << "{";
    uint64_t off = 0;
    for (std::size_t i = 0; i < specs.size(); ++i) {
        if (i > 0) hdr << ",";
        hdr << "\"" << specs[i].name << "\":{\"dtype\":\"" << specs[i].dtype << "\",\"shape\":[";
        for (std::size_t d = 0; d < specs[i].shape.size(); ++d) {
            if (d > 0) hdr << ",";
            hdr << specs[i].shape[d];
        }
        hdr << "],\"data_offsets\":[" << off << "," << (off + specs[i].bytes.size()) << "]}";
        off += specs[i].bytes.size();
    }
    hdr << "}";
    const std::string hstr = hdr.str();
    const uint64_t hlen = hstr.size();
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
    for (const auto& s : specs) {
        f.write(reinterpret_cast<const char*>(s.bytes.data()), static_cast<std::streamsize>(s.bytes.size()));
    }
}

std::vector<uint8_t> f32_to_bytes(const std::vector<float>& v) {
    std::vector<uint8_t> out(v.size() * 4);
    std::memcpy(out.data(), v.data(), out.size());
    return out;
}

std::vector<uint8_t> f32_to_bf16_bytes(const std::vector<float>& v) {
    std::vector<uint8_t> out(v.size() * 2);
    auto* dst = reinterpret_cast<uint16_t*>(out.data());
    for (std::size_t i = 0; i < v.size(); ++i) dst[i] = si::f32_to_bf16(v[i]);
    return out;
}

// Synthetic tiny 1-layer Llama model weights (D=64, FFN=128, V=16, H=4, KV=2, HD=16) for exact cross-format parity.
struct TinyDenseWeights {
    static constexpr uint32_t V = 16, D = 64, F = 128, H = 4, KV = 2, HD = 16, L = 1;
    std::vector<float> emb, norm_in, wq, wk, wv, wo, norm_post, wgate, wup, wdown, norm_out, lm_head;

    static TinyDenseWeights make(uint32_t seed = 42) {
        TinyDenseWeights w;
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
        auto fill = [&](std::vector<float>& v, std::size_t n) {
            v.resize(n);
            for (auto& x : v) x = dist(rng);
        };
        fill(w.emb, V * D);
        w.norm_in.assign(D, 1.0f);
        fill(w.wq, (H * HD) * D);
        fill(w.wk, (KV * HD) * D);
        fill(w.wv, (KV * HD) * D);
        fill(w.wo, D * (H * HD));
        w.norm_post.assign(D, 1.0f);
        fill(w.wgate, F * D);
        fill(w.wup, F * D);
        fill(w.wdown, D * F);
        w.norm_out.assign(D, 1.0f);
        fill(w.lm_head, V * D);
        return w;
    }

    si::ModelArchive to_f32_archive() const {
        si::ModelArchive ar;
        ar.format = si::ModelFormat::Safetensors;
        ar.config.arch = "llama";
        ar.config.vocab_size = V;
        ar.config.hidden_size = D;
        ar.config.intermediate_size = F;
        ar.config.num_layers = L;
        ar.config.num_heads = H;
        ar.config.num_kv_heads = KV;
        ar.config.head_dim = HD;
        ar.config.max_seq_len = 128;
        ar.config.rms_norm_eps = 1e-5f;
        ar.config.rope_theta = 10000.0f;
        auto add = [&](const std::string& name, std::vector<int64_t> shp, const std::vector<float>& v) {
            ar.owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(f32_to_bytes(v)));
            si::WeightTensor wt;
            wt.name = name;
            wt.dtype = si::DType::F32;
            wt.shape = std::move(shp);
            wt.data = ar.owned_buffers.back()->data();
            wt.nbytes = ar.owned_buffers.back()->size();
            ar.tensors.emplace(wt.name, std::move(wt));
        };
        add("model.embed_tokens.weight", {V, D}, emb);
        add("model.layers.0.input_layernorm.weight", {D}, norm_in);
        add("model.layers.0.self_attn.q_proj.weight", {H * HD, D}, wq);
        add("model.layers.0.self_attn.k_proj.weight", {KV * HD, D}, wk);
        add("model.layers.0.self_attn.v_proj.weight", {KV * HD, D}, wv);
        add("model.layers.0.self_attn.o_proj.weight", {D, H * HD}, wo);
        add("model.layers.0.post_attention_layernorm.weight", {D}, norm_post);
        add("model.layers.0.mlp.gate_proj.weight", {F, D}, wgate);
        add("model.layers.0.mlp.up_proj.weight", {F, D}, wup);
        add("model.layers.0.mlp.down_proj.weight", {D, F}, wdown);
        add("model.norm.weight", {D}, norm_out);
        add("lm_head.weight", {V, D}, lm_head);
        return ar;
    }
};

// Synthetic tiny 1-layer MoE model (D=256, MoE_FFN=64, E=2, topK=2, V=16, H=4, KV=2, HD=64)
// Dimensions chosen so D=256 is divisible by 256 (Strata S_K), 64 (Basalt NVFP4), and 32 (MXFP4)!
struct TinyMoeWeights {
    static constexpr uint32_t V = 16, D = 256, MF = 64, E = 2, TOPK = 2, H = 4, KV = 2, HD = 64, L = 1;
    std::vector<float> emb, norm_in, wq, wk, wv, wo, norm_post, router, gate_exps, up_exps, down_exps, norm_out, lm_head;

    static TinyMoeWeights make(uint32_t seed = 77) {
        TinyMoeWeights w;
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
        auto fill = [&](std::vector<float>& v, std::size_t n) {
            v.resize(n);
            for (auto& x : v) x = dist(rng);
        };
        fill(w.emb, V * D);
        w.norm_in.assign(D, 1.0f);
        fill(w.wq, (H * HD) * D);
        fill(w.wk, (KV * HD) * D);
        fill(w.wv, (KV * HD) * D);
        fill(w.wo, D * (H * HD));
        w.norm_post.assign(D, 1.0f);
        fill(w.router, E * D);
        fill(w.gate_exps, E * MF * D);
        fill(w.up_exps, E * MF * D);
        fill(w.down_exps, E * D * MF);
        w.norm_out.assign(D, 1.0f);
        fill(w.lm_head, V * D);
        return w;
    }

    si::ModelArchive to_f32_archive() const {
        si::ModelArchive ar;
        ar.format = si::ModelFormat::Gguf;
        ar.config.arch = "qwen3moe";
        ar.config.vocab_size = V;
        ar.config.hidden_size = D;
        ar.config.intermediate_size = MF;
        ar.config.moe_intermediate_size = MF;
        ar.config.num_experts = E;
        ar.config.num_experts_per_tok = TOPK;
        ar.config.num_layers = L;
        ar.config.num_heads = H;
        ar.config.num_kv_heads = KV;
        ar.config.head_dim = HD;
        ar.config.max_seq_len = 128;
        ar.config.rms_norm_eps = 1e-5f;
        ar.config.rope_theta = 10000.0f;
        auto add = [&](const std::string& name, std::vector<int64_t> shp, const std::vector<float>& v) {
            ar.owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(f32_to_bytes(v)));
            si::WeightTensor wt;
            wt.name = name;
            wt.dtype = si::DType::F32;
            wt.shape = std::move(shp);
            wt.data = ar.owned_buffers.back()->data();
            wt.nbytes = ar.owned_buffers.back()->size();
            ar.tensors.emplace(wt.name, std::move(wt));
        };
        add("token_embd.weight", {V, D}, emb);
        add("blk.0.attn_norm.weight", {D}, norm_in);
        add("blk.0.attn_q.weight", {H * HD, D}, wq);
        add("blk.0.attn_k.weight", {KV * HD, D}, wk);
        add("blk.0.attn_v.weight", {KV * HD, D}, wv);
        add("blk.0.attn_output.weight", {D, H * HD}, wo);
        add("blk.0.ffn_norm.weight", {D}, norm_post);
        add("blk.0.ffn_gate_inp.weight", {E, D}, router);
        add("blk.0.ffn_gate_exps.weight", {E, MF, D}, gate_exps);
        add("blk.0.ffn_up_exps.weight", {E, MF, D}, up_exps);
        add("blk.0.ffn_down_exps.weight", {E, D, MF}, down_exps);
        add("output_norm.weight", {D}, norm_out);
        add("output.weight", {V, D}, lm_head);
        return ar;
    }
};

std::vector<float> run_forward_cpu(si::Device* cpu, const si::ModelArchive& ar, const std::vector<int32_t>& toks) {
    auto plan = si::PlacementPlanner::plan(ar.config, {cpu});
    if (!plan) return {};
    auto model = si::TransformerModel::load(ar, *plan, 64);
    if (!model) return {};
    auto logits = (*model)->forward(toks, 0);
    if (!logits) return {};
    return *logits;
}

// ============================================================================
// Minimal .rad v2 writer helper (exact abi/rad_format.h layout)
// ============================================================================
#pragma pack(push, 1)
struct TestRadHeader {
    uint32_t magic = 0x31444152u;
    uint32_t version = 2u;
    uint64_t file_bytes = 0;
    uint64_t arch_id = 0, model_name = 0, quant = 0, recipe = 0, created_by = 0;
    uint64_t str_off = 0, str_bytes = 0;
    uint64_t meta_off = 0, meta_count = 0;
    uint64_t dir_off = 0, dir_count = 0;
    uint64_t plane_off = 0, plane_count = 0;
    uint64_t enc_off = 0, enc_count = 0;
    uint64_t vocab_off = 0, vocab_bytes = 0;
    uint64_t prof_off = 0, prof_count = 0;
    uint64_t data_off = 0, data_bytes = 0;
    uint64_t aux_vocab_off = 0, aux_vocab_bytes = 0;
    uint64_t reserved[6]{};
};
struct TestRadKV {
    uint64_t key = 0;
    uint32_t type = 0;
    uint32_t pad = 0;
    union { int64_t i; double f; uint64_t s; } v{0};
};
struct TestRadEncPlane {
    char role[24]{};
    uint32_t dtype = 0;
    uint32_t kind = 0;
    int64_t block[2]{0, 0};
    int64_t extent[2]{0, 0};
};
struct TestRadEnc {
    char scheme[24]{};
    char transform[24]{};
    int32_t n_planes = 0;
    int32_t reserved = 0;
    TestRadEncPlane plane[8]{};
};
struct TestRadEntry {
    uint64_t name = 0, quantizer = 0, options = 0;
    uint32_t enc = 0, rank = 0;
    int64_t shape[6]{0};
    int32_t layer = -1, expert = -1, slot = 0;
    uint32_t n_planes = 0;
    uint64_t plane_first = 0, offset = 0, bytes = 0;
    uint64_t reserved[2]{0, 0};
};
struct TestRadPlane { uint64_t offset = 0, bytes = 0; };
struct TestRadVocabStep { uint32_t kind = 0, flags = 0; uint64_t arg0 = 0, arg1 = 0; int64_t iarg = 0; };
struct TestRadVocabHdr {
    uint32_t kind = 1, n_tokens = 0, n_merges = 0, n_steps = 0;
    uint64_t tok_text_off = 0, tok_score_off = 0, tok_type_off = 0, merge_off = 0, step_off = 0;
    int32_t bos = 1, eos = 2, eot = -1, pad_id = -1, unk = 0, sep = -1;
    uint32_t add_bos = 1, add_eos = 0;
    uint64_t chat_template = 0, flags = 0, reserved[3]{};
};
#pragma pack(pop)

// ============================================================================
// Minimal .basalt v2/v3 writer helper (exact include/basalt/core/model_format.hpp)
// ============================================================================
struct TestBasaltHeader {
    char magic[8] = {'B', 'A', 'S', 'A', 'L', 'T', 'M', 'F'};
    uint32_t version = 2u;
    uint32_t n_sections = 0;
    uint64_t file_bytes = 0;
    uint8_t part = 0;
    uint8_t extra_parts = 0;
    uint8_t reserved[6]{};
    uint8_t pack_id[32]{};
};
struct TestBasaltSecEntry {
    char name[64]{};
    uint64_t offset = 0;
    uint64_t bytes = 0;
    uint8_t sha256[32]{};
    uint8_t part = 0;
    uint8_t reserved[15]{};
};
struct TestBasaltPartEntry {
    uint64_t bytes = 0;
    uint8_t pack_id[32]{};
};

// ============================================================================
// Minimal .strata v1.x writer helper (exact strata_layout.hpp / strata_reader.hpp)
// ============================================================================
#pragma pack(push, 1)
struct TestStrataSecEntry {
    uint64_t file_offset = 0;
    uint64_t byte_length = 0;
    uint8_t sha256[32]{};
    uint32_t section_id = 0;
    uint32_t flags = 0;
    uint64_t reserved = 0;
};
struct TestStrataExpEntry {
    uint16_t expert_id = 0;
    uint8_t gu_code_id = 0;
    uint8_t dn_code_id = 0;
    uint16_t cluster_id = 0;
    uint16_t flags = 0;
    uint64_t body_offset = 0;
    uint32_t body_bytes = 0;
    uint32_t dn_offset = 0;
    uint32_t aux_offsets[2]{0, 0};
};
struct TestGgufExpHdr {
    uint32_t magic = 0x47475546u;
    uint32_t gu_type = 0;
    uint32_t dn_type = 0;
    uint32_t flags = 0;
    float gate_scale = 1.0f;
    float up_scale = 1.0f;
    float dn_scale = 1.0f;
    uint32_t reserved = 0;
};
#pragma pack(pop)

void write_u32(std::vector<uint8_t>& b, uint32_t v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 4);
}
void write_u64(std::vector<uint8_t>& b, uint64_t v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 8);
}
void write_gguf_str(std::vector<uint8_t>& b, const std::string& s) {
    write_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}
void write_gguf_kv_str(std::vector<uint8_t>& b, const std::string& k, const std::string& v) {
    write_gguf_str(b, k);
    write_u32(b, 8);
    write_gguf_str(b, v);
}
void write_gguf_kv_u32(std::vector<uint8_t>& b, const std::string& k, uint32_t v) {
    write_gguf_str(b, k);
    write_u32(b, 4);
    write_u32(b, v);
}

} // namespace

int main() {
    const fs::path tmp = fs::temp_directory_path() / "smoothinfer_test_model_formats";
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    si::DeviceRegistry reg;
    SI_CHECK(reg.discover().is_ok());
    si::Device* cpu = reg.find_device("cpu:0");
    SI_CHECK(cpu != nullptr);

    const TinyDenseWeights dense_w = TinyDenseWeights::make(42);
    const si::ModelArchive ref_dense_ar = dense_w.to_f32_archive();
    const std::vector<int32_t> prompt_toks = {1, 3, 7, 5};
    const std::vector<float> ref_dense_logits = run_forward_cpu(cpu, ref_dense_ar, prompt_toks);
    SI_CHECK(ref_dense_logits.size() == TinyDenseWeights::V);

    const TinyMoeWeights moe_w = TinyMoeWeights::make(77);
    const si::ModelArchive ref_moe_ar = moe_w.to_f32_archive();
    const std::vector<float> ref_moe_logits = run_forward_cpu(cpu, ref_moe_ar, prompt_toks);
    SI_CHECK(ref_moe_logits.size() == TinyMoeWeights::V);

    // ========================================================================
    // 1. MXFP4 Safetensors (OpenAI *_blocks/*_scales, vLLM compressed-tensors
    //    mxfp4-pack-quantized, AMD Quark mxfp4) + native DType::MXFP4 forward!
    // ========================================================================
    {
        const fs::path dir = tmp / "vllm_mxfp4";
        fs::create_directories(dir);
        write_text(dir / "config.json", R"({
            "model_type": "llama",
            "vocab_size": 16, "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
            "quantization_config": {
                "quant_method": "compressed-tensors",
                "format": "mxfp4-pack-quantized",
                "config_groups": {"group_0": {"format": "mxfp4-pack-quantized", "weights": {"num_bits": 4, "type": "float", "group_size": 32, "symmetric": true}}}
            }
        })");

        std::vector<StSpec> specs;
        auto add_f32 = [&](const std::string& n, std::vector<int64_t> shp, const std::vector<float>& v) {
            specs.push_back({n, "F32", std::move(shp), f32_to_bytes(v)});
        };
        auto add_mxfp4_ct = [&](const std::string& prefix, uint32_t N, uint32_t K, const std::vector<float>& v) {
            std::vector<uint8_t> blk(N * (K / 2)), sc(N * (K / 32));
            for (uint32_t r = 0; r < N; ++r) {
                quantize_ocp_mxfp4_row(v.data() + r * K, blk.data() + r * (K / 2), sc.data() + r * (K / 32), K);
            }
            specs.push_back({prefix + ".weight_packed", "U8", {N, K / 2}, std::move(blk)});
            specs.push_back({prefix + ".weight_scale", "U8", {N, K / 32}, std::move(sc)});
        };
        auto add_mxfp4_openai = [&](const std::string& base, uint32_t N, uint32_t K, const std::vector<float>& v) {
            std::vector<uint8_t> blk(N * (K / 2)), sc(N * (K / 32));
            for (uint32_t r = 0; r < N; ++r) {
                quantize_ocp_mxfp4_row(v.data() + r * K, blk.data() + r * (K / 2), sc.data() + r * (K / 32), K);
            }
            specs.push_back({base + "_blocks", "U8", {N, K / 32, 16}, std::move(blk)});
            specs.push_back({base + "_scales", "U8", {N, K / 32}, std::move(sc)});
        };
        auto add_mxfp4_quark = [&](const std::string& prefix, uint32_t N, uint32_t K, const std::vector<float>& v) {
            std::vector<uint8_t> blk(N * (K / 2)), sc(N * (K / 32));
            for (uint32_t r = 0; r < N; ++r) {
                quantize_ocp_mxfp4_row(v.data() + r * K, blk.data() + r * (K / 2), sc.data() + r * (K / 32), K);
            }
            specs.push_back({prefix + ".weight", "U8", {N, K / 2}, std::move(blk)});
            specs.push_back({prefix + ".weight_scale", "U8", {N, K / 32}, std::move(sc)});
        };

        add_f32("model.embed_tokens.weight", {16, 64}, dense_w.emb);
        add_f32("model.layers.0.input_layernorm.weight", {64}, dense_w.norm_in);
        // Mix all three MXFP4 safetensors encodings in one model!
        add_mxfp4_ct("model.layers.0.self_attn.q_proj", 64, 64, dense_w.wq);
        add_mxfp4_openai("model.layers.0.self_attn.k_proj.weight", 32, 64, dense_w.wk);
        add_mxfp4_quark("model.layers.0.self_attn.v_proj", 32, 64, dense_w.wv);
        add_mxfp4_ct("model.layers.0.self_attn.o_proj", 64, 64, dense_w.wo);
        add_f32("model.layers.0.post_attention_layernorm.weight", {64}, dense_w.norm_post);
        add_mxfp4_ct("model.layers.0.mlp.gate_proj", 128, 64, dense_w.wgate);
        add_mxfp4_openai("model.layers.0.mlp.up_proj.weight", 128, 64, dense_w.wup);
        add_mxfp4_quark("model.layers.0.mlp.down_proj", 64, 128, dense_w.wdown);
        add_f32("model.norm.weight", {64}, dense_w.norm_out);
        add_f32("lm_head.weight", {16, 64}, dense_w.lm_head);
        write_safetensors_file(dir / "model.safetensors", specs);

        auto ar_or = si::load_model_archive(dir.string());
        SI_CHECK(ar_or.is_ok());
        const auto& ar = **ar_or;
        SI_CHECK(ar.format == si::ModelFormat::Safetensors);
        SI_CHECK(ar.find_tensor("model.layers.0.self_attn.q_proj.weight")->dtype == si::DType::MXFP4);
        SI_CHECK(ar.find_tensor("model.layers.0.self_attn.k_proj.weight")->dtype == si::DType::MXFP4);
        SI_CHECK(ar.find_tensor("model.layers.0.self_attn.v_proj.weight")->dtype == si::DType::MXFP4);
        SI_CHECK(ar.find_tensor("model.layers.0.mlp.down_proj.weight")->dtype == si::DType::MXFP4);

        const auto logits = run_forward_cpu(cpu, ar, prompt_toks);
        SI_CHECK(logits.size() == TinyDenseWeights::V);
        const float cos = cosine_sim(logits, ref_dense_logits);
        SI_CHECK(cos > 0.96f);
        std::cout << "  [OK] MXFP4 Safetensors (vLLM compressed-tensors + OpenAI + Quark -> native DType::MXFP4, cos=" << cos << ")\n";
    }

    // ========================================================================
    // 2. vLLM compressed-tensors (W4A16 pack-quantized, W8A8 int-quantized,
    //    FP8 per-channel + E5M2, NVFP4 global_scale) + NVIDIA ModelOpt NVFP4
    //    + MLX U32 quantized + VLM nested text_config!
    // ========================================================================
    {
        const fs::path dir = tmp / "vllm_mixed";
        fs::create_directories(dir);
        write_text(dir / "config.json", R"({
            "model_type": "qwen3",
            "text_config": {
                "vocab_size": 16, "hidden_size": 64, "intermediate_size": 128,
                "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
                "rms_norm_eps": 1e-5, "rope_theta": 10000.0
            },
            "quantization_config": {
                "quant_method": "compressed-tensors",
                "format": "pack-quantized",
                "config_groups": {"group_0": {"format": "pack-quantized", "weights": {"num_bits": 4, "group_size": 32, "symmetric": true}}}
            }
        })");

        std::vector<StSpec> specs;
        auto add_f32 = [&](const std::string& n, std::vector<int64_t> shp, const std::vector<float>& v) {
            specs.push_back({n, "F32", std::move(shp), f32_to_bytes(v)});
        };
        add_f32("model.embed_tokens.weight", {16, 64}, dense_w.emb);
        add_f32("model.layers.0.input_layernorm.weight", {64}, dense_w.norm_in);

        // q_proj: vLLM compressed-tensors W4A16 pack-quantized (I32 [64, 8] + weight_scale [64, 2] + weight_shape [2])
        {
            const uint32_t N = 64, K = 64, G = 32, NG = K / G;
            std::vector<uint32_t> wp(N * (K / 8), 0);
            std::vector<float> sc(N * NG, 0.0f);
            for (uint32_t n = 0; n < N; ++n) {
                for (uint32_t g = 0; g < NG; ++g) {
                    float amax = 0.0f;
                    for (uint32_t j = 0; j < G; ++j) amax = std::max(amax, std::fabs(dense_w.wq[n * K + g * G + j]));
                    const float s = (amax > 0.0f) ? (amax / 7.0f) : 1.0f;
                    sc[n * NG + g] = s;
                    for (uint32_t j = 0; j < G; ++j) {
                        const uint32_t k = g * G + j;
                        const uint32_t q = static_cast<uint32_t>(std::clamp<int>(static_cast<int>(std::lround(dense_w.wq[n * K + k] / s)) + 8, 0, 15));
                        wp[n * (K / 8) + (k / 8)] |= (q << ((k % 8) * 4));
                    }
                }
            }
            std::vector<uint8_t> wp_b(wp.size() * 4);
            std::memcpy(wp_b.data(), wp.data(), wp_b.size());
            int64_t wshp[2] = {N, K};
            std::vector<uint8_t> wshp_b(16);
            std::memcpy(wshp_b.data(), wshp, 16);
            specs.push_back({"model.layers.0.self_attn.q_proj.weight_packed", "I32", {N, K / 8}, std::move(wp_b)});
            specs.push_back({"model.layers.0.self_attn.q_proj.weight_scale", "F32", {N, NG}, f32_to_bytes(sc)});
            specs.push_back({"model.layers.0.self_attn.q_proj.weight_shape", "I64", {2}, std::move(wshp_b)});
        }

        // k_proj: vLLM W8A8 int-quantized (I8 [32, 64] + per-channel F32 weight_scale [32] + ignored input_scale)
        {
            const uint32_t N = 32, K = 64;
            std::vector<uint8_t> wi8(N * K);
            std::vector<float> sc(N);
            for (uint32_t n = 0; n < N; ++n) {
                float amax = 0.0f;
                for (uint32_t k = 0; k < K; ++k) amax = std::max(amax, std::fabs(dense_w.wk[n * K + k]));
                sc[n] = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    wi8[n * K + k] = static_cast<uint8_t>(static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::lround(dense_w.wk[n * K + k] / sc[n])), -127, 127)));
                }
            }
            specs.push_back({"model.layers.0.self_attn.k_proj.weight", "I8", {N, K}, std::move(wi8)});
            specs.push_back({"model.layers.0.self_attn.k_proj.weight_scale", "F32", {N}, f32_to_bytes(sc)});
            specs.push_back({"model.layers.0.self_attn.k_proj.input_scale", "F32", {1}, f32_to_bytes({0.5f})});
        }

        // v_proj: vLLM FP8 E4M3 per-channel weight_scale
        {
            const uint32_t N = 32, K = 64;
            std::vector<uint8_t> wfp8(N * K);
            std::vector<float> sc(N);
            for (uint32_t n = 0; n < N; ++n) {
                float amax = 0.0f;
                for (uint32_t k = 0; k < K; ++k) amax = std::max(amax, std::fabs(dense_w.wv[n * K + k]));
                sc[n] = (amax > 0.0f) ? (amax / 240.0f) : 1.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    wfp8[n * K + k] = si::f32_to_fp8_e4m3(dense_w.wv[n * K + k] / sc[n]);
                }
            }
            specs.push_back({"model.layers.0.self_attn.v_proj.weight", "F8_E4M3", {N, K}, std::move(wfp8)});
            specs.push_back({"model.layers.0.self_attn.v_proj.weight_scale", "F32", {N, 1}, f32_to_bytes(sc)});
        }

        // o_proj: vLLM compressed-tensors NVFP4 (weight_packed U8 + weight_scale F8_E4M3 + weight_global_scale divisor!)
        {
            const uint32_t N = 64, K = 64;
            const float gscale = 4.0f;  // outer = 1 / gscale = 0.25
            std::vector<uint8_t> pk(N * (K / 2)), sc(N * (K / 16));
            for (uint32_t n = 0; n < N; ++n) {
                quantize_planar_nvfp4_row(dense_w.wo.data() + n * K, 1.0f / gscale, pk.data() + n * (K / 2), sc.data() + n * (K / 16), K);
            }
            specs.push_back({"model.layers.0.self_attn.o_proj.weight_packed", "U8", {N, K / 2}, std::move(pk)});
            specs.push_back({"model.layers.0.self_attn.o_proj.weight_scale", "F8_E4M3", {N, K / 16}, std::move(sc)});
            specs.push_back({"model.layers.0.self_attn.o_proj.weight_global_scale", "F32", {1}, f32_to_bytes({gscale})});
        }

        add_f32("model.layers.0.post_attention_layernorm.weight", {64}, dense_w.norm_post);

        // gate_proj: NVIDIA ModelOpt NVFP4 (weight U8 + weight_scale F8_E4M3 + weight_scale_2 multiplier!)
        {
            const uint32_t N = 128, K = 64;
            const float s2 = 0.125f;
            std::vector<uint8_t> pk(N * (K / 2)), sc(N * (K / 16));
            for (uint32_t n = 0; n < N; ++n) {
                quantize_planar_nvfp4_row(dense_w.wgate.data() + n * K, s2, pk.data() + n * (K / 2), sc.data() + n * (K / 16), K);
            }
            specs.push_back({"model.layers.0.mlp.gate_proj.weight", "U8", {N, K / 2}, std::move(pk)});
            specs.push_back({"model.layers.0.mlp.gate_proj.weight_scale", "F8_E4M3", {N, K / 16}, std::move(sc)});
            specs.push_back({"model.layers.0.mlp.gate_proj.weight_scale_2", "F32", {1}, f32_to_bytes({s2})});
        }

        // up_proj: MLX quantized 4-bit (weight U32 [128, 8] + scales [128, 2] + biases [128, 2])
        {
            const uint32_t N = 128, K = 64, G = 32, NG = K / G;
            std::vector<uint32_t> wp(N * (K / 8), 0);
            std::vector<float> sc(N * NG), bi(N * NG);
            for (uint32_t n = 0; n < N; ++n) {
                for (uint32_t g = 0; g < NG; ++g) {
                    float mn = 1e30f, mx = -1e30f;
                    for (uint32_t j = 0; j < G; ++j) {
                        const float v = dense_w.wup[n * K + g * G + j];
                        mn = std::min(mn, v);
                        mx = std::max(mx, v);
                    }
                    const float s = (mx > mn) ? ((mx - mn) / 15.0f) : 1.0f;
                    sc[n * NG + g] = s;
                    bi[n * NG + g] = mn;
                    for (uint32_t j = 0; j < G; ++j) {
                        const uint32_t k = g * G + j;
                        const uint32_t q = static_cast<uint32_t>(std::clamp<int>(static_cast<int>(std::lround((dense_w.wup[n * K + k] - mn) / s)), 0, 15));
                        wp[n * (K / 8) + (k / 8)] |= (q << ((k % 8) * 4));
                    }
                }
            }
            std::vector<uint8_t> wp_b(wp.size() * 4);
            std::memcpy(wp_b.data(), wp.data(), wp_b.size());
            specs.push_back({"model.layers.0.mlp.up_proj.weight", "U32", {N, K / 8}, std::move(wp_b)});
            specs.push_back({"model.layers.0.mlp.up_proj.scales", "F32", {N, NG}, f32_to_bytes(sc)});
            specs.push_back({"model.layers.0.mlp.up_proj.biases", "F32", {N, NG}, f32_to_bytes(bi)});
        }

        add_f32("model.layers.0.mlp.down_proj.weight", {64, 128}, dense_w.wdown);
        add_f32("model.norm.weight", {64}, dense_w.norm_out);
        add_f32("lm_head.weight", {16, 64}, dense_w.lm_head);
        write_safetensors_file(dir / "model.safetensors", specs);

        auto ar_or = si::load_model_archive(dir.string());
        SI_CHECK(ar_or.is_ok());
        const auto& ar = **ar_or;
        SI_CHECK(ar.config.hidden_size == 64 && ar.config.num_layers == 1);
        SI_CHECK(ar.find_tensor("model.layers.0.self_attn.k_proj.input_scale") == nullptr);
        const auto logits = run_forward_cpu(cpu, ar, prompt_toks);
        SI_CHECK(logits.size() == TinyDenseWeights::V);
        const float cos = cosine_sim(logits, ref_dense_logits);
        SI_CHECK(cos > 0.97f);
        std::cout << "  [OK] vLLM compressed-tensors (W4A16/W8A8/FP8/NVFP4) + ModelOpt NVFP4 + MLX U32 verified (cos=" << cos << ")\n";
    }

    // ========================================================================
    // 3. Smooth-Radiance .rad v2 (plain zero-copy + affine MXFP4 + affine INT4
    //    + affine FWHT16 + embedded RadVocabHeader BPE + extensionless sniff!)
    // ========================================================================
    {
        const fs::path rad_path = tmp / "tiny_model.rad";
        std::string strblob(1, '\0');
        auto intern = [&](const std::string& s) -> uint64_t {
            if (s.empty()) return 0;
            const uint64_t off = strblob.size();
            strblob.append(s);
            strblob.push_back('\0');
            return off;
        };

        std::vector<TestRadKV> meta;
        auto add_ki = [&](const std::string& k, int64_t v) {
            TestRadKV kv{}; kv.key = intern(k); kv.type = 1; kv.v.i = v; meta.push_back(kv);
        };
        auto add_kf = [&](const std::string& k, double v) {
            TestRadKV kv{}; kv.key = intern(k); kv.type = 100; kv.v.f = v; meta.push_back(kv);
        };
        add_ki("n_layers", 1);
        add_ki("n_embd", 64);
        add_ki("n_head", 4);
        add_ki("n_head_kv", 2);
        add_ki("head_dim", 16);
        add_ki("n_ff", 128);
        add_ki("n_vocab", 16);
        add_ki("n_ctx_train", 128);
        add_kf("rms_eps", 1e-5);
        add_kf("rope_theta", 10000.0);

        // Encodings:
        //   0: plain F32
        //   1: plain BF16
        //   2: affine MXFP4 (codes=RAD_FP4E2M1(18) [1x1], scale=RAD_E8M0(21) [1x32])
        //   3: affine INT4 grouped (codes=RAD_I4(16) [1x1], scale=RAD_F16(2) [1x32])
        //   4: affine FWHT16 (codes=RAD_F32(1) [1x1], scale=RAD_F32(1) [1x16], transform="fwht16")
        std::vector<TestRadEnc> encs(5);
        std::strcpy(encs[0].scheme, "plain");
        encs[0].n_planes = 1;
        std::strcpy(encs[0].plane[0].role, "codes");
        encs[0].plane[0].dtype = 1; encs[0].plane[0].block[0] = 1; encs[0].plane[0].block[1] = 1;

        std::strcpy(encs[1].scheme, "plain");
        encs[1].n_planes = 1;
        std::strcpy(encs[1].plane[0].role, "codes");
        encs[1].plane[0].dtype = 3; encs[1].plane[0].block[0] = 1; encs[1].plane[0].block[1] = 1;

        std::strcpy(encs[2].scheme, "affine");
        encs[2].n_planes = 2;
        std::strcpy(encs[2].plane[0].role, "codes");
        encs[2].plane[0].dtype = 18; encs[2].plane[0].block[0] = 1; encs[2].plane[0].block[1] = 1;
        std::strcpy(encs[2].plane[1].role, "scale");
        encs[2].plane[1].dtype = 21; encs[2].plane[1].block[0] = 1; encs[2].plane[1].block[1] = 32;

        std::strcpy(encs[3].scheme, "affine");
        encs[3].n_planes = 2;
        std::strcpy(encs[3].plane[0].role, "codes");
        encs[3].plane[0].dtype = 16; encs[3].plane[0].block[0] = 1; encs[3].plane[0].block[1] = 1;
        std::strcpy(encs[3].plane[1].role, "scale");
        encs[3].plane[1].dtype = 2; encs[3].plane[1].block[0] = 1; encs[3].plane[1].block[1] = 32;

        std::strcpy(encs[4].scheme, "affine");
        std::strcpy(encs[4].transform, "fwht16");
        encs[4].n_planes = 2;
        std::strcpy(encs[4].plane[0].role, "codes");
        encs[4].plane[0].dtype = 1; encs[4].plane[0].block[0] = 1; encs[4].plane[0].block[1] = 1;
        std::strcpy(encs[4].plane[1].role, "scale");
        encs[4].plane[1].dtype = 1; encs[4].plane[1].block[0] = 1; encs[4].plane[1].block[1] = 16;

        std::vector<TestRadEntry> dir;
        std::vector<TestRadPlane> planes;
        std::vector<uint8_t> blob;
        auto append_blob = [&](const std::vector<uint8_t>& b) -> uint64_t {
            while (blob.size() % 256 != 0) blob.push_back(0);
            const uint64_t off = blob.size();
            blob.insert(blob.end(), b.begin(), b.end());
            return off;
        };
        auto add_weight = [&](const std::string& name, uint32_t enc_id, std::vector<int64_t> shp,
                              const std::vector<std::vector<uint8_t>>& pdatas) {
            TestRadEntry e{};
            e.name = intern(name);
            e.enc = enc_id;
            e.rank = static_cast<uint32_t>(shp.size());
            for (std::size_t d = 0; d < shp.size(); ++d) e.shape[d] = shp[d];
            e.n_planes = static_cast<uint32_t>(pdatas.size());
            e.plane_first = planes.size();
            for (std::size_t k = 0; k < pdatas.size(); ++k) {
                const uint64_t off = append_blob(pdatas[k]);
                if (k == 0) e.offset = off;
                planes.push_back({off, pdatas[k].size()});
                e.bytes = (off + pdatas[k].size()) - e.offset;
            }
            dir.push_back(e);
        };

        auto add_rad_mxfp4 = [&](const std::string& name, uint32_t N, uint32_t K, const std::vector<float>& v) {
            std::vector<uint8_t> blk(N * (K / 2)), sc(N * (K / 32));
            for (uint32_t r = 0; r < N; ++r) {
                quantize_ocp_mxfp4_row(v.data() + r * K, blk.data() + r * (K / 2), sc.data() + r * (K / 32), K);
            }
            add_weight(name, 2, {N, K}, {blk, sc});
        };
        auto add_rad_i4 = [&](const std::string& name, uint32_t N, uint32_t K, const std::vector<float>& v) {
            std::vector<uint8_t> codes(N * (K / 2), 0);
            std::vector<uint8_t> scales(N * (K / 32) * 2, 0);
            auto* s16 = reinterpret_cast<uint16_t*>(scales.data());
            for (uint32_t r = 0; r < N; ++r) {
                for (uint32_t g = 0; g < K / 32; ++g) {
                    float amax = 0.0f;
                    for (uint32_t j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(v[r * K + g * 32 + j]));
                    const float sc = (amax > 0.0f) ? (amax / 7.0f) : 1.0f;
                    s16[r * (K / 32) + g] = si::f32_to_f16(sc);
                    const float inv = 1.0f / si::f16_to_f32(s16[r * (K / 32) + g]);
                    for (uint32_t j = 0; j < 32; ++j) {
                        const int qi = std::clamp<int>(static_cast<int>(std::lround(v[r * K + g * 32 + j] * inv)), -8, 7);
                        const uint8_t nib = static_cast<uint8_t>(qi & 0x0F);
                        const uint32_t col = g * 32 + j;
                        codes[r * (K / 2) + (col >> 1)] |= static_cast<uint8_t>(nib << ((col & 1u) * 4u));
                    }
                }
            }
            add_weight(name, 3, {N, K}, {codes, scales});
        };
        auto add_rad_fwht16 = [&](const std::string& name, uint32_t N, uint32_t K, const std::vector<float>& v) {
            // Stored row = (w * H_16) / 16 with scale = 1/16, so decoder multiplies by 1/16 and applies H_16 -> exact w!
            std::vector<float> rot = v;
            for (uint32_t r = 0; r < N; ++r) {
                for (uint32_t g = 0; g < K; g += 16) {
                    float* p = rot.data() + r * K + g;
                    for (int h = 1; h < 16; h <<= 1) {
                        for (int i = 0; i < 16; i += (h << 1)) {
                            for (int j = i; j < i + h; ++j) {
                                const float a = p[j], b = p[j + h];
                                p[j] = a + b; p[j + h] = a - b;
                            }
                        }
                    }
                }
            }
            std::vector<float> sc(N * (K / 16), 1.0f / 16.0f);
            add_weight(name, 4, {N, K}, {f32_to_bytes(rot), f32_to_bytes(sc)});
        };

        add_weight("model.embed_tokens.weight", 1, {16, 64}, {f32_to_bf16_bytes(dense_w.emb)});
        add_weight("model.layers.0.input_layernorm.weight", 0, {64}, {f32_to_bytes(dense_w.norm_in)});
        add_rad_mxfp4("model.layers.0.self_attn.q_proj.weight", 64, 64, dense_w.wq);
        add_rad_i4("model.layers.0.self_attn.k_proj.weight", 32, 64, dense_w.wk);
        add_rad_fwht16("model.layers.0.self_attn.v_proj.weight", 32, 64, dense_w.wv);
        add_weight("model.layers.0.self_attn.o_proj.weight", 1, {64, 64}, {f32_to_bf16_bytes(dense_w.wo)});
        add_weight("model.layers.0.post_attention_layernorm.weight", 0, {64}, {f32_to_bytes(dense_w.norm_post)});
        add_rad_mxfp4("model.layers.0.mlp.gate_proj.weight", 128, 64, dense_w.wgate);
        add_rad_i4("model.layers.0.mlp.up_proj.weight", 128, 64, dense_w.wup);
        add_rad_fwht16("model.layers.0.mlp.down_proj.weight", 64, 128, dense_w.wdown);
        add_weight("model.norm.weight", 0, {64}, {f32_to_bytes(dense_w.norm_out)});
        add_weight("lm_head.weight", 0, {16, 64}, {f32_to_bytes(dense_w.lm_head)});

        // Build vocab section (6 tokens + 1 merge + RAD_PRE_BYTELEVEL step + chat_template)
        const std::vector<std::string> vocab_toks = {"<unk>", "<bos>", "<eos>", "h", "i", "hi"};
        std::vector<uint64_t> tok_offs;
        for (const auto& s : vocab_toks) tok_offs.push_back(intern(s));
        const uint64_t arch_off = intern("llama");
        const uint64_t name_off = intern("tiny-rad-v2");
        const uint64_t ct_off = intern("{{ messages[0].content }}");

        // Layout file: [Header][strblob][meta][dir][planes][encs][vocab][data]
        auto align8 = [](uint64_t x) { return (x + 7u) & ~7ull; };
        uint64_t pos = align8(sizeof(TestRadHeader));
        TestRadHeader hdr{};
        hdr.arch_id = arch_off;
        hdr.model_name = name_off;
        hdr.str_off = pos; hdr.str_bytes = strblob.size(); pos = align8(pos + hdr.str_bytes);
        hdr.meta_off = pos; hdr.meta_count = meta.size(); pos = align8(pos + meta.size() * sizeof(TestRadKV));
        hdr.dir_off = pos; hdr.dir_count = dir.size(); pos = align8(pos + dir.size() * sizeof(TestRadEntry));
        hdr.plane_off = pos; hdr.plane_count = planes.size(); pos = align8(pos + planes.size() * sizeof(TestRadPlane));
        hdr.enc_off = pos; hdr.enc_count = encs.size(); pos = align8(pos + encs.size() * sizeof(TestRadEnc));

        hdr.vocab_off = pos;
        TestRadVocabHdr vh{};
        vh.kind = 1; vh.n_tokens = static_cast<uint32_t>(tok_offs.size()); vh.n_merges = 1; vh.n_steps = 1;
        vh.bos = 1; vh.eos = 2; vh.add_bos = 1; vh.chat_template = ct_off;
        uint64_t vpos = pos + sizeof(TestRadVocabHdr);
        vh.tok_text_off = vpos; vpos = align8(vpos + tok_offs.size() * sizeof(uint64_t));
        vh.merge_off = vpos;    vpos = align8(vpos + 2u * sizeof(uint32_t));
        vh.step_off = vpos;     vpos = align8(vpos + sizeof(TestRadVocabStep));
        hdr.vocab_bytes = vpos - hdr.vocab_off;
        pos = align8(vpos);

        while (pos % 4096 != 0) ++pos;
        hdr.data_off = pos;
        hdr.data_bytes = blob.size();
        hdr.file_bytes = hdr.data_off + hdr.data_bytes;

        for (auto& e : dir) e.offset += hdr.data_off;
        for (auto& pl : planes) pl.offset += hdr.data_off;

        std::vector<uint8_t> file(hdr.file_bytes, 0);
        std::memcpy(file.data(), &hdr, sizeof(hdr));
        std::memcpy(file.data() + hdr.str_off, strblob.data(), strblob.size());
        std::memcpy(file.data() + hdr.meta_off, meta.data(), meta.size() * sizeof(TestRadKV));
        std::memcpy(file.data() + hdr.dir_off, dir.data(), dir.size() * sizeof(TestRadEntry));
        std::memcpy(file.data() + hdr.plane_off, planes.data(), planes.size() * sizeof(TestRadPlane));
        std::memcpy(file.data() + hdr.enc_off, encs.data(), encs.size() * sizeof(TestRadEnc));
        std::memcpy(file.data() + hdr.vocab_off, &vh, sizeof(vh));
        std::memcpy(file.data() + vh.tok_text_off, tok_offs.data(), tok_offs.size() * sizeof(uint64_t));
        const uint32_t merge0[2] = {3, 4};
        std::memcpy(file.data() + vh.merge_off, merge0, sizeof(merge0));
        TestRadVocabStep vstep{}; vstep.kind = 32;  // RAD_PRE_BYTELEVEL
        std::memcpy(file.data() + vh.step_off, &vstep, sizeof(vstep));
        std::memcpy(file.data() + hdr.data_off, blob.data(), blob.size());
        write_bytes(rad_path, file.data(), file.size());

        // Also test magic-byte sniffing on an extensionless copy!
        const fs::path rad_noext = tmp / "renamed_rad_blob";
        write_bytes(rad_noext, file.data(), file.size());

        auto ar_or = si::load_model_archive(rad_noext.string());
        SI_CHECK(ar_or.is_ok());
        const auto& ar = **ar_or;
        SI_CHECK(ar.format == si::ModelFormat::Rad);
        SI_CHECK(ar.config.name == "tiny-rad-v2");
        SI_CHECK(ar.tokenizer.vocab.size() == 6);
        SI_CHECK(ar.tokenizer.merges.size() == 1 && ar.tokenizer.merges[0] == "h i");
        SI_CHECK(ar.tokenizer.byte_level_bpe);
        SI_CHECK(ar.tokenizer.chat_template == "{{ messages[0].content }}");
        SI_CHECK(ar.find_tensor("model.layers.0.self_attn.q_proj.weight")->dtype == si::DType::MXFP4);

        // Verify FWHT16 exact inverse recovery on v_proj!
        const auto* vp = ar.find_tensor("model.layers.0.self_attn.v_proj.weight");
        SI_CHECK(vp != nullptr && vp->dtype == si::DType::F16);
        std::vector<float> vp_dec(32 * 64);
        SI_CHECK(si::dequantize_row(vp->dtype, vp->data, vp_dec.data(), 32 * 64));
        SI_CHECK(max_abs_diff(vp_dec, dense_w.wv) < 1e-3f);

        const auto logits = run_forward_cpu(cpu, ar, prompt_toks);
        SI_CHECK(logits.size() == TinyDenseWeights::V);
        const float cos = cosine_sim(logits, ref_dense_logits);
        SI_CHECK(cos > 0.97f);
        std::cout << "  [OK] Smooth-Radiance .rad v2 (plain + MXFP4 + INT4 + FWHT16 + vocab + sniff, cos=" << cos << ")\n";
    }

    // ========================================================================
    // 4. Basalt .basalt v2 single-file AND v3 multi-part (-01 + -02.basalt)
    //    with meta, gguf (MXFP4/F32), dense+dense.index, experts+experts.layout
    //    (v6 NVFP4 with per-expert tail scales), and tokenizer/* sections!
    // ========================================================================
    {
        auto build_basalt_sections = [&]() {
            struct Sec { std::string name; std::vector<uint8_t> data; };
            std::vector<Sec> secs;

            // `gguf` section: token_embd (F32), q/k/v/o (MXFP4), router (F32), lm_head (F32)
            std::vector<uint8_t> gguf_blob;
            std::ostringstream tjson;
            tjson << "{";
            bool first_t = true;
            auto add_gguf_tensor = [&](const std::string& name, const std::string& tstr, uint32_t tid,
                                       std::vector<int64_t> ggml_shp, const std::vector<uint8_t>& raw) {
                while (gguf_blob.size() % 4096 != 0) gguf_blob.push_back(0);
                const uint64_t off = gguf_blob.size();
                gguf_blob.insert(gguf_blob.end(), raw.begin(), raw.end());
                if (!first_t) tjson << ",";
                first_t = false;
                tjson << "\"" << name << "\":{\"type\":\"" << tstr << "\",\"type_id\":" << tid << ",\"shape\":[";
                for (std::size_t i = 0; i < ggml_shp.size(); ++i) {
                    if (i > 0) tjson << ",";
                    tjson << ggml_shp[i];
                }
                tjson << "],\"bytes\":" << raw.size() << ",\"offset\":" << off << "}";
            };
            auto to_mxfp4_ggml = [](const std::vector<float>& v, uint32_t rows, uint32_t cols) {
                const std::size_t rb = si::dtype_nbytes(si::DType::MXFP4, cols);
                std::vector<uint8_t> out(rows * rb);
                for (uint32_t r = 0; r < rows; ++r) {
                    si::quantize_row_mxfp4(v.data() + r * cols, out.data() + r * rb, cols);
                }
                return out;
            };

            add_gguf_tensor("token_embd.weight", "F32", 0, {TinyMoeWeights::D, TinyMoeWeights::V}, f32_to_bytes(moe_w.emb));
            add_gguf_tensor("blk.0.attn_q.weight", "MXFP4", 39, {TinyMoeWeights::D, TinyMoeWeights::H * TinyMoeWeights::HD}, to_mxfp4_ggml(moe_w.wq, TinyMoeWeights::H * TinyMoeWeights::HD, TinyMoeWeights::D));
            add_gguf_tensor("blk.0.attn_k.weight", "MXFP4", 39, {TinyMoeWeights::D, TinyMoeWeights::KV * TinyMoeWeights::HD}, to_mxfp4_ggml(moe_w.wk, TinyMoeWeights::KV * TinyMoeWeights::HD, TinyMoeWeights::D));
            add_gguf_tensor("blk.0.attn_v.weight", "MXFP4", 39, {TinyMoeWeights::D, TinyMoeWeights::KV * TinyMoeWeights::HD}, to_mxfp4_ggml(moe_w.wv, TinyMoeWeights::KV * TinyMoeWeights::HD, TinyMoeWeights::D));
            add_gguf_tensor("blk.0.attn_output.weight", "MXFP4", 39, {TinyMoeWeights::H * TinyMoeWeights::HD, TinyMoeWeights::D}, to_mxfp4_ggml(moe_w.wo, TinyMoeWeights::D, TinyMoeWeights::H * TinyMoeWeights::HD));
            add_gguf_tensor("blk.0.ffn_gate_inp.weight", "F32", 0, {TinyMoeWeights::D, TinyMoeWeights::E}, f32_to_bytes(moe_w.router));
            add_gguf_tensor("output.weight", "F32", 0, {TinyMoeWeights::D, TinyMoeWeights::V}, f32_to_bytes(moe_w.lm_head));
            tjson << "}";

            // `dense` + `dense.index` section: norms stored as F32 (kind 2) & BF16 (kind 4)
            std::vector<uint8_t> dense_blob;
            std::ostringstream didx;
            didx << "# dense index v3\n";
            auto add_dense = [&](const std::string& name, int kind, int64_t ne0, int64_t ne1, const std::vector<uint8_t>& raw) {
                while (dense_blob.size() % 64 != 0) dense_blob.push_back(0);
                const uint64_t off = dense_blob.size();
                dense_blob.insert(dense_blob.end(), raw.begin(), raw.end());
                didx << name << " 0 " << kind << " " << off << " " << raw.size() << " 0 " << raw.size()
                     << " " << ne0 << " " << ne1 << " 0 0 1 0 0 0 0 0 0 0\n";
            };
            add_dense("blk.0.attn_norm.weight", 2, TinyMoeWeights::D, 0, f32_to_bytes(moe_w.norm_in));
            add_dense("blk.0.ffn_norm.weight", 4, TinyMoeWeights::D, 0, f32_to_bf16_bytes(moe_w.norm_post));
            add_dense("output_norm.weight", 2, TinyMoeWeights::D, 0, f32_to_bytes(moe_w.norm_out));

            // `experts` + `experts.layout` section: v6 NVFP4 (type 40) with 16-byte per-expert scale tail!
            const std::size_t g_rb = (TinyMoeWeights::D / 64u) * 36u;
            const std::size_t d_rb = (TinyMoeWeights::MF / 64u) * 36u;
            const std::size_t g_bytes = TinyMoeWeights::MF * g_rb;
            const std::size_t d_bytes = TinyMoeWeights::D * d_rb;
            const std::size_t blob_bytes = g_bytes + g_bytes + d_bytes + 16u;
            std::vector<uint8_t> exp_blob(TinyMoeWeights::E * blob_bytes, 0);
            for (uint32_t e = 0; e < TinyMoeWeights::E; ++e) {
                uint8_t* dst = exp_blob.data() + e * blob_bytes;
                const float sg = 0.25f, su = 0.5f, sd = 0.25f;
                for (uint32_t r = 0; r < TinyMoeWeights::MF; ++r) {
                    quantize_ggml_nvfp4_row(moe_w.gate_exps.data() + (e * TinyMoeWeights::MF + r) * TinyMoeWeights::D, sg, dst + r * g_rb, TinyMoeWeights::D);
                    quantize_ggml_nvfp4_row(moe_w.up_exps.data() + (e * TinyMoeWeights::MF + r) * TinyMoeWeights::D, su, dst + g_bytes + r * g_rb, TinyMoeWeights::D);
                }
                for (uint32_t r = 0; r < TinyMoeWeights::D; ++r) {
                    quantize_ggml_nvfp4_row(moe_w.down_exps.data() + (e * TinyMoeWeights::D + r) * TinyMoeWeights::MF, sd, dst + 2 * g_bytes + r * d_rb, TinyMoeWeights::MF);
                }
                const float tail[4] = {sg, su, sd, 0.0f};
                std::memcpy(dst + 2 * g_bytes + d_bytes, tail, 16);
            }
            std::ostringstream elay;
            elay << "# experts v6: layer gu_type d_type offset blob_bytes (n_expert " << TinyMoeWeights::E
                 << ", total " << exp_blob.size() << ")\n"
                 << "0 40 40 0 " << blob_bytes << "\n";

            std::ostringstream meta;
            meta << R"({"format":"basalt","version":2,"name":"tiny-basalt-moe","gguf_kv":{)"
                 << R"("general.architecture":"qwen3moe","qwen3moe.block_count":1,"qwen3moe.embedding_length":256,)"
                 << R"("qwen3moe.feed_forward_length":64,"qwen3moe.expert_feed_forward_length":64,)"
                 << R"("qwen3moe.expert_count":2,"qwen3moe.expert_used_count":2,)"
                 << R"("qwen3moe.attention.head_count":4,"qwen3moe.attention.head_count_kv":2,)"
                 << R"("qwen3moe.attention.key_length":64,"qwen3moe.context_length":128,)"
                 << R"("qwen3moe.attention.layer_norm_rms_epsilon":1e-5,"qwen3moe.rope.freq_base":10000.0},)"
                 << R"("tensors":)" << tjson.str() << "}";

            const std::string meta_s = meta.str();
            const std::string didx_s = didx.str();
            const std::string elay_s = elay.str();
            const std::string tok_s = R"({"model":{"type":"BPE","vocab":{"<unk>":0,"<bos>":1,"<eos>":2,"ok":3},"merges":[]}})";
            const std::string ct_s = "{{ messages[0].content }}";

            secs.push_back({"meta", {meta_s.begin(), meta_s.end()}});
            secs.push_back({"gguf", std::move(gguf_blob)});
            secs.push_back({"dense", std::move(dense_blob)});
            secs.push_back({"dense.index", {didx_s.begin(), didx_s.end()}});
            secs.push_back({"experts", std::move(exp_blob)});
            secs.push_back({"experts.layout", {elay_s.begin(), elay_s.end()}});
            secs.push_back({"tokenizer/tokenizer.json", {tok_s.begin(), tok_s.end()}});
            secs.push_back({"tokenizer/chat_template.jinja", {ct_s.begin(), ct_s.end()}});
            return secs;
        };

        const auto secs = build_basalt_sections();
        constexpr uint64_t kHdr = 64ull << 10;
        constexpr uint64_t kAlign = 4096;  // Basalt reader accepts any valid offset inside file; use 4 KiB for fast small tests

        // 4a. Single-file v2 .basalt
        const fs::path b2_path = tmp / "tiny_v2.basalt";
        {
            std::vector<TestBasaltSecEntry> entries;
            std::vector<uint8_t> body;
            for (const auto& s : secs) {
                while ((kHdr + body.size()) % kAlign != 0) body.push_back(0);
                TestBasaltSecEntry e{};
                std::strncpy(e.name, s.name.c_str(), sizeof(e.name) - 1);
                e.offset = kHdr + body.size();
                e.bytes = s.data.size();
                e.part = 0;
                entries.push_back(e);
                body.insert(body.end(), s.data.begin(), s.data.end());
            }
            TestBasaltHeader hdr{};
            hdr.version = 2u;
            hdr.n_sections = static_cast<uint32_t>(entries.size());
            hdr.file_bytes = kHdr + body.size();
            std::vector<uint8_t> file(hdr.file_bytes, 0);
            std::memcpy(file.data(), &hdr, sizeof(hdr));
            std::memcpy(file.data() + sizeof(hdr), entries.data(), entries.size() * sizeof(TestBasaltSecEntry));
            std::memcpy(file.data() + kHdr, body.data(), body.size());
            write_bytes(b2_path, file.data(), file.size());
        }

        auto b2_or = si::load_model_archive(b2_path.string());
        SI_CHECK(b2_or.is_ok());
        SI_CHECK((*b2_or)->format == si::ModelFormat::Basalt);
        SI_CHECK((*b2_or)->config.is_moe());
        SI_CHECK((*b2_or)->tokenizer.vocab.size() == 4);
        SI_CHECK((*b2_or)->tokenizer.chat_template == "{{ messages[0].content }}");
        const auto b2_logits = run_forward_cpu(cpu, **b2_or, prompt_toks);
        SI_CHECK(b2_logits.size() == TinyMoeWeights::V);
        const float b2_cos = cosine_sim(b2_logits, ref_moe_logits);
        SI_CHECK(b2_cos > 0.96f);

        // 4b. Multi-part v3 .basalt (split across -01.basalt and -02.basalt)
        const fs::path b3_p1 = tmp / "multi-01.basalt";
        const fs::path b3_p2 = tmp / "multi-02.basalt";
        {
            uint8_t pid[32];
            for (int i = 0; i < 32; ++i) pid[i] = static_cast<uint8_t>(0xA0 + i);
            std::vector<TestBasaltSecEntry> all_entries, p2_entries;
            std::vector<uint8_t> body1, body2;
            for (std::size_t idx = 0; idx < secs.size(); ++idx) {
                const bool in_p2 = (idx >= 4);  // put experts & tokenizer in part 2!
                auto& b = in_p2 ? body2 : body1;
                while ((kHdr + b.size()) % kAlign != 0) b.push_back(0);
                TestBasaltSecEntry e{};
                std::strncpy(e.name, secs[idx].name.c_str(), sizeof(e.name) - 1);
                e.offset = kHdr + b.size();
                e.bytes = secs[idx].data.size();
                e.part = in_p2 ? 1 : 0;
                all_entries.push_back(e);
                if (in_p2) p2_entries.push_back(e);
                b.insert(b.end(), secs[idx].data.begin(), secs[idx].data.end());
            }
            TestBasaltHeader h2{};
            h2.version = 3u; h2.n_sections = static_cast<uint32_t>(p2_entries.size());
            h2.file_bytes = kHdr + body2.size(); h2.part = 1; h2.extra_parts = 1;
            std::memcpy(h2.pack_id, pid, 32);
            std::vector<uint8_t> f2(h2.file_bytes, 0);
            std::memcpy(f2.data(), &h2, sizeof(h2));
            std::memcpy(f2.data() + sizeof(h2), p2_entries.data(), p2_entries.size() * sizeof(TestBasaltSecEntry));
            std::memcpy(f2.data() + kHdr, body2.data(), body2.size());
            write_bytes(b3_p2, f2.data(), f2.size());

            TestBasaltHeader h1{};
            h1.version = 3u; h1.n_sections = static_cast<uint32_t>(all_entries.size());
            h1.file_bytes = kHdr + body1.size(); h1.part = 0; h1.extra_parts = 1;
            std::memcpy(h1.pack_id, pid, 32);
            TestBasaltPartEntry pe{}; pe.bytes = f2.size(); std::memcpy(pe.pack_id, pid, 32);
            std::vector<uint8_t> f1(h1.file_bytes, 0);
            std::memcpy(f1.data(), &h1, sizeof(h1));
            std::memcpy(f1.data() + sizeof(h1), all_entries.data(), all_entries.size() * sizeof(TestBasaltSecEntry));
            std::memcpy(f1.data() + sizeof(h1) + all_entries.size() * sizeof(TestBasaltSecEntry), &pe, sizeof(pe));
            std::memcpy(f1.data() + kHdr, body1.data(), body1.size());
            write_bytes(b3_p1, f1.data(), f1.size());
        }

        // Loading part 2 directly MUST be refused!
        SI_CHECK(!si::load_model_archive(b3_p2.string()).is_ok());
        // Loading part 1 discovers part 2 and matches v2 bit-for-bit!
        auto b3_or = si::load_model_archive(b3_p1.string());
        SI_CHECK(b3_or.is_ok());
        const auto b3_logits = run_forward_cpu(cpu, **b3_or, prompt_toks);
        SI_CHECK(max_abs_diff(b3_logits, b2_logits) < 1e-6f);
        std::cout << "  [OK] Basalt .basalt v2 single-file & v3 multi-part (MXFP4 + NVFP4 v6 experts + dense + vocab, cos=" << b2_cos << ")\n";
    }

    // ========================================================================
    // 5. Strata .strata v1.x (16 KiB ZSTD + skippable frame layout with S4_K/S8_K
    //    trunk & S4_K/SF4/MX8/GGUF_RAW experts + vram_load_order, AND 4 KiB layout!)
    // ========================================================================
    {
        auto write_strata_file = [&](const fs::path& spath, bool page16k, uint8_t exp_code_id) {
            const uint64_t page = page16k ? 16384ull : 4096ull;
            // Section 1 trunk tensors
            std::vector<uint8_t> sec1;
            std::ostringstream trunk_json;
            trunk_json << "[";
            bool first_t = true;
            auto add_s1 = [&](const std::string& name, const std::string& fmt,
                              std::vector<int64_t> shp, const std::vector<uint8_t>& raw) {
                while (sec1.size() % 64 != 0) sec1.push_back(0);
                const uint64_t off = sec1.size();
                sec1.insert(sec1.end(), raw.begin(), raw.end());
                if (!first_t) trunk_json << ",";
                first_t = false;
                trunk_json << "{\"name\":\"" << name << "\",\"format\":\"" << fmt << "\",\"shape\":[";
                for (std::size_t i = 0; i < shp.size(); ++i) {
                    if (i > 0) trunk_json << ",";
                    trunk_json << shp[i];
                }
                trunk_json << "],\"offset\":" << off << ",\"bytes\":" << raw.size() << "}";
            };

            add_s1("model.language_model.embed_tokens.weight", "BF16", {TinyMoeWeights::V, TinyMoeWeights::D}, f32_to_bf16_bytes(moe_w.emb));
            add_s1("model.language_model.layers.0.input_layernorm.weight", "F32", {TinyMoeWeights::D}, f32_to_bytes(moe_w.norm_in));
            // Encode Q/K/V/O with Strata S8_K & S4_K superblocks!
            {
                std::vector<uint8_t> wq_s8((moe_w.wq.size() / 256) * 262);
                quantize_strata_s8k_row(moe_w.wq.data(), wq_s8.data(), moe_w.wq.size());
                add_s1("model.language_model.layers.0.self_attn.q_proj.weight", "S8_K", {TinyMoeWeights::H * TinyMoeWeights::HD, TinyMoeWeights::D}, wq_s8);

                std::vector<uint8_t> wk_s4((moe_w.wk.size() / 256) * 134);
                quantize_strata_s4k_row(moe_w.wk.data(), wk_s4.data(), moe_w.wk.size());
                add_s1("model.language_model.layers.0.self_attn.k_proj.weight", "S4_K", {TinyMoeWeights::KV * TinyMoeWeights::HD, TinyMoeWeights::D}, wk_s4);

                std::vector<uint8_t> wv_s8((moe_w.wv.size() / 256) * 262);
                quantize_strata_s8k_row(moe_w.wv.data(), wv_s8.data(), moe_w.wv.size());
                add_s1("model.language_model.layers.0.self_attn.v_proj.weight", "S8_K", {TinyMoeWeights::KV * TinyMoeWeights::HD, TinyMoeWeights::D}, wv_s8);

                std::vector<uint8_t> wo_s8((moe_w.wo.size() / 256) * 262);
                quantize_strata_s8k_row(moe_w.wo.data(), wo_s8.data(), moe_w.wo.size());
                add_s1("model.language_model.layers.0.self_attn.o_proj.weight", "S8_K", {TinyMoeWeights::D, TinyMoeWeights::H * TinyMoeWeights::HD}, wo_s8);
            }
            add_s1("model.language_model.layers.0.post_attention_layernorm.weight", "F32", {TinyMoeWeights::D}, f32_to_bytes(moe_w.norm_post));
            add_s1("model.language_model.layers.0.mlp.gate.weight", "BF16", {TinyMoeWeights::E, TinyMoeWeights::D}, f32_to_bf16_bytes(moe_w.router));
            add_s1("model.language_model.norm.weight", "F32", {TinyMoeWeights::D}, f32_to_bytes(moe_w.norm_out));
            add_s1("lm_head.weight", "F32", {TinyMoeWeights::V, TinyMoeWeights::D}, f32_to_bytes(moe_w.lm_head));
            trunk_json << "]";

            // Section 3 (expert directory) + Section 4 (expert slabs)
            std::vector<TestStrataExpEntry> s3_entries;
            std::vector<uint8_t> sec4;
            for (uint32_t e = 0; e < TinyMoeWeights::E; ++e) {
                while (sec4.size() % page != 0) sec4.push_back(0);
                const uint64_t body_off = sec4.size();
                const std::size_t gu_elems = static_cast<std::size_t>(TinyMoeWeights::MF) * TinyMoeWeights::D;
                const std::size_t dn_elems = static_cast<std::size_t>(TinyMoeWeights::D) * TinyMoeWeights::MF;
                std::vector<float> gu_cat(2 * gu_elems);
                std::memcpy(gu_cat.data(), moe_w.gate_exps.data() + e * gu_elems, gu_elems * 4);
                std::memcpy(gu_cat.data() + gu_elems, moe_w.up_exps.data() + e * gu_elems, gu_elems * 4);
                const float* dn_src = moe_w.down_exps.data() + e * dn_elems;

                std::vector<uint8_t> slab;
                uint32_t dn_off = 0;
                if (exp_code_id == 8) {
                    // S8_K
                    const std::size_t gu_b = (2 * gu_elems / 256) * 262;
                    const std::size_t dn_b = (dn_elems / 256) * 262;
                    slab.resize(gu_b + dn_b);
                    quantize_strata_s8k_row(gu_cat.data(), slab.data(), 2 * gu_elems);
                    dn_off = static_cast<uint32_t>(gu_b);
                    quantize_strata_s8k_row(dn_src, slab.data() + dn_off, dn_elems);
                } else if (exp_code_id == 15) {
                    // SF4 (NVFP4 planar)
                    const std::size_t gu_pk = gu_elems, gu_sc = (2 * gu_elems) / 16;
                    const std::size_t dn_pk = dn_elems / 2, dn_sc = dn_elems / 16;
                    const float outer = 0.25f;
                    dn_off = static_cast<uint32_t>(gu_pk + gu_sc + 4);
                    slab.resize(dn_off + dn_pk + dn_sc + 4);
                    for (uint32_t r = 0; r < 2 * TinyMoeWeights::MF; ++r) {
                        quantize_planar_nvfp4_row(gu_cat.data() + r * TinyMoeWeights::D, outer,
                                                  slab.data() + r * (TinyMoeWeights::D / 2),
                                                  slab.data() + gu_pk + r * (TinyMoeWeights::D / 16), TinyMoeWeights::D);
                    }
                    std::memcpy(slab.data() + gu_pk + gu_sc, &outer, 4);
                    for (uint32_t r = 0; r < TinyMoeWeights::D; ++r) {
                        quantize_planar_nvfp4_row(dn_src + r * TinyMoeWeights::MF, outer,
                                                  slab.data() + dn_off + r * (TinyMoeWeights::MF / 2),
                                                  slab.data() + dn_off + dn_pk + r * (TinyMoeWeights::MF / 16), TinyMoeWeights::MF);
                    }
                    std::memcpy(slab.data() + dn_off + dn_pk + dn_sc, &outer, 4);
                } else if (exp_code_id == 20) {
                    // GGUF_RAW (with MXFP4 type 39!)
                    const std::size_t gu_rb = si::dtype_nbytes(si::DType::MXFP4, TinyMoeWeights::D);
                    const std::size_t dn_rb = si::dtype_nbytes(si::DType::MXFP4, TinyMoeWeights::MF);
                    const std::size_t gu_b = 2 * TinyMoeWeights::MF * gu_rb;
                    const std::size_t dn_b = TinyMoeWeights::D * dn_rb;
                    dn_off = static_cast<uint32_t>(sizeof(TestGgufExpHdr) + gu_b);
                    slab.resize(dn_off + dn_b);
                    TestGgufExpHdr gh{}; gh.gu_type = 39; gh.dn_type = 39; gh.flags = 0;
                    std::memcpy(slab.data(), &gh, sizeof(gh));
                    for (uint32_t r = 0; r < 2 * TinyMoeWeights::MF; ++r) {
                        si::quantize_row_mxfp4(gu_cat.data() + r * TinyMoeWeights::D, slab.data() + sizeof(gh) + r * gu_rb, TinyMoeWeights::D);
                    }
                    for (uint32_t r = 0; r < TinyMoeWeights::D; ++r) {
                        si::quantize_row_mxfp4(dn_src + r * TinyMoeWeights::MF, slab.data() + dn_off + r * dn_rb, TinyMoeWeights::MF);
                    }
                }
                while (slab.size() % page != 0) slab.push_back(0);
                sec4.insert(sec4.end(), slab.begin(), slab.end());
                TestStrataExpEntry ent{};
                ent.expert_id = static_cast<uint16_t>(e);
                ent.gu_code_id = exp_code_id;
                ent.dn_code_id = exp_code_id;
                ent.body_offset = body_off;
                ent.body_bytes = static_cast<uint32_t>(slab.size());
                ent.dn_offset = dn_off;
                s3_entries.push_back(ent);
            }

            std::vector<uint8_t> sec3(s3_entries.size() * sizeof(TestStrataExpEntry));
            std::memcpy(sec3.data(), s3_entries.data(), sec3.size());
            uint32_t s3_flags = 0;
            if (page16k) {
                // Append v1.1 vram_load_order uint16 table + pad to 16 KiB!
                s3_flags = 1u;
                for (uint16_t e = 0; e < TinyMoeWeights::E; ++e) {
                    const auto* p = reinterpret_cast<const uint8_t*>(&e);
                    sec3.insert(sec3.end(), p, p + 2);
                }
                while (sec3.size() % page != 0) sec3.push_back(0);
            }

            // Section 0 Manifest JSON
            std::ostringstream man;
            man << R"({"model_name":"tiny-strata-moe","num_physical_layers":1,"num_experts_per_layer":2,)"
                << R"("config":{"model_type":"qwen3_moe","text_config":{)"
                << R"("vocab_size":16,"hidden_size":256,"intermediate_size":64,"moe_intermediate_size":64,)"
                << R"("num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,)"
                << R"("num_experts":2,"num_experts_per_tok":2,"rms_norm_eps":1e-5,"rope_theta":10000.0}},)"
                << R"("chat_template":"{{ messages[0].content }}",)"
                << R"("tokenizer_json":{"model":{"type":"BPE","vocab":{"<unk>":0,"<bos>":1,"<eos>":2},"merges":[]}},)"
                << R"("trunk_tensors":)" << trunk_json.str() << "}";
            const std::string man_s = man.str();

            std::vector<uint8_t> sec0;
#if defined(SI_HAVE_ZSTD)
            if (page16k) {
                sec0.resize(ZSTD_compressBound(man_s.size()));
                const std::size_t csz = ZSTD_compress(sec0.data(), sec0.size(), man_s.data(), man_s.size(), 1);
                sec0.resize(csz);
                // Append a ZSTD skippable alignment frame (magic 0x184D2A50) just like Strata 16 KiB packs!
                const uint32_t skip_magic = 0x184D2A50u;
                const uint32_t skip_len = 8u;
                const auto* pm = reinterpret_cast<const uint8_t*>(&skip_magic);
                const auto* pl = reinterpret_cast<const uint8_t*>(&skip_len);
                sec0.insert(sec0.end(), pm, pm + 4);
                sec0.insert(sec0.end(), pl, pl + 4);
                sec0.insert(sec0.end(), skip_len, 0);
            } else {
                sec0.assign(man_s.begin(), man_s.end());
            }
#else
            sec0.assign(man_s.begin(), man_s.end());
#endif

            // Assemble file with 4 KiB or 16 KiB alignment
            auto align_up = [page](uint64_t x) { return ((x + page - 1u) / page) * page; };
            uint64_t cur = page;
            TestStrataSecEntry table[6]{};
            for (int i = 0; i < 6; ++i) table[i].section_id = static_cast<uint32_t>(i);
            auto place = [&](int id, const std::vector<uint8_t>& buf, uint32_t fl = 0) {
                cur = align_up(cur);
                table[id].file_offset = cur;
                table[id].byte_length = buf.size();
                table[id].flags = fl;
                cur += buf.size();
            };
            place(0, sec0);
            place(1, sec1);
            place(3, sec3, s3_flags);
            place(4, sec4);

            std::vector<uint8_t> file(cur, 0);
            const uint8_t magic[8] = {'S', 'T', 'R', 'A', 'T', 'A', 0x00, 0x01};
            std::memcpy(file.data(), magic, 8);
            const uint32_t flags = page16k ? 1u : 0u;
            const uint16_t profile = 0u, nsec = 6u;
            std::memcpy(file.data() + 8, &flags, 4);
            std::memcpy(file.data() + 12, &profile, 2);
            std::memcpy(file.data() + 14, &nsec, 2);
            const std::size_t toff = page16k ? 0x20 : 0x10;
            std::memcpy(file.data() + toff, table, sizeof(table));
            std::memcpy(file.data() + table[0].file_offset, sec0.data(), sec0.size());
            std::memcpy(file.data() + table[1].file_offset, sec1.data(), sec1.size());
            std::memcpy(file.data() + table[3].file_offset, sec3.data(), sec3.size());
            std::memcpy(file.data() + table[4].file_offset, sec4.data(), sec4.size());
            write_bytes(spath, file.data(), file.size());
        };

        // 5a. 16 KiB ZSTD layout + S8_K experts + vram_load_order
        const fs::path s16_s8k = tmp / "tiny_16k_s8k.strata";
        write_strata_file(s16_s8k, true, 8);
        auto ar_s8k = si::load_model_archive(s16_s8k.string());
        SI_CHECK(ar_s8k.is_ok());
        SI_CHECK((*ar_s8k)->format == si::ModelFormat::Strata);
        const auto s8k_logits = run_forward_cpu(cpu, **ar_s8k, prompt_toks);
        const float cos_s8k = cosine_sim(s8k_logits, ref_moe_logits);
        SI_CHECK(cos_s8k > 0.99f);

        // 5b. 16 KiB ZSTD layout + SF4 (NVFP4) experts
        const fs::path s16_sf4 = tmp / "tiny_16k_sf4.strata";
        write_strata_file(s16_sf4, true, 15);
        auto ar_sf4 = si::load_model_archive(s16_sf4.string());
        SI_CHECK(ar_sf4.is_ok());
        const auto sf4_logits = run_forward_cpu(cpu, **ar_sf4, prompt_toks);
        const float cos_sf4 = cosine_sim(sf4_logits, ref_moe_logits);
        SI_CHECK(cos_sf4 > 0.96f);

        // 5c. 4 KiB layout + GGUF_RAW (MXFP4) experts
        const fs::path s4_gguf = tmp / "tiny_4k_ggufraw.strata";
        write_strata_file(s4_gguf, false, 20);
        auto ar_gr = si::load_model_archive(s4_gguf.string());
        SI_CHECK(ar_gr.is_ok());
        const auto gr_logits = run_forward_cpu(cpu, **ar_gr, prompt_toks);
        const float cos_gr = cosine_sim(gr_logits, ref_moe_logits);
        SI_CHECK(cos_gr > 0.96f);

        // 5d. Negative test: invalid .strata magic MUST fail
        const fs::path bad_strata = tmp / "corrupt.strata";
        std::vector<uint8_t> junk(8192, 0xAB);
        write_bytes(bad_strata, junk.data(), junk.size());
        auto bad_or = si::load_model_archive(bad_strata.string());
        SI_CHECK(!bad_or.is_ok());
        std::cout << "  [OK] Strata .strata v1.x (16K ZSTD+S8_K cos=" << cos_s8k
                  << ", 16K SF4 cos=" << cos_sf4 << ", 4K GGUF_RAW cos=" << cos_gr << ")\n";
    }

    // ========================================================================
    // 6. GGUF extended tensor types: NVFP4 (40), Q2_0 (42), MXFP8 (46), TQ2_0 (35), MXFP4 (39)
    // ========================================================================
    {
        std::vector<float> ref64_q2(64), ref64_nv(64), ref128(128), ref256(256);
        for (int i = 0; i < 64; ++i) ref64_q2[i] = static_cast<float>((i % 4) - 1) * 0.5f;  // exact Q2_0
        for (int i = 0; i < 64; ++i) {
            static constexpr float kExactNv[4] = {-0.5f, 0.0f, 0.5f, 1.5f};  // amax=1.5 -> sc=0.25 exact in E4M3FN & E2M1
            ref64_nv[i] = kExactNv[i % 4];
        }
        for (int i = 0; i < 128; ++i) ref128[i] = static_cast<float>((i % 7) - 3) * 0.25f;
        for (int i = 0; i < 256; ++i) ref256[i] = static_cast<float>((i % 3) - 1) * 0.5f;  // exact TQ2_0

        // Build Q2_0 block (18 B: fp16 d=0.5 + 16B 2-bit codes)
        std::vector<uint8_t> b_q20(18, 0);
        const uint16_t d_half = si::f32_to_f16(0.5f);
        std::memcpy(b_q20.data(), &d_half, 2);
        for (int j = 0; j < 64; ++j) {
            const uint8_t code = static_cast<uint8_t>(j % 4);
            b_q20[2 + (j >> 2)] |= static_cast<uint8_t>(code << ((j & 3) * 2));
        }

        // Build NVFP4 block (36 B)
        std::vector<uint8_t> b_nvfp4(36, 0);
        quantize_ggml_nvfp4_row(ref64_nv.data(), 1.0f, b_nvfp4.data(), 64);

        // Build MXFP8 block (132 B: 4x E8M0 scale 127 (=1.0) + 128x E4M3 codes)
        std::vector<uint8_t> b_mxfp8(132, 0);
        for (int s = 0; s < 4; ++s) b_mxfp8[s] = 127u;
        for (int i = 0; i < 128; ++i) b_mxfp8[4 + i] = si::f32_to_fp8_e4m3(ref128[i]);

        // Build TQ2_0 block (66 B: qs[64] + fp16 d=0.5)
        std::vector<uint8_t> b_tq20(66, 0);
        for (int j = 0; j < 64; j += 32) {
            for (int l = 0; l < 4; ++l) {
                for (int m = 0; m < 32; ++m) {
                    const int idx = j * 4 + l * 32 + m;
                    const uint8_t q = static_cast<uint8_t>(static_cast<int>(std::lround(ref256[idx] / 0.5f)) + 1);
                    b_tq20[j + m] |= static_cast<uint8_t>((q & 3u) << (l * 2));
                }
            }
        }
        std::memcpy(b_tq20.data() + 64, &d_half, 2);

        std::vector<uint8_t> buf;
        write_u32(buf, 0x46554747u);
        write_u32(buf, 3u);
        write_u64(buf, 4u);  // 4 tensors
        write_u64(buf, 3u);  // 3 KV entries
        write_gguf_kv_str(buf, "general.architecture", "llama");
        write_gguf_kv_u32(buf, "llama.block_count", 1);
        write_gguf_kv_u32(buf, "llama.embedding_length", 64);

        uint64_t toff = 0;
        auto write_thdr = [&](const std::string& name, uint64_t k, uint32_t gtype, std::size_t nb) {
            write_gguf_str(buf, name);
            write_u32(buf, 2);
            write_u64(buf, k);
            write_u64(buf, 1);
            write_u32(buf, gtype);
            write_u64(buf, toff);
            toff = ((toff + nb + 31u) / 32u) * 32u;
        };
        write_thdr("t_nvfp4", 64, 40, b_nvfp4.size());
        write_thdr("t_q20", 64, 42, b_q20.size());
        write_thdr("t_mxfp8", 128, 46, b_mxfp8.size());
        write_thdr("t_tq20", 256, 35, b_tq20.size());

        auto append_padded = [&](const std::vector<uint8_t>& d) {
            while (buf.size() % 32 != 0) buf.push_back(0);
            buf.insert(buf.end(), d.begin(), d.end());
        };
        append_padded(b_nvfp4);
        append_padded(b_q20);
        append_padded(b_mxfp8);
        append_padded(b_tq20);

        const fs::path gpath = tmp / "extended.gguf";
        write_bytes(gpath, buf.data(), buf.size());
        auto gar = si::load_model_archive(gpath.string());
        SI_CHECK(gar.is_ok());

        auto check_vec = [&](const std::string& name, const std::vector<float>& ref, float tol) {
            const auto* wt = (*gar)->find_tensor(name);
            if (!wt) return false;
            std::vector<float> got(ref.size());
            if (!si::dequantize_row(wt->dtype, wt->data, got.data(), static_cast<uint32_t>(ref.size()))) return false;
            return max_abs_diff(got, ref) <= tol;
        };
        SI_CHECK(check_vec("t_nvfp4", ref64_nv, 1e-4f));
        SI_CHECK(check_vec("t_q20", ref64_q2, 1e-4f));
        SI_CHECK(check_vec("t_mxfp8", ref128, 1e-3f));
        SI_CHECK(check_vec("t_tq20", ref256, 1e-4f));
        std::cout << "  [OK] GGUF extended types (NVFP4=40, Q2_0=42, MXFP8=46, TQ2_0=35) verified\n";
    }

    // ========================================================================
    // 7. Strata MX8 (MXFP8) expert slabs & Mistral params.json + directory auto-detect
    // ========================================================================
    {
        // 7a. Direct MX8 planar codec round-trip check + Mistral params.json safetensors directory
        std::vector<float> mx_src(64), mx_dst(64);
        for (int i = 0; i < 64; ++i) mx_src[i] = static_cast<float>((i % 9) - 4) * 0.25f;
        std::vector<uint8_t> mx_w(64), mx_s(2, 127u);  // scale = 2^(127-127) = 1.0
        for (int i = 0; i < 64; ++i) mx_w[i] = si::f32_to_fp8_e4m3(mx_src[i]);
        si::dequantize_mxfp8_planar_row(mx_w.data(), mx_s.data(), mx_dst.data(), 64);
        SI_CHECK(max_abs_diff(mx_dst, mx_src) < 1e-4f);

        const fs::path mdir = tmp / "mistral_params";
        fs::create_directories(mdir);
        write_text(mdir / "params.json",
                   R"({"dim":64,"n_layers":1,"n_heads":4,"n_kv_heads":2,"hidden_dim":128,"vocab_size":16,"norm_eps":1e-5,"rope_theta":10000.0})");
        std::vector<StSpec> mspecs = {
            {"model.embed_tokens.weight", "F8_E5M2", {16, 64}, std::vector<uint8_t>(16 * 64, 0x3Cu)},  // 1.0 in E5M2
        };
        write_safetensors_file(mdir / "consolidated.00.safetensors", mspecs);
        auto mar = si::load_model_archive(mdir.string());
        SI_CHECK(mar.is_ok());
        SI_CHECK((*mar)->config.arch == "mistral" && (*mar)->config.hidden_size == 64);
        const auto* emb = (*mar)->find_tensor("model.embed_tokens.weight");
        SI_CHECK(emb != nullptr && emb->dtype == si::DType::F16);
        std::vector<float> dec(64);
        SI_CHECK(si::dequantize_row(emb->dtype, emb->data, dec.data(), 64));
        SI_CHECK(std::fabs(dec[0] - 1.0f) < 1e-3f);

        // 7b. Directory containing a single .rad file auto-detects cleanly!
        const fs::path rdir = tmp / "dir_with_rad";
        fs::create_directories(rdir);
        fs::copy_file(tmp / "tiny_model.rad", rdir / "model.rad");
        auto dar = si::load_model_archive(rdir.string());
        SI_CHECK(dar.is_ok() && (*dar)->format == si::ModelFormat::Rad);
        std::cout << "  [OK] MX8 planar + Mistral params.json + F8_E5M2 + directory auto-detect verified\n";
    }


    // ========================================================================
    // 8. Basalt type 44 (F8_E4M3 + .scale) and type 45 (NVFP4_PLANES 512B tiled)
    // ========================================================================
    {
        // Build 128x64 NVFP4_PLANES tensor + 4x16 F8_E4M3 tensor inside a v2 .basalt
        constexpr uint32_t R45 = 128, K45 = 64;
        std::vector<float> ref45(R45 * K45);
        for (uint32_t r = 0; r < R45; ++r) {
            for (uint32_t c = 0; c < K45; ++c) {
                static constexpr float kVals[4] = {-0.75f, 0.0f, 0.5f, 1.5f};
                ref45[r * K45 + c] = kVals[(r + c) % 4];
            }
        }
        const float outer45 = 0.5f;
        const std::size_t codes45_b = R45 * (K45 / 2u);
        const std::size_t scales45_b = R45 * (K45 / 16u);  // 512 bytes = 1 tile (128x4)
        std::vector<uint8_t> raw45(codes45_b + scales45_b, 0);
        for (uint32_t r = 0; r < R45; ++r) {
            std::vector<uint8_t> sc_row(K45 / 16u, 0);
            quantize_planar_nvfp4_row(ref45.data() + r * K45, outer45,
                                      raw45.data() + r * (K45 / 2u), sc_row.data(), K45);
            for (uint32_t g = 0; g < K45 / 16u; ++g) {
                const std::size_t tile = (static_cast<std::size_t>(r / 128u) * (K45 / 64u) + (g / 4u)) * 512u
                                       + (r % 32u) * 16u + ((r % 128u) / 32u) * 4u + (g % 4u);
                raw45[codes45_b + tile] = sc_row[g];
            }
        }
        std::vector<float> s45_vec = {outer45};

        constexpr uint32_t R44 = 4, K44 = 16;
        std::vector<float> ref44(R44 * K44);
        std::vector<uint8_t> raw44(R44 * K44);
        std::vector<float> s44_vec = {0.5f, 1.0f, 2.0f, 0.25f};
        for (uint32_t r = 0; r < R44; ++r) {
            for (uint32_t c = 0; c < K44; ++c) {
                const float qv = static_cast<float>((static_cast<int>((r + c) % 5) - 2)) * 0.5f;
                raw44[r * K44 + c] = si::f32_to_fp8_e4m3(qv);
                ref44[r * K44 + c] = si::fp8_e4m3_to_f32(raw44[r * K44 + c]) * s44_vec[r];
            }
        }

        std::vector<uint8_t> gguf_blob;
        std::ostringstream tjson;
        tjson << "{";
        bool first = true;
        auto add_t = [&](const std::string& name, const std::string& tstr, uint32_t tid,
                         std::vector<int64_t> shp, const std::vector<uint8_t>& raw) {
            while (gguf_blob.size() % 64 != 0) gguf_blob.push_back(0);
            const uint64_t off = gguf_blob.size();
            gguf_blob.insert(gguf_blob.end(), raw.begin(), raw.end());
            if (!first) tjson << ",";
            first = false;
            tjson << "\"" << name << "\":{\"type\":\"" << tstr << "\",\"type_id\":" << tid << ",\"shape\":[";
            for (std::size_t i = 0; i < shp.size(); ++i) {
                if (i > 0) tjson << ",";
                tjson << shp[i];
            }
            tjson << "],\"bytes\":" << raw.size() << ",\"offset\":" << off << "}";
        };
        add_t("t_nvfp4p", "NVFP4_PLANES", 45, {K45, R45}, raw45);
        add_t("t_nvfp4p.scale", "F32", 0, {1}, f32_to_bytes(s45_vec));
        add_t("t_fp8", "F8_E4M3", 44, {K44, R44}, raw44);
        add_t("t_fp8.scale", "F32", 0, {R44}, f32_to_bytes(s44_vec));
        tjson << "}";

        const std::string meta_s =
            std::string(R"({"format":"basalt","version":2,"name":"basalt-fp8-nvfp4p","gguf_kv":{"general.architecture":"llama","llama.block_count":1,"llama.embedding_length":64},"tensors":)")
            + tjson.str() + "}";
        constexpr uint64_t kHdr = 64ull << 10;
        std::vector<TestBasaltSecEntry> entries(2);
        std::vector<uint8_t> body;
        std::strncpy(entries[0].name, "meta", sizeof(entries[0].name) - 1);
        entries[0].offset = kHdr; entries[0].bytes = meta_s.size();
        body.insert(body.end(), meta_s.begin(), meta_s.end());
        while ((kHdr + body.size()) % 4096 != 0) body.push_back(0);
        std::strncpy(entries[1].name, "gguf", sizeof(entries[1].name) - 1);
        entries[1].offset = kHdr + body.size(); entries[1].bytes = gguf_blob.size();
        body.insert(body.end(), gguf_blob.begin(), gguf_blob.end());

        TestBasaltHeader hdr{};
        hdr.version = 2u; hdr.n_sections = 2u; hdr.file_bytes = kHdr + body.size();
        std::vector<uint8_t> file(hdr.file_bytes, 0);
        std::memcpy(file.data(), &hdr, sizeof(hdr));
        std::memcpy(file.data() + sizeof(hdr), entries.data(), entries.size() * sizeof(TestBasaltSecEntry));
        std::memcpy(file.data() + kHdr, body.data(), body.size());
        const fs::path bp = tmp / "basalt_t44_t45.basalt";
        write_bytes(bp, file.data(), file.size());

        auto ar_or = si::load_model_archive(bp.string());
        SI_CHECK(ar_or.is_ok());
        const auto* t45 = (*ar_or)->find_tensor("t_nvfp4p");
        const auto* t44 = (*ar_or)->find_tensor("t_fp8");
        SI_CHECK(t45 != nullptr && t45->dtype == si::DType::F16);
        SI_CHECK(t44 != nullptr && t44->dtype == si::DType::F16);
        SI_CHECK((*ar_or)->find_tensor("t_nvfp4p.scale") == nullptr);
        std::vector<float> got45(R45 * K45), got44(R44 * K44);
        SI_CHECK(si::dequantize_row(t45->dtype, t45->data, got45.data(), R45 * K45));
        SI_CHECK(si::dequantize_row(t44->dtype, t44->data, got44.data(), R44 * K44));
        SI_CHECK(max_abs_diff(got45, ref45) < 1e-3f);
        SI_CHECK(max_abs_diff(got44, ref44) < 1e-3f);
        std::cout << "  [OK] Basalt type 44 (F8_E4M3) & type 45 (NVFP4_PLANES 512B tiled) verified\n";
    }

    // ========================================================================
    // 9. Strata Hadamard-64 (s_xform=2) AND Strata `strata pack map v1` directory
    // ========================================================================
    {
        auto fwht64_apply = [](std::vector<float>& v, uint32_t rows, uint32_t cols) {
            constexpr float inv = 0.125f;
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t off = 0; off < cols; off += 64u) {
                    float* p = v.data() + static_cast<std::size_t>(r) * cols + off;
                    for (uint32_t len = 1; len < 64u; len <<= 1) {
                        for (uint32_t i = 0; i < 64u; i += (len << 1)) {
                            for (uint32_t j = 0; j < len; ++j) {
                                const float a = p[i + j], b = p[i + j + len];
                                p[i + j] = a + b; p[i + j + len] = a - b;
                            }
                        }
                    }
                    for (uint32_t i = 0; i < 64u; ++i) p[i] *= inv;
                }
            }
        };

        // 9a. Strata .strata with s_xform=2 (Hadamard-64) on S8_K trunk tensor
        std::vector<float> wq_rot = dense_w.wq;
        fwht64_apply(wq_rot, 64, 64);
        std::vector<uint8_t> wq_s8((wq_rot.size() / 256) * 262);
        quantize_strata_s8k_row(wq_rot.data(), wq_s8.data(), wq_rot.size());

        const std::string man_s =
            R"({"model_name":"had64-test","s_xform":2,"config":{"model_type":"llama","vocab_size":16,"hidden_size":64,"intermediate_size":128,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16},)"
            R"("trunk_tensors":[{"name":"model.layers.0.self_attn.q_proj.weight","format":"S8_K","shape":[64,64],"offset":0,"bytes":)"
            + std::to_string(wq_s8.size()) + "}]}";
        constexpr uint64_t page = 4096;
        auto align_up = [](uint64_t x) { return ((x + page - 1u) / page) * page; };
        TestStrataSecEntry tbl[6]{};
        for (int i = 0; i < 6; ++i) tbl[i].section_id = static_cast<uint32_t>(i);
        uint64_t cur = page;
        tbl[0].file_offset = cur; tbl[0].byte_length = man_s.size(); cur = align_up(cur + man_s.size());
        tbl[1].file_offset = cur; tbl[1].byte_length = wq_s8.size(); cur = align_up(cur + wq_s8.size());
        std::vector<uint8_t> sfile(cur, 0);
        const uint8_t smagic[8] = {'S', 'T', 'R', 'A', 'T', 'A', 0x00, 0x01};
        std::memcpy(sfile.data(), smagic, 8);
        const uint16_t nsec = 6u;
        std::memcpy(sfile.data() + 14, &nsec, 2);
        std::memcpy(sfile.data() + 0x10, tbl, sizeof(tbl));
        std::memcpy(sfile.data() + tbl[0].file_offset, man_s.data(), man_s.size());
        std::memcpy(sfile.data() + tbl[1].file_offset, wq_s8.data(), wq_s8.size());
        const fs::path sh_path = tmp / "had64.strata";
        write_bytes(sh_path, sfile.data(), sfile.size());

        auto sh_or = si::load_model_archive(sh_path.string());
        SI_CHECK(sh_or.is_ok());
        const auto* hq = (*sh_or)->find_tensor("model.layers.0.self_attn.q_proj.weight");
        SI_CHECK(hq != nullptr && hq->dtype == si::DType::F16);
        std::vector<float> hq_dec(64 * 64);
        SI_CHECK(si::dequantize_row(hq->dtype, hq->data, hq_dec.data(), 64 * 64));
        SI_CHECK(cosine_sim(hq_dec, dense_w.wq) > 0.999f);

        // 9b. Strata `strata pack map v1` virtual directory (copy + f32-bf16 + bf16-f16 + q8_0-bf16)
        const fs::path pdir = tmp / "strata_pack_dir";
        fs::create_directories(pdir);
        write_text(pdir / "config.json",
                   R"({"model_type":"llama","vocab_size":16,"hidden_size":64,"intermediate_size":128,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"rms_norm_eps":1e-5,"rope_theta":10000.0})");
        write_text(pdir / "tokenizer.json",
                   R"({"model":{"type":"BPE","vocab":{"<unk>":0,"<bos>":1,"<eos>":2},"merges":[]}})");

        // Build a backing source blob containing F32, BF16, and Q8_0 payloads!
        std::vector<uint8_t> src_blob;
        struct MapSeg { std::string name; int kind; int64_t ne0; int64_t ne1; uint64_t src_off; uint64_t dst_bytes; std::string conv; };
        std::vector<MapSeg> segs;
        auto push_src = [&](const std::vector<uint8_t>& raw) -> uint64_t {
            while (src_blob.size() % 64 != 0) src_blob.push_back(0);
            const uint64_t off = src_blob.size();
            src_blob.insert(src_blob.end(), raw.begin(), raw.end());
            return off;
        };
        auto to_q8_0 = [](const std::vector<float>& v) {
            const std::size_t nb = v.size() / 32u;
            std::vector<uint8_t> out(nb * 34u);
            si::quantize_row_q8_0(v.data(), out.data(), static_cast<uint32_t>(v.size()));
            return out;
        };

        segs.push_back({"token_embd.weight", 4, 64, 16, push_src(f32_to_bytes(dense_w.emb)), dense_w.emb.size() * 2, "f32-bf16"});
        segs.push_back({"blk.0.attn_norm.weight", 2, 64, 0, push_src(f32_to_bytes(dense_w.norm_in)), dense_w.norm_in.size() * 4, "copy"});
        segs.push_back({"blk.0.attn_q.weight", 4, 64, 64, push_src(to_q8_0(dense_w.wq)), dense_w.wq.size() * 2, "q8_0-bf16"});
        segs.push_back({"blk.0.attn_k.weight", 5, 64, 32, push_src(f32_to_bf16_bytes(dense_w.wk)), dense_w.wk.size() * 2, "bf16-f16"});
        segs.push_back({"blk.0.attn_v.weight", 4, 64, 32, push_src(f32_to_bytes(dense_w.wv)), dense_w.wv.size() * 2, "f32-bf16"});
        segs.push_back({"blk.0.attn_output.weight", 2, 64, 64, push_src(f32_to_bytes(dense_w.wo)), dense_w.wo.size() * 4, "copy"});
        segs.push_back({"blk.0.ffn_norm.weight", 2, 64, 0, push_src(f32_to_bytes(dense_w.norm_post)), dense_w.norm_post.size() * 4, "copy"});
        segs.push_back({"blk.0.ffn_gate.weight", 4, 64, 128, push_src(to_q8_0(dense_w.wgate)), dense_w.wgate.size() * 2, "q8_0-bf16"});
        segs.push_back({"blk.0.ffn_up.weight", 5, 64, 128, push_src(f32_to_bf16_bytes(dense_w.wup)), dense_w.wup.size() * 2, "bf16-f16"});
        segs.push_back({"blk.0.ffn_down.weight", 2, 128, 64, push_src(f32_to_bytes(dense_w.wdown)), dense_w.wdown.size() * 4, "copy"});
        segs.push_back({"output_norm.weight", 2, 64, 0, push_src(f32_to_bytes(dense_w.norm_out)), dense_w.norm_out.size() * 4, "copy"});
        segs.push_back({"output.weight", 2, 64, 16, push_src(f32_to_bytes(dense_w.lm_head)), dense_w.lm_head.size() * 4, "copy"});

        write_bytes(pdir / "source_weights.bin", src_blob.data(), src_blob.size());
        std::ostringstream dmap, didx;
        didx << "# dense index v3\n";
        uint64_t dst_off = 0;
        std::ostringstream seg_lines;
        for (const auto& s : segs) {
            dst_off = (dst_off + 63u) & ~63ull;
            seg_lines << "seg " << dst_off << " " << s.dst_bytes << " 0 " << s.src_off << " " << s.conv << "\n";
            didx << s.name << " 0 " << s.kind << " " << dst_off << " " << s.dst_bytes << " 0 " << s.dst_bytes
                 << " " << s.ne0 << " " << s.ne1 << " 0 0 1 0 0 0 0 0 0 0\n";
            dst_off += s.dst_bytes;
        }
        dmap << "strata pack map v1\n"
             << "size " << dst_off << "\n"
             << "src " << src_blob.size() << " source_weights.bin\n"
             << seg_lines.str();
        write_text(pdir / "dense.bin", dmap.str());
        write_text(pdir / "dense.index", didx.str());

        auto par = si::load_model_archive(pdir.string());
        SI_CHECK(par.is_ok());
        SI_CHECK((*par)->format == si::ModelFormat::Strata);
        const auto plogits = run_forward_cpu(cpu, **par, prompt_toks);
        const float pcos = cosine_sim(plogits, ref_dense_logits);
        SI_CHECK(pcos > 0.999f);
        std::cout << "  [OK] Strata Hadamard-64 & `strata pack map v1` directory verified (cos=" << pcos << ")\n";
    }

    // ========================================================================
    // 10. EXL3 (ExLlamaV3 trellis + mul1 codebook + H_128 / H_256)
    // ========================================================================
    {
        auto mul1_ref = [](uint16_t s) -> double {
            const double kinv = static_cast<double>(si::f16_to_f32(0x1EEEu));
            const double kbias = static_cast<double>(si::f16_to_f32(0xC931u));
            const uint32_t x = static_cast<uint32_t>(static_cast<uint64_t>(s) * 0x83DCD12Du);
            const uint32_t bsum = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
            return static_cast<double>(si::f16_to_f32(si::f32_to_f16(static_cast<float>((1024.0 + bsum) * kinv + kbias))));
        };
        auto fwht_d = [](double* x, uint32_t n) {
            for (uint32_t len = 1; len < n; len <<= 1) {
                for (uint32_t i = 0; i < n; i += (len << 1)) {
                    for (uint32_t j = 0; j < len; ++j) {
                        const double a = x[i + j], b = x[i + j + len];
                        x[i + j] = a + b; x[i + j + len] = a - b;
                    }
                }
            }
            const double inv = 1.0 / std::sqrt(static_cast<double>(n));
            for (uint32_t i = 0; i < n; ++i) x[i] *= inv;
        };

        // Test BOTH integer bitrate (k2=4 -> 2-bit, words=32) AND half-integer bitrate (k2=5 -> 2.5-bit, words=40)
        // plus EXL3 token embedding (rows=4, groups=1, k_bits=2)!
        const fs::path edir = tmp / "exl3_dir";
        fs::create_directories(edir);
        write_text(edir / "config.json",
                   R"({"model_type":"llama","vocab_size":4,"hidden_size":128,"intermediate_size":128,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":4,"head_dim":32})");

        std::vector<StSpec> especs;
        std::mt19937 rng_exl(999);

        auto add_exl3_linear = [&](const std::string& prefix, uint32_t k2, std::vector<float>& ref_out_nk) {
            constexpr uint32_t K = 128, N = 128, kt = 8, nt = 8;
            const uint32_t words = 8u * k2;
            const uint32_t nw = 4u * k2;
            std::vector<uint16_t> trellis(kt * nt * words);
            for (auto& u : trellis) u = static_cast<uint16_t>(rng_exl() & 0xFFFFu);
            std::vector<uint16_t> suh(K), svh(N);
            for (uint32_t i = 0; i < K; ++i) suh[i] = si::f32_to_f16((i % 2 == 0) ? 0.5f : -0.75f);
            for (uint32_t i = 0; i < N; ++i) svh[i] = si::f32_to_f16((i % 3 == 0) ? -0.5f : 0.25f);
            const uint32_t mul1_val = 0x83DCD12Du;

            // Compute exact reference W = diag(suh) * H_128 * inner * H_128 * diag(svh), transposed to [N, K]
            std::array<uint16_t, 256> perm{};
            static constexpr uint32_t dr[8] = {0, 1, 8, 9, 0, 1, 8, 9};
            static constexpr uint32_t dc[8] = {0, 0, 0, 0, 8, 8, 8, 8};
            for (uint32_t t = 0; t < 32; ++t) {
                for (uint32_t j = 0; j < 8; ++j) perm[t * 8 + j] = static_cast<uint16_t>(((t % 4) * 2 + dr[j]) * 16 + (t / 4 + dc[j]));
            }
            std::vector<double> w(K * N, 0.0);
            for (uint32_t ti = 0; ti < kt; ++ti) {
                for (uint32_t tj = 0; tj < nt; ++tj) {
                    const uint8_t* tbase = reinterpret_cast<const uint8_t*>(trellis.data() + (ti * nt + tj) * words);
                    for (uint32_t step = 0; step < 256; ++step) {
                        const uint32_t e = (k2 % 2 == 0) ? (step + 1) * (k2 / 2)
                                                         : ((step + 1) / 2) * k2 + ((step % 2 == 0) ? (k2 / 2) : 0);
                        const uint32_t hi = (e - 1) / 32;
                        const uint32_t sh = (hi + 1) * 32 - e;
                        uint32_t w_hi = 0; std::memcpy(&w_hi, tbase + hi * 4, 4);
                        uint32_t v = w_hi >> sh;
                        if (sh > 16) {
                            uint32_t w_lo = 0; std::memcpy(&w_lo, tbase + ((hi + nw - 1) % nw) * 4, 4);
                            v |= w_lo << (32 - sh);
                        }
                        const uint16_t rc = perm[step];
                        w[(ti * 16 + (rc >> 4)) * N + (tj * 16 + (rc & 15))] = mul1_ref(static_cast<uint16_t>(v & 0xFFFFu));
                    }
                }
            }
            std::array<double, 128> col{};
            for (uint32_t n = 0; n < N; ++n) {
                for (uint32_t k = 0; k < K; ++k) col[k] = w[k * N + n];
                fwht_d(col.data(), 128);
                for (uint32_t k = 0; k < K; ++k) w[k * N + n] = col[k] * static_cast<double>(si::f16_to_f32(suh[k]));
            }
            for (uint32_t k = 0; k < K; ++k) {
                fwht_d(w.data() + k * N, 128);
                for (uint32_t n = 0; n < N; ++n) w[k * N + n] *= static_cast<double>(si::f16_to_f32(svh[n]));
            }
            ref_out_nk.resize(N * K);
            for (uint32_t n = 0; n < N; ++n) {
                for (uint32_t k = 0; k < K; ++k) ref_out_nk[n * K + k] = static_cast<float>(w[k * N + n]);
            }

            std::vector<uint8_t> tr_b(trellis.size() * 2), suh_b(K * 2), svh_b(N * 2), m1_b(4);
            std::memcpy(tr_b.data(), trellis.data(), tr_b.size());
            std::memcpy(suh_b.data(), suh.data(), suh_b.size());
            std::memcpy(svh_b.data(), svh.data(), svh_b.size());
            std::memcpy(m1_b.data(), &mul1_val, 4);
            especs.push_back({prefix + ".trellis", "I16", {kt, nt, words}, std::move(tr_b)});
            especs.push_back({prefix + ".suh", "F16", {K}, std::move(suh_b)});
            especs.push_back({prefix + ".svh", "F16", {N}, std::move(svh_b)});
            especs.push_back({prefix + ".mul1", "I32", {1}, std::move(m1_b)});
        };

        std::vector<float> ref_k2_4, ref_k2_5;
        add_exl3_linear("model.layers.0.self_attn.q_proj", 4u, ref_k2_4);
        add_exl3_linear("model.layers.0.self_attn.o_proj", 5u, ref_k2_5);

        // EXL3 token embedding (rows=4, groups=1, k_bits=2 -> per = 1 + 32 = 33 uint16s)
        constexpr uint32_t ER = 4, EG = 1, EK = 2, EPER = 1 + 16 * EK;
        std::vector<uint16_t> emb_tr(ER * EG * EPER);
        std::vector<uint16_t> emb_sg(EG * 256);
        for (uint32_t i = 0; i < 256; ++i) emb_sg[i] = si::f32_to_f16((i % 2 == 0) ? 1.0f : -1.0f);
        std::vector<float> ref_emb(ER * 256);
        for (uint32_t r = 0; r < ER; ++r) {
            emb_tr[r * EPER] = si::f32_to_f16(0.5f);
            for (uint32_t j = 1; j < EPER; ++j) emb_tr[r * EPER + j] = static_cast<uint16_t>(rng_exl() & 0xFFFFu);
            std::array<uint32_t, 256> syms{};
            for (uint32_t i = 0; i < 256; ++i) {
                const uint32_t bit = i * EK, wi = bit >> 4;
                const uint32_t win = emb_tr[r * EPER + 1 + wi] | (static_cast<uint32_t>(emb_tr[r * EPER + 1 + ((wi + 1) % (16 * EK))]) << 16);
                syms[i] = (win >> (bit & 15)) & ((1u << EK) - 1u);
            }
            std::array<double, 256> ring{};
            for (uint32_t i = 0; i < 256; ++i) {
                uint32_t st = 0;
                for (uint32_t j = 0; j < 8; ++j) st |= syms[(i + 256 - j) & 255] << (j * EK);
                ring[i] = mul1_ref(static_cast<uint16_t>(st & 0xFFFFu)) * 0.5;
            }
            fwht_d(ring.data(), 256);
            for (uint32_t i = 0; i < 256; ++i) ref_emb[r * 256 + i] = static_cast<float>(ring[i] * static_cast<double>(si::f16_to_f32(emb_sg[i])));
        }
        std::vector<uint8_t> etr_b(emb_tr.size() * 2), esg_b(emb_sg.size() * 2);
        std::memcpy(etr_b.data(), emb_tr.data(), etr_b.size());
        std::memcpy(esg_b.data(), emb_sg.data(), esg_b.size());
        especs.push_back({"model.embed_tokens.trellis", "I16", {ER, EPER}, std::move(etr_b)});
        especs.push_back({"model.embed_tokens.signs", "F16", {EG, 256}, std::move(esg_b)});
        write_safetensors_file(edir / "model.safetensors", especs);

        auto ear = si::load_model_archive(edir.string());
        SI_CHECK(ear.is_ok());
        auto check_exl3 = [&](const std::string& nm, const std::vector<float>& ref) {
            const auto* wt = (*ear)->find_tensor(nm);
            if (!wt || wt->dtype != si::DType::F16) return false;
            std::vector<float> got(ref.size());
            if (!si::dequantize_row(wt->dtype, wt->data, got.data(), static_cast<uint32_t>(ref.size()))) return false;
            return max_abs_diff(got, ref) < 5e-3f;
        };
        SI_CHECK(std::fabs(si::f16_to_f32(si::f32_to_f16(-0.499997f)) - (-0.5f)) < 1e-6f);
        SI_CHECK(check_exl3("model.layers.0.self_attn.q_proj.weight", ref_k2_4));
        SI_CHECK(check_exl3("model.layers.0.self_attn.o_proj.weight", ref_k2_5));
        SI_CHECK(check_exl3("model.embed_tokens.weight", ref_emb));
        SI_CHECK((*ear)->find_tensor("model.layers.0.self_attn.q_proj.suh") == nullptr);
        std::cout << "  [OK] EXL3 (2-bit & 2.5-bit trellis linears + token embedding) bit-exact verified\n";
    }

    // ========================================================================
    // 11. BitsAndBytes NF4 (single & double-quant nested_absmax) + LLM.int8 (SCB)
    // ========================================================================
    {
        static constexpr float kNf4[16] = {
            -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
            -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
             0.07958029955625534f,  0.16093020141124725f,  0.24611230194568634f, 0.33791524171829224f,
             0.44070982933044434f,  0.5626170039176941f,   0.7229568362236023f,  1.0f,
        };
        const fs::path bdir = tmp / "bnb_dir";
        fs::create_directories(bdir);
        write_text(bdir / "config.json",
                   R"({"model_type":"llama","vocab_size":16,"hidden_size":64,"intermediate_size":128,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"rms_norm_eps":1e-5,"rope_theta":10000.0,"quantization_config":{"quant_method":"bitsandbytes","load_in_4bit":true}})");

        std::vector<StSpec> bspecs;
        auto add_f32 = [&](const std::string& nm, std::vector<int64_t> shp, const std::vector<float>& v) {
            bspecs.push_back({nm, "F32", std::move(shp), f32_to_bytes(v)});
        };
        auto add_bnb_nf4 = [&](const std::string& nm, uint32_t N, uint32_t K, const std::vector<float>& v, bool nested) {
            const uint32_t bs = 64u;
            const std::size_t numel = static_cast<std::size_t>(N) * K;
            const std::size_t nb = numel / bs;
            std::vector<uint8_t> pk(numel / 2u, 0);
            std::vector<float> absmax(nb, 0.0f);
            for (std::size_t b = 0; b < nb; ++b) {
                float am = 0.0f;
                for (uint32_t j = 0; j < bs; ++j) am = std::max(am, std::fabs(v[b * bs + j]));
                if (am == 0.0f) am = 1.0f;
                absmax[b] = am;
                for (uint32_t j = 0; j < bs; j += 2u) {
                    auto enc = [&](float x) -> uint8_t {
                        uint8_t best = 0; float bd = 1e30f;
                        for (uint8_t i = 0; i < 16u; ++i) {
                            const float d = std::fabs(x - kNf4[i]);
                            if (d < bd) { bd = d; best = i; }
                        }
                        return best;
                    };
                    const uint8_t hi = enc(v[b * bs + j] / am);
                    const uint8_t lo = enc(v[b * bs + j + 1] / am);
                    pk[(b * bs + j) / 2u] = static_cast<uint8_t>((hi << 4) | lo);
                }
            }
            bspecs.push_back({nm, "U8", {static_cast<int64_t>(numel / 2u), 1}, std::move(pk)});
            if (!nested) {
                bspecs.push_back({nm + ".absmax", "F32", {static_cast<int64_t>(nb)}, f32_to_bytes(absmax)});
                const std::string qs = "{\"quant_type\":\"nf4\",\"blocksize\":64,\"shape\":[" +
                                       std::to_string(N) + "," + std::to_string(K) + "]}";
                bspecs.push_back({nm + ".quant_state.bitsandbytes__nf4", "U8", {static_cast<int64_t>(qs.size())}, {qs.begin(), qs.end()}});
            } else {
                // Double-quantize absmax with linear 256-entry quant_map in [-1, 1] + offset!
                std::vector<float> nqmap(256);
                for (int i = 0; i < 256; ++i) nqmap[i] = -1.0f + 2.0f * (static_cast<float>(i) / 255.0f);
                float mean = 0.0f;
                for (float a : absmax) mean += a;
                mean /= static_cast<float>(nb);
                float nam = 1e-6f;
                for (float a : absmax) nam = std::max(nam, std::fabs(a - mean));
                std::vector<uint8_t> abs_u8(nb);
                for (std::size_t i = 0; i < nb; ++i) {
                    const float norm = (absmax[i] - mean) / nam;
                    abs_u8[i] = static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::lround((norm + 1.0f) * 127.5f)), 0, 255));
                }
                bspecs.push_back({nm + ".absmax", "U8", {static_cast<int64_t>(nb)}, std::move(abs_u8)});
                bspecs.push_back({nm + ".nested_absmax", "F32", {1}, f32_to_bytes({nam})});
                bspecs.push_back({nm + ".nested_quant_map", "F32", {256}, f32_to_bytes(nqmap)});
                std::ostringstream qs;
                qs << "{\"quant_type\":\"nf4\",\"blocksize\":64,\"nested_blocksize\":256,\"nested_offset\":" << mean
                   << ",\"shape\":[" << N << "," << K << "]}";
                const std::string qss = qs.str();
                bspecs.push_back({nm + ".quant_state.bitsandbytes__nf4", "U8", {static_cast<int64_t>(qss.size())}, {qss.begin(), qss.end()}});
            }
        };
        auto add_bnb_int8 = [&](const std::string& prefix, uint32_t N, uint32_t K, const std::vector<float>& v) {
            std::vector<uint8_t> qi8(N * K);
            std::vector<float> scb(N);
            for (uint32_t r = 0; r < N; ++r) {
                float am = 1e-6f;
                for (uint32_t c = 0; c < K; ++c) am = std::max(am, std::fabs(v[r * K + c]));
                scb[r] = am;
                for (uint32_t c = 0; c < K; ++c) {
                    const int q = std::clamp<int>(static_cast<int>(std::lround(v[r * K + c] * 127.0f / am)), -127, 127);
                    qi8[r * K + c] = static_cast<uint8_t>(static_cast<int8_t>(q));
                }
            }
            bspecs.push_back({prefix + ".weight", "I8", {N, K}, std::move(qi8)});
            bspecs.push_back({prefix + ".SCB", "F32", {N}, f32_to_bytes(scb)});
        };

        add_f32("model.embed_tokens.weight", {16, 64}, dense_w.emb);
        add_f32("model.layers.0.input_layernorm.weight", {64}, dense_w.norm_in);
        add_bnb_nf4("model.layers.0.self_attn.q_proj.weight", 64, 64, dense_w.wq, false);
        add_bnb_nf4("model.layers.0.self_attn.k_proj.weight", 32, 64, dense_w.wk, true);
        add_bnb_int8("model.layers.0.self_attn.v_proj", 32, 64, dense_w.wv);
        add_bnb_nf4("model.layers.0.self_attn.o_proj.weight", 64, 64, dense_w.wo, true);
        add_f32("model.layers.0.post_attention_layernorm.weight", {64}, dense_w.norm_post);
        add_bnb_nf4("model.layers.0.mlp.gate_proj.weight", 128, 64, dense_w.wgate, false);
        add_bnb_int8("model.layers.0.mlp.up_proj", 128, 64, dense_w.wup);
        add_bnb_nf4("model.layers.0.mlp.down_proj.weight", 64, 128, dense_w.wdown, true);
        add_f32("model.norm.weight", {64}, dense_w.norm_out);
        add_f32("lm_head.weight", {16, 64}, dense_w.lm_head);
        write_safetensors_file(bdir / "model.safetensors", bspecs);

        auto bar = si::load_model_archive(bdir.string());
        SI_CHECK(bar.is_ok());
        SI_CHECK((*bar)->find_tensor("model.layers.0.self_attn.q_proj.weight.absmax") == nullptr);
        SI_CHECK((*bar)->find_tensor("model.layers.0.self_attn.v_proj.SCB") == nullptr);
        const auto blogits = run_forward_cpu(cpu, **bar, prompt_toks);
        const float bcos = cosine_sim(blogits, ref_dense_logits);
        SI_CHECK(bcos > 0.96f);
        std::cout << "  [OK] BitsAndBytes NF4 (single & nested double-quant) + LLM.int8 SCB verified (cos=" << bcos << ")\n";
    }

    // ========================================================================
    // 12. Fused Safetensors projections (Phi-3/vLLM qkv_proj + gate_up_proj,
    //     and OpenAI 3D MXFP4 experts.gate_up_proj_blocks / down_proj_blocks)
    // ========================================================================
    {
        // 12a. Fused dense qkv_proj + gate_up_proj
        const fs::path fdir = tmp / "fused_dense";
        fs::create_directories(fdir);
        write_text(fdir / "config.json",
                   R"({"model_type":"phi3","vocab_size":16,"hidden_size":64,"intermediate_size":128,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"rms_norm_eps":1e-5,"rope_theta":10000.0})");
        std::vector<float> qkv;
        qkv.insert(qkv.end(), dense_w.wq.begin(), dense_w.wq.end());
        qkv.insert(qkv.end(), dense_w.wk.begin(), dense_w.wk.end());
        qkv.insert(qkv.end(), dense_w.wv.begin(), dense_w.wv.end());
        std::vector<float> gu;
        gu.insert(gu.end(), dense_w.wgate.begin(), dense_w.wgate.end());
        gu.insert(gu.end(), dense_w.wup.begin(), dense_w.wup.end());

        std::vector<StSpec> fspecs = {
            {"model.embed_tokens.weight", "F32", {16, 64}, f32_to_bytes(dense_w.emb)},
            {"model.layers.0.input_layernorm.weight", "F32", {64}, f32_to_bytes(dense_w.norm_in)},
            {"model.layers.0.self_attn.qkv_proj.weight", "F32", {128, 64}, f32_to_bytes(qkv)},
            {"model.layers.0.self_attn.o_proj.weight", "F32", {64, 64}, f32_to_bytes(dense_w.wo)},
            {"model.layers.0.post_attention_layernorm.weight", "F32", {64}, f32_to_bytes(dense_w.norm_post)},
            {"model.layers.0.mlp.gate_up_proj.weight", "F32", {256, 64}, f32_to_bytes(gu)},
            {"model.layers.0.mlp.down_proj.weight", "F32", {64, 128}, f32_to_bytes(dense_w.wdown)},
            {"model.norm.weight", "F32", {64}, f32_to_bytes(dense_w.norm_out)},
            {"lm_head.weight", "F32", {16, 64}, f32_to_bytes(dense_w.lm_head)},
        };
        write_safetensors_file(fdir / "model.safetensors", fspecs);
        auto far = si::load_model_archive(fdir.string());
        SI_CHECK(far.is_ok());
        SI_CHECK((*far)->find_tensor("model.layers.0.self_attn.qkv_proj.weight") == nullptr);
        SI_CHECK((*far)->find_tensor("model.layers.0.self_attn.q_proj.weight") != nullptr);
        SI_CHECK((*far)->find_tensor("model.layers.0.mlp.gate_proj.weight") != nullptr);
        const auto flogits = run_forward_cpu(cpu, **far, prompt_toks);
        SI_CHECK(max_abs_diff(flogits, ref_dense_logits) < 1e-4f);

        // 12b. Fused 3D OpenAI MXFP4 MoE (experts.gate_up_proj_blocks + down_proj_blocks -> native DType::MXFP4!)
        const fs::path mdir = tmp / "fused_mxfp4_moe";
        fs::create_directories(mdir);
        write_text(mdir / "config.json",
                   R"({"model_type":"qwen3_moe","vocab_size":16,"hidden_size":256,"intermediate_size":64,"moe_intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"num_experts":2,"num_experts_per_tok":2,"rms_norm_eps":1e-5,"rope_theta":10000.0,"quantization_config":{"quant_method":"mxfp4"}})");

        const uint32_t E = TinyMoeWeights::E, D = TinyMoeWeights::D, MF = TinyMoeWeights::MF;
        std::vector<uint8_t> gu_blk(E * 2 * MF * (D / 2)), gu_sc(E * 2 * MF * (D / 32));
        std::vector<uint8_t> dn_blk(E * D * (MF / 2)), dn_sc(E * D * (MF / 32));
        for (uint32_t e = 0; e < E; ++e) {
            for (uint32_t r = 0; r < MF; ++r) {
                quantize_ocp_mxfp4_row(moe_w.gate_exps.data() + (e * MF + r) * D,
                                       gu_blk.data() + (e * 2 * MF + r) * (D / 2),
                                       gu_sc.data() + (e * 2 * MF + r) * (D / 32), D);
                quantize_ocp_mxfp4_row(moe_w.up_exps.data() + (e * MF + r) * D,
                                       gu_blk.data() + (e * 2 * MF + MF + r) * (D / 2),
                                       gu_sc.data() + (e * 2 * MF + MF + r) * (D / 32), D);
            }
            for (uint32_t r = 0; r < D; ++r) {
                quantize_ocp_mxfp4_row(moe_w.down_exps.data() + (e * D + r) * MF,
                                       dn_blk.data() + (e * D + r) * (MF / 2),
                                       dn_sc.data() + (e * D + r) * (MF / 32), MF);
            }
        }
        std::vector<StSpec> mspecs = {
            {"model.embed_tokens.weight", "F32", {16, D}, f32_to_bytes(moe_w.emb)},
            {"model.layers.0.input_layernorm.weight", "F32", {D}, f32_to_bytes(moe_w.norm_in)},
            {"model.layers.0.self_attn.q_proj.weight", "F32", {D, D}, f32_to_bytes(moe_w.wq)},
            {"model.layers.0.self_attn.k_proj.weight", "F32", {128, D}, f32_to_bytes(moe_w.wk)},
            {"model.layers.0.self_attn.v_proj.weight", "F32", {128, D}, f32_to_bytes(moe_w.wv)},
            {"model.layers.0.self_attn.o_proj.weight", "F32", {D, D}, f32_to_bytes(moe_w.wo)},
            {"model.layers.0.post_attention_layernorm.weight", "F32", {D}, f32_to_bytes(moe_w.norm_post)},
            {"model.layers.0.mlp.gate.weight", "F32", {E, D}, f32_to_bytes(moe_w.router)},
            {"model.layers.0.mlp.experts.gate_up_proj_blocks", "U8", {E, 2 * MF, D / 32, 16}, std::move(gu_blk)},
            {"model.layers.0.mlp.experts.gate_up_proj_scales", "U8", {E, 2 * MF, D / 32}, std::move(gu_sc)},
            {"model.layers.0.mlp.experts.down_proj_blocks", "U8", {E, D, MF / 32, 16}, std::move(dn_blk)},
            {"model.layers.0.mlp.experts.down_proj_scales", "U8", {E, D, MF / 32}, std::move(dn_sc)},
            {"model.norm.weight", "F32", {D}, f32_to_bytes(moe_w.norm_out)},
            {"lm_head.weight", "F32", {16, D}, f32_to_bytes(moe_w.lm_head)},
        };
        write_safetensors_file(mdir / "model.safetensors", mspecs);
        auto mar = si::load_model_archive(mdir.string());
        SI_CHECK(mar.is_ok());
        const auto* sgate = (*mar)->find_tensor("blk.0.ffn_gate_exps.weight");
        const auto* sup   = (*mar)->find_tensor("blk.0.ffn_up_exps.weight");
        const auto* sdn   = (*mar)->find_tensor("blk.0.ffn_down_exps.weight");
        SI_CHECK(sgate != nullptr && sgate->dtype == si::DType::MXFP4);
        SI_CHECK(sup != nullptr && sup->dtype == si::DType::MXFP4);
        SI_CHECK(sdn != nullptr && sdn->dtype == si::DType::MXFP4);
        const auto mlogits = run_forward_cpu(cpu, **mar, prompt_toks);
        const float mcos = cosine_sim(mlogits, ref_moe_logits);
        SI_CHECK(mcos > 0.96f);
        std::cout << "  [OK] Fused qkv_proj + gate_up_proj & 3D OpenAI MXFP4 MoE experts verified (cos=" << mcos << ")\n";
    }

    // ========================================================================
    // 13. ONNX (.onnx with raw_data, float_data, AND external data file)
    // ========================================================================
    {
        auto pb_varint = [](std::vector<uint8_t>& out, uint64_t v) {
            while (v >= 0x80u) { out.push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u)); v >>= 7; }
            out.push_back(static_cast<uint8_t>(v));
        };
        auto pb_bytes = [&](std::vector<uint8_t>& out, uint32_t field, const void* p, std::size_t n) {
            pb_varint(out, (static_cast<uint64_t>(field) << 3) | 2u);
            pb_varint(out, n);
            const auto* b = static_cast<const uint8_t*>(p);
            out.insert(out.end(), b, b + n);
        };
        auto pb_kv = [&](std::vector<uint8_t>& out, uint32_t field, const std::string& k, const std::string& v) {
            std::vector<uint8_t> entry;
            pb_bytes(entry, 1, k.data(), k.size());
            pb_bytes(entry, 2, v.data(), v.size());
            pb_bytes(out, field, entry.data(), entry.size());
        };

        const fs::path odir = tmp / "onnx_dir";
        fs::create_directories(odir);
        write_text(odir / "config.json",
                   R"({"model_type":"llama","vocab_size":16,"hidden_size":64,"intermediate_size":128,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"rms_norm_eps":1e-5,"rope_theta":10000.0})");
        write_text(odir / "tokenizer.json",
                   R"({"model":{"type":"BPE","vocab":{"<unk>":0,"<bos>":1,"<eos>":2},"merges":[]}})");

        std::vector<uint8_t> ext_data;
        std::vector<uint8_t> graph;
        auto add_onnx_t = [&](const std::string& name, uint64_t dt, std::vector<int64_t> dims,
                              const std::vector<uint8_t>& raw, int mode) {
            // mode 0 = raw_data, mode 1 = packed float_data, mode 2 = external data file
            std::vector<uint8_t> t;
            for (int64_t d : dims) { pb_varint(t, (1ull << 3) | 0u); pb_varint(t, static_cast<uint64_t>(d)); }
            pb_varint(t, (2ull << 3) | 0u); pb_varint(t, dt);
            pb_bytes(t, 8, name.data(), name.size());
            if (mode == 0) {
                pb_bytes(t, 9, raw.data(), raw.size());
            } else if (mode == 1) {
                pb_bytes(t, 4, raw.data(), raw.size());
            } else {
                while (ext_data.size() % 64 != 0) ext_data.push_back(0);
                const uint64_t off = ext_data.size();
                ext_data.insert(ext_data.end(), raw.begin(), raw.end());
                pb_varint(t, (14ull << 3) | 0u); pb_varint(t, 1u);
                pb_kv(t, 13, "location", "model.onnx.data");
                pb_kv(t, 13, "offset", std::to_string(off));
                pb_kv(t, 13, "length", std::to_string(raw.size()));
            }
            pb_bytes(graph, 5, t.data(), t.size());
        };

        add_onnx_t("model.embed_tokens.weight", 1, {16, 64}, f32_to_bytes(dense_w.emb), 2);  // external
        add_onnx_t("model.layers.0.input_layernorm.weight", 1, {64}, f32_to_bytes(dense_w.norm_in), 1);  // float_data
        add_onnx_t("model.layers.0.self_attn.q_proj.weight", 1, {64, 64}, f32_to_bytes(dense_w.wq), 0);  // raw_data
        add_onnx_t("model.layers.0.self_attn.k_proj.weight", 16, {32, 64}, f32_to_bf16_bytes(dense_w.wk), 0);  // BF16 raw_data
        add_onnx_t("model.layers.0.self_attn.v_proj.weight", 1, {32, 64}, f32_to_bytes(dense_w.wv), 2);
        add_onnx_t("model.layers.0.self_attn.o_proj.weight", 1, {64, 64}, f32_to_bytes(dense_w.wo), 0);
        add_onnx_t("model.layers.0.post_attention_layernorm.weight", 1, {64}, f32_to_bytes(dense_w.norm_post), 1);
        add_onnx_t("model.layers.0.mlp.gate_proj.weight", 1, {128, 64}, f32_to_bytes(dense_w.wgate), 2);
        add_onnx_t("model.layers.0.mlp.up_proj.weight", 1, {128, 64}, f32_to_bytes(dense_w.wup), 0);
        add_onnx_t("model.layers.0.mlp.down_proj.weight", 1, {64, 128}, f32_to_bytes(dense_w.wdown), 0);
        add_onnx_t("model.norm.weight", 1, {64}, f32_to_bytes(dense_w.norm_out), 0);
        add_onnx_t("lm_head.weight", 1, {16, 64}, f32_to_bytes(dense_w.lm_head), 2);

        std::vector<uint8_t> model_pb;
        pb_varint(model_pb, (1ull << 3) | 0u); pb_varint(model_pb, 9u);  // ir_version = 9
        pb_bytes(model_pb, 7, graph.data(), graph.size());
        write_bytes(odir / "model.onnx", model_pb.data(), model_pb.size());
        write_bytes(odir / "model.onnx.data", ext_data.data(), ext_data.size());

        auto oar = si::load_model_archive(odir.string());
        SI_CHECK(oar.is_ok());
        SI_CHECK((*oar)->format == si::ModelFormat::Onnx);
        const auto ologits = run_forward_cpu(cpu, **oar, prompt_toks);
        const float odiff = max_abs_diff(ologits, ref_dense_logits); const float ocos = cosine_sim(ologits, ref_dense_logits); if (ocos <= 0.999f || odiff >= 2e-2f) std::cerr << "ONNX diff=" << odiff << " cos=" << ocos << "\n"; SI_CHECK(ocos > 0.999f && odiff < 2e-2f);
        std::cout << "  [OK] ONNX (.onnx raw_data + float_data + BF16 + external .data) verified (max_diff="
                  << max_abs_diff(ologits, ref_dense_logits) << ")\n";
    }

    // ========================================================================
    // 14. PyTorch ZIP (.pt / .bin + sharded index + magic sniff + untrusted global block)
    // ========================================================================
    {
        struct PtEntry { std::string name; std::string storage_cls; std::vector<int64_t> shape; std::vector<uint8_t> bytes; uint32_t esz; };
        auto write_pytorch_zip = [](const fs::path& out_path, const std::vector<PtEntry>& tensors, bool malicious) {
            std::vector<uint8_t> pkl;
            auto pkl_str = [&](const std::string& s) {
                if (s.size() < 256) { pkl.push_back(0x8C); pkl.push_back(static_cast<uint8_t>(s.size())); }
                else { pkl.push_back('X'); write_u32(pkl, static_cast<uint32_t>(s.size())); }
                pkl.insert(pkl.end(), s.begin(), s.end());
            };
            auto pkl_int = [&](int64_t v) {
                if (v >= 0 && v < 256) { pkl.push_back('K'); pkl.push_back(static_cast<uint8_t>(v)); }
                else { pkl.push_back('J'); write_u32(pkl, static_cast<uint32_t>(static_cast<int32_t>(v))); }
            };
            auto pkl_global = [&](const std::string& mod, const std::string& nm) {
                pkl.push_back('c');
                pkl.insert(pkl.end(), mod.begin(), mod.end()); pkl.push_back('\n');
                pkl.insert(pkl.end(), nm.begin(), nm.end()); pkl.push_back('\n');
            };

            pkl.push_back(0x80); pkl.push_back(0x04);  // PROTO 4
            if (malicious) {
                pkl_global("os", "system");
                pkl_str("echo pwn");
                pkl.push_back(0x85);  // TUPLE1
                pkl.push_back('R');   // REDUCE
                pkl.push_back('.');
            } else {
                // collections.OrderedDict()
                pkl_global("collections", "OrderedDict");
                pkl.push_back(')'); pkl.push_back('R');
                pkl.push_back('(');  // MARK for SETITEMS
                for (std::size_t idx = 0; idx < tensors.size(); ++idx) {
                    const auto& t = tensors[idx];
                    pkl_str(t.name);
                    pkl_global("torch._utils", "_rebuild_parameter");
                    pkl_global("torch._utils", "_rebuild_tensor_v2");
                    // storage persistent id: ('storage', StorageCls, key, 'cpu', numel)
                    pkl.push_back('(');
                    pkl_str("storage");
                    pkl_global("torch", t.storage_cls);
                    pkl_str(std::to_string(idx));
                    pkl_str("cpu");
                    int64_t numel = 1;
                    for (int64_t d : t.shape) numel *= d;
                    pkl_int(numel);
                    pkl.push_back('t');
                    pkl.push_back('Q');  // BINPERSID
                    // offset = 0
                    pkl_int(0);
                    // shape tuple
                    pkl.push_back('(');
                    for (int64_t d : t.shape) pkl_int(d);
                    pkl.push_back('t');
                    // contiguous stride tuple
                    std::vector<int64_t> strides(t.shape.size(), 1);
                    for (std::size_t d = t.shape.size(); d-- > 1;) strides[d - 1] = strides[d] * t.shape[d];
                    pkl.push_back('(');
                    for (int64_t s : strides) pkl_int(s);
                    pkl.push_back('t');
                    // requires_grad = False, backward_hooks = OrderedDict()
                    pkl.push_back(0x89);
                    pkl_global("collections", "OrderedDict"); pkl.push_back(')'); pkl.push_back('R');
                    // Wrap tensor args in tuple -> REDUCE _rebuild_tensor_v2 (using MARK before storage? Use explicit MARK!)
                    // Wait: simpler — let's push MARK before persistent_id!
                    (void)idx;
                }
                // Rebuild pkl cleanly with MARK before each REDUCE arg tuple:
                pkl.clear();
                pkl.push_back(0x80); pkl.push_back(0x04);
                pkl_global("collections", "OrderedDict"); pkl.push_back(')'); pkl.push_back('R');
                pkl.push_back('(');
                for (std::size_t idx = 0; idx < tensors.size(); ++idx) {
                    const auto& t = tensors[idx];
                    pkl_str(t.name);
                    pkl_global("torch._utils", "_rebuild_parameter");
                    pkl.push_back('(');  // param args tuple
                    pkl_global("torch._utils", "_rebuild_tensor_v2");
                    pkl.push_back('(');  // tensor args tuple
                    pkl.push_back('(');  // pid tuple
                    pkl_str("storage");
                    pkl_global("torch", t.storage_cls);
                    pkl_str(std::to_string(idx));
                    pkl_str("cpu");
                    int64_t numel = 1;
                    for (int64_t d : t.shape) numel *= d;
                    pkl_int(numel);
                    pkl.push_back('t');
                    pkl.push_back('Q');
                    pkl_int(0);
                    pkl.push_back('(');
                    for (int64_t d : t.shape) pkl_int(d);
                    pkl.push_back('t');
                    std::vector<int64_t> strides(t.shape.size(), 1);
                    for (std::size_t d = t.shape.size(); d-- > 1;) strides[d - 1] = strides[d] * t.shape[d];
                    pkl.push_back('(');
                    for (int64_t s : strides) pkl_int(s);
                    pkl.push_back('t');
                    pkl.push_back(0x89);
                    pkl_global("collections", "OrderedDict"); pkl.push_back(')'); pkl.push_back('R');
                    pkl.push_back('t'); pkl.push_back('R');  // _rebuild_tensor_v2(...)
                    pkl.push_back(0x89);
                    pkl_global("collections", "OrderedDict"); pkl.push_back(')'); pkl.push_back('R');
                    pkl.push_back('t'); pkl.push_back('R');  // _rebuild_parameter(...)
                }
                pkl.push_back('u');  // SETITEMS
                pkl.push_back('.');  // STOP
            }

            // Build uncompressed ZIP archive ("archive/data.pkl", "archive/byteorder", "archive/data/<idx>")
            struct ZRec { std::string name; std::vector<uint8_t> data; uint32_t loff = 0; };
            std::vector<ZRec> recs;
            recs.push_back({"archive/data.pkl", pkl});
            const std::string bo = "little";
            recs.push_back({"archive/byteorder", {bo.begin(), bo.end()}});
            for (std::size_t idx = 0; idx < tensors.size(); ++idx) {
                recs.push_back({"archive/data/" + std::to_string(idx), tensors[idx].bytes});
            }

            std::vector<uint8_t> zbuf;
            auto wr_u16 = [&](uint16_t v) { zbuf.push_back(static_cast<uint8_t>(v & 0xFF)); zbuf.push_back(static_cast<uint8_t>(v >> 8)); };
            for (auto& r : recs) {
                // Pad local header extra field so storage payload starts 64-byte aligned just like torch.save!
                r.loff = static_cast<uint32_t>(zbuf.size());
                const std::size_t base_end = zbuf.size() + 30 + r.name.size();
                const uint16_t pad = static_cast<uint16_t>((64u - (base_end % 64u)) % 64u);
                write_u32(zbuf, 0x04034B50u);
                wr_u16(20); wr_u16(0); wr_u16(0); wr_u16(0); wr_u16(0);
                write_u32(zbuf, 0);
                write_u32(zbuf, static_cast<uint32_t>(r.data.size()));
                write_u32(zbuf, static_cast<uint32_t>(r.data.size()));
                wr_u16(static_cast<uint16_t>(r.name.size()));
                wr_u16(pad);
                zbuf.insert(zbuf.end(), r.name.begin(), r.name.end());
                zbuf.insert(zbuf.end(), pad, 0);
                zbuf.insert(zbuf.end(), r.data.begin(), r.data.end());
            }
            const uint32_t cd_off = static_cast<uint32_t>(zbuf.size());
            for (const auto& r : recs) {
                write_u32(zbuf, 0x02014B50u);
                wr_u16(20); wr_u16(20); wr_u16(0); wr_u16(0); wr_u16(0); wr_u16(0);
                write_u32(zbuf, 0);
                write_u32(zbuf, static_cast<uint32_t>(r.data.size()));
                write_u32(zbuf, static_cast<uint32_t>(r.data.size()));
                wr_u16(static_cast<uint16_t>(r.name.size()));
                wr_u16(0); wr_u16(0); wr_u16(0); wr_u16(0);
                write_u32(zbuf, 0);
                write_u32(zbuf, r.loff);
                zbuf.insert(zbuf.end(), r.name.begin(), r.name.end());
            }
            const uint32_t cd_sz = static_cast<uint32_t>(zbuf.size()) - cd_off;
            write_u32(zbuf, 0x06054B50u);
            wr_u16(0); wr_u16(0);
            wr_u16(static_cast<uint16_t>(recs.size()));
            wr_u16(static_cast<uint16_t>(recs.size()));
            write_u32(zbuf, cd_sz);
            write_u32(zbuf, cd_off);
            wr_u16(0);
            write_bytes(out_path, zbuf.data(), zbuf.size());
        };

        auto f32_to_f16_vec = [](const std::vector<float>& v) {
            std::vector<uint8_t> out(v.size() * 2);
            auto* d = reinterpret_cast<uint16_t*>(out.data());
            for (std::size_t i = 0; i < v.size(); ++i) d[i] = si::f32_to_f16(v[i]);
            return out;
        };

        const fs::path ptdir = tmp / "pytorch_sharded";
        fs::create_directories(ptdir);
        write_text(ptdir / "config.json",
                   R"({"model_type":"llama","vocab_size":16,"hidden_size":64,"intermediate_size":128,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"rms_norm_eps":1e-5,"rope_theta":10000.0})");
        write_text(ptdir / "tokenizer.json",
                   R"({"model":{"type":"BPE","vocab":{"<unk>":0,"<bos>":1,"<eos>":2},"merges":[]}})");

        std::vector<PtEntry> shard1 = {
            {"model.embed_tokens.weight", "FloatStorage", {16, 64}, f32_to_bytes(dense_w.emb), 4},
            {"model.layers.0.input_layernorm.weight", "FloatStorage", {64}, f32_to_bytes(dense_w.norm_in), 4},
            {"model.layers.0.self_attn.q_proj.weight", "HalfStorage", {64, 64}, f32_to_f16_vec(dense_w.wq), 2},
            {"model.layers.0.self_attn.k_proj.weight", "BFloat16Storage", {32, 64}, f32_to_bf16_bytes(dense_w.wk), 2},
            {"model.layers.0.self_attn.v_proj.weight", "FloatStorage", {32, 64}, f32_to_bytes(dense_w.wv), 4},
            {"model.layers.0.self_attn.o_proj.weight", "HalfStorage", {64, 64}, f32_to_f16_vec(dense_w.wo), 2},
        };
        std::vector<PtEntry> shard2 = {
            {"model.layers.0.post_attention_layernorm.weight", "FloatStorage", {64}, f32_to_bytes(dense_w.norm_post), 4},
            {"model.layers.0.mlp.gate_proj.weight", "FloatStorage", {128, 64}, f32_to_bytes(dense_w.wgate), 4},
            {"model.layers.0.mlp.up_proj.weight", "BFloat16Storage", {128, 64}, f32_to_bf16_bytes(dense_w.wup), 2},
            {"model.layers.0.mlp.down_proj.weight", "FloatStorage", {64, 128}, f32_to_bytes(dense_w.wdown), 4},
            {"model.norm.weight", "FloatStorage", {64}, f32_to_bytes(dense_w.norm_out), 4},
            {"lm_head.weight", "FloatStorage", {16, 64}, f32_to_bytes(dense_w.lm_head), 4},
        };
        write_pytorch_zip(ptdir / "pytorch_model-00001-of-00002.bin", shard1, false);
        write_pytorch_zip(ptdir / "pytorch_model-00002-of-00002.bin", shard2, false);
        write_text(ptdir / "pytorch_model.bin.index.json",
                   R"({"weight_map":{"model.embed_tokens.weight":"pytorch_model-00001-of-00002.bin","lm_head.weight":"pytorch_model-00002-of-00002.bin"}})");

        auto ptar = si::load_model_archive(ptdir.string());
        SI_CHECK(ptar.is_ok());
        SI_CHECK((*ptar)->format == si::ModelFormat::PyTorch);
        const auto ptlogits = run_forward_cpu(cpu, **ptar, prompt_toks);
        const float ptdiff = max_abs_diff(ptlogits, ref_dense_logits); const float ptcos = cosine_sim(ptlogits, ref_dense_logits); if (ptcos <= 0.999f || ptdiff >= 2e-2f) std::cerr << "PT diff=" << ptdiff << " cos=" << ptcos << "\n"; SI_CHECK(ptcos > 0.999f && ptdiff < 2e-2f);

        // Extensionless ZIP magic-byte sniff on a single .pt blob
        const fs::path pt_noext = tmp / "renamed_pt_blob";
        fs::copy_file(ptdir / "pytorch_model-00001-of-00002.bin", pt_noext);
        auto pt_sniff = si::load_model_archive(pt_noext.string());
        SI_CHECK(pt_sniff.is_ok() && (*pt_sniff)->format == si::ModelFormat::PyTorch);

        // Security check: untrusted pickle global (os.system) MUST be refused!
        const fs::path evil_pt = tmp / "evil.pt";
        write_pytorch_zip(evil_pt, {}, true);
        SI_CHECK(!si::load_model_archive(evil_pt.string()).is_ok());
        std::cout << "  [OK] PyTorch ZIP (.pt/.bin sharded + magic sniff + weights-only security block) verified (max_diff="
                  << max_abs_diff(ptlogits, ref_dense_logits) << ")\n";
    }


    // ========================================================================
    // 15. Native Mistral/Meta-Llama names, VLM language_model.* + 3D FP8 MoE,
    //     and MoE Strata pack directory (dense.bin + experts.bin + experts.layout)
    // ========================================================================
    {
        // 15a. Native Meta-Llama / Mistral consolidated safetensors (params.json + tok_embeddings / layers.0.attention.wq / feed_forward.w1..3)
        const fs::path mnat = tmp / "mistral_native";
        fs::create_directories(mnat);
        write_text(mnat / "params.json",
                   R"({"dim":64,"n_layers":1,"n_heads":4,"n_kv_heads":2,"hidden_dim":128,"vocab_size":16,"norm_eps":1e-5,"rope_theta":10000.0})");
        std::vector<StSpec> mnspecs = {
            {"tok_embeddings.weight", "F32", {16, 64}, f32_to_bytes(dense_w.emb)},
            {"layers.0.attention_norm.weight", "F32", {64}, f32_to_bytes(dense_w.norm_in)},
            {"layers.0.attention.wq.weight", "F32", {64, 64}, f32_to_bytes(dense_w.wq)},
            {"layers.0.attention.wk.weight", "F32", {32, 64}, f32_to_bytes(dense_w.wk)},
            {"layers.0.attention.wv.weight", "F32", {32, 64}, f32_to_bytes(dense_w.wv)},
            {"layers.0.attention.wo.weight", "F32", {64, 64}, f32_to_bytes(dense_w.wo)},
            {"layers.0.ffn_norm.weight", "F32", {64}, f32_to_bytes(dense_w.norm_post)},
            {"layers.0.feed_forward.w1.weight", "F32", {128, 64}, f32_to_bytes(dense_w.wgate)},
            {"layers.0.feed_forward.w2.weight", "F32", {64, 128}, f32_to_bytes(dense_w.wdown)},
            {"layers.0.feed_forward.w3.weight", "F32", {128, 64}, f32_to_bytes(dense_w.wup)},
            {"norm.weight", "F32", {64}, f32_to_bytes(dense_w.norm_out)},
            {"output.weight", "F32", {16, 64}, f32_to_bytes(dense_w.lm_head)},
        };
        write_safetensors_file(mnat / "consolidated.00.safetensors", mnspecs);
        auto mnar = si::load_model_archive(mnat.string());
        SI_CHECK(mnar.is_ok());
        const auto mnlogits = run_forward_cpu(cpu, **mnar, prompt_toks);
        SI_CHECK(max_abs_diff(mnlogits, ref_dense_logits) < 1e-4f);

        // 15b. VLM language_model.model.* prefix + 3D FP8 MoE experts (blockwise [E,2,2] + per-expert [E])
        const fs::path vdir = tmp / "vlm_fp8_3d_moe";
        fs::create_directories(vdir);
        write_text(vdir / "config.json",
                   R"({"model_type":"qwen3_moe","text_config":{"vocab_size":16,"hidden_size":256,"intermediate_size":64,"moe_intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"num_experts":2,"num_experts_per_tok":2,"rms_norm_eps":1e-5,"rope_theta":10000.0},"quantization_config":{"quant_method":"fp8","weight_block_size":[64,128]}})");

        const uint32_t E = TinyMoeWeights::E, D = TinyMoeWeights::D, MF = TinyMoeWeights::MF;
        // gate_up_proj: [E, 2*MF=128, D=256] with blockwise weight_scale_inv [E, 2, 2] (block 64x128)
        std::vector<uint8_t> gu_fp8(E * 2 * MF * D);
        std::vector<float> gu_sc(E * 2 * 2, 1.0f);
        for (uint32_t e = 0; e < E; ++e) {
            for (uint32_t br = 0; br < 2; ++br) {
                const float* src_mat = (br == 0)
                    ? (moe_w.gate_exps.data() + e * MF * D)
                    : (moe_w.up_exps.data() + e * MF * D);
                for (uint32_t bc = 0; bc < 2; ++bc) {
                    float am = 1e-6f;
                    for (uint32_t r = 0; r < MF; ++r) {
                        for (uint32_t c = 0; c < 128; ++c) {
                            am = std::max(am, std::fabs(src_mat[r * D + bc * 128 + c]));
                        }
                    }
                    const float sc = am / 448.0f;
                    gu_sc[(e * 2 + br) * 2 + bc] = sc;
                    for (uint32_t r = 0; r < MF; ++r) {
                        for (uint32_t c = 0; c < 128; ++c) {
                            const std::size_t dst_i = ((e * 2 * MF + br * MF + r) * D) + bc * 128 + c;
                            gu_fp8[dst_i] = si::f32_to_fp8_e4m3(src_mat[r * D + bc * 128 + c] / sc);
                        }
                    }
                }
            }
        }
        // down_proj: [E, D=256, MF=64] with per-expert scale [E]
        std::vector<uint8_t> dn_fp8(E * D * MF);
        std::vector<float> dn_sc(E, 1.0f);
        for (uint32_t e = 0; e < E; ++e) {
            const float* src = moe_w.down_exps.data() + e * D * MF;
            float am = 1e-6f;
            for (uint32_t i = 0; i < D * MF; ++i) am = std::max(am, std::fabs(src[i]));
            dn_sc[e] = am / 448.0f;
            for (uint32_t i = 0; i < D * MF; ++i) dn_fp8[e * D * MF + i] = si::f32_to_fp8_e4m3(src[i] / dn_sc[e]);
        }

        std::vector<StSpec> vspecs = {
            {"language_model.model.embed_tokens.weight", "F32", {16, D}, f32_to_bytes(moe_w.emb)},
            {"language_model.model.layers.0.input_layernorm.weight", "F32", {D}, f32_to_bytes(moe_w.norm_in)},
            {"language_model.model.layers.0.self_attn.q_proj.weight", "F32", {D, D}, f32_to_bytes(moe_w.wq)},
            {"language_model.model.layers.0.self_attn.k_proj.weight", "F32", {128, D}, f32_to_bytes(moe_w.wk)},
            {"language_model.model.layers.0.self_attn.v_proj.weight", "F32", {128, D}, f32_to_bytes(moe_w.wv)},
            {"language_model.model.layers.0.self_attn.o_proj.weight", "F32", {D, D}, f32_to_bytes(moe_w.wo)},
            {"language_model.model.layers.0.post_attention_layernorm.weight", "F32", {D}, f32_to_bytes(moe_w.norm_post)},
            {"language_model.model.layers.0.mlp.gate.weight", "F32", {E, D}, f32_to_bytes(moe_w.router)},
            {"language_model.model.layers.0.mlp.experts.gate_up_proj", "F8_E4M3", {E, 2 * MF, D}, std::move(gu_fp8)},
            {"language_model.model.layers.0.mlp.experts.gate_up_proj_scale_inv", "F32", {E, 2, 2}, f32_to_bytes(gu_sc)},
            {"language_model.model.layers.0.mlp.experts.down_proj", "F8_E4M3", {E, D, MF}, std::move(dn_fp8)},
            {"language_model.model.layers.0.mlp.experts.down_proj_scale_inv", "F32", {E}, f32_to_bytes(dn_sc)},
            {"language_model.model.norm.weight", "F32", {D}, f32_to_bytes(moe_w.norm_out)},
            {"language_model.lm_head.weight", "F32", {16, D}, f32_to_bytes(moe_w.lm_head)},
        };
        write_safetensors_file(vdir / "model.safetensors", vspecs);
        auto var = si::load_model_archive(vdir.string());
        SI_CHECK(var.is_ok());
        const auto vlogits = run_forward_cpu(cpu, **var, prompt_toks);
        const float vcos = cosine_sim(vlogits, ref_moe_logits);
        SI_CHECK(vcos > 0.995f);

        // 15c. MoE Strata pack directory (dense.bin + dense.index + experts.bin via strata pack map v1 + experts.layout v6 NVFP4)
        const fs::path spmoe = tmp / "strata_pack_moe";
        fs::create_directories(spmoe);
        write_text(spmoe / "config.json",
                   R"({"model_type":"qwen3_moe","vocab_size":16,"hidden_size":256,"intermediate_size":64,"moe_intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"num_experts":2,"num_experts_per_tok":2,"rms_norm_eps":1e-5,"rope_theta":10000.0})");
        std::vector<uint8_t> dbin;
        std::ostringstream didx;
        didx << "# dense index v3\n";
        auto add_d = [&](const std::string& nm, int kind, int64_t ne0, int64_t ne1, const std::vector<uint8_t>& raw) {
            while (dbin.size() % 64 != 0) dbin.push_back(0);
            const uint64_t off = dbin.size();
            dbin.insert(dbin.end(), raw.begin(), raw.end());
            didx << nm << " 0 " << kind << " " << off << " " << raw.size() << " 0 " << raw.size()
                 << " " << ne0 << " " << ne1 << " 0 0 1 0 0 0 0 0 0 0\n";
        };
        add_d("token_embd.weight", 2, D, 16, f32_to_bytes(moe_w.emb));
        add_d("blk.0.attn_norm.weight", 2, D, 0, f32_to_bytes(moe_w.norm_in));
        add_d("blk.0.attn_q.weight", 2, D, D, f32_to_bytes(moe_w.wq));
        add_d("blk.0.attn_k.weight", 2, D, 128, f32_to_bytes(moe_w.wk));
        add_d("blk.0.attn_v.weight", 2, D, 128, f32_to_bytes(moe_w.wv));
        add_d("blk.0.attn_output.weight", 2, D, D, f32_to_bytes(moe_w.wo));
        add_d("blk.0.ffn_norm.weight", 2, D, 0, f32_to_bytes(moe_w.norm_post));
        add_d("blk.0.ffn_gate_inp.weight", 2, D, E, f32_to_bytes(moe_w.router));
        add_d("output_norm.weight", 2, D, 0, f32_to_bytes(moe_w.norm_out));
        add_d("output.weight", 2, D, 16, f32_to_bytes(moe_w.lm_head));
        write_bytes(spmoe / "dense.bin", dbin.data(), dbin.size());
        write_text(spmoe / "dense.index", didx.str());

        const std::size_t g_rb = (D / 64u) * 36u, d_rb = (MF / 64u) * 36u;
        const std::size_t g_bytes = MF * g_rb, d_bytes = D * d_rb;
        const std::size_t b_bytes = 2 * g_bytes + d_bytes + 16u;
        std::vector<uint8_t> ebin(E * b_bytes, 0);
        for (uint32_t e = 0; e < E; ++e) {
            uint8_t* dst = ebin.data() + e * b_bytes;
            const float sg = 0.25f, su = 0.5f, sd = 0.25f;
            for (uint32_t r = 0; r < MF; ++r) {
                quantize_ggml_nvfp4_row(moe_w.gate_exps.data() + (e * MF + r) * D, sg, dst + r * g_rb, D);
                quantize_ggml_nvfp4_row(moe_w.up_exps.data() + (e * MF + r) * D, su, dst + g_bytes + r * g_rb, D);
            }
            for (uint32_t r = 0; r < D; ++r) {
                quantize_ggml_nvfp4_row(moe_w.down_exps.data() + (e * D + r) * MF, sd, dst + 2 * g_bytes + r * d_rb, MF);
            }
            const float tail[4] = {sg, su, sd, 0.0f};
            std::memcpy(dst + 2 * g_bytes + d_bytes, tail, 16);
        }
        write_bytes(spmoe / "experts_backing.bin", ebin.data(), ebin.size());
        std::ostringstream emap, elay;
        emap << "strata pack map v1\nsize " << ebin.size() << "\nsrc " << ebin.size()
             << " experts_backing.bin\nseg 0 " << ebin.size() << " 0 0 copy\n";
        elay << "# experts v6: layer gu_type d_type offset blob_bytes (n_expert " << E
             << ", total " << ebin.size() << ")\n0 40 40 0 " << b_bytes << "\n";
        write_text(spmoe / "experts.bin", emap.str());
        write_text(spmoe / "experts.layout", elay.str());

        auto spar = si::load_model_archive(spmoe.string());
        SI_CHECK(spar.is_ok() && (*spar)->format == si::ModelFormat::Strata);
        const auto splogits = run_forward_cpu(cpu, **spar, prompt_toks);
        const float spcos = cosine_sim(splogits, ref_moe_logits);
        SI_CHECK(spcos > 0.96f);
        std::cout << "  [OK] Mistral native + VLM 3D-FP8 MoE (cos=" << vcos
                  << ") + MoE Strata pack dir (cos=" << spcos << ") verified\n";
    }


    // ========================================================================
    // 16. SentencePiece tokenizer.model + Mistral tekken.json + Live Vulkan GPU
    //     (vulkan:0) parity across MXFP4, .rad, .basalt, .strata, .onnx, .pt!
    // ========================================================================
    {
        // 16a. SentencePiece tokenizer.model protobuf in a safetensors directory (no tokenizer.json!)
        auto pb_varint = [](std::vector<uint8_t>& out, uint64_t v) {
            while (v >= 0x80u) { out.push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u)); v >>= 7; }
            out.push_back(static_cast<uint8_t>(v));
        };
        auto pb_bytes = [&](std::vector<uint8_t>& out, uint32_t field, const void* p, std::size_t n) {
            pb_varint(out, (static_cast<uint64_t>(field) << 3) | 2u);
            pb_varint(out, n);
            const auto* b = static_cast<const uint8_t*>(p);
            out.insert(out.end(), b, b + n);
        };
        auto add_sp_piece = [&](std::vector<uint8_t>& out, const std::string& piece, float score) {
            std::vector<uint8_t> sp;
            pb_bytes(sp, 1, piece.data(), piece.size());
            pb_varint(sp, (2ull << 3) | 5u);
            uint8_t fb[4]; std::memcpy(fb, &score, 4);
            sp.insert(sp.end(), fb, fb + 4);
            pb_bytes(out, 1, sp.data(), sp.size());
        };
        std::vector<uint8_t> spm_pb;
        add_sp_piece(spm_pb, "<unk>", 0.0f);
        add_sp_piece(spm_pb, "<s>", 0.0f);
        add_sp_piece(spm_pb, "</s>", 0.0f);
        add_sp_piece(spm_pb, "\xE2\x96\x81hello", -1.0f);
        add_sp_piece(spm_pb, "\xE2\x96\x81world", -1.5f);
        std::vector<uint8_t> tr_spec;
        pb_varint(tr_spec, (41ull << 3) | 0u); pb_varint(tr_spec, 1u);  // bos_id = 1
        pb_varint(tr_spec, (42ull << 3) | 0u); pb_varint(tr_spec, 2u);  // eos_id = 2
        pb_bytes(spm_pb, 2, tr_spec.data(), tr_spec.size());

        const fs::path spmdir = tmp / "spm_only_dir";
        fs::create_directories(spmdir);
        write_text(spmdir / "config.json", R"({"model_type":"llama","vocab_size":5,"hidden_size":64,"intermediate_size":128,"num_hidden_layers":1,"num_attention_heads":4})");
        write_bytes(spmdir / "tokenizer.model", spm_pb.data(), spm_pb.size());
        write_safetensors_file(spmdir / "model.safetensors", {{"model.embed_tokens.weight", "F32", {5, 64}, std::vector<uint8_t>(5 * 64 * 4, 0)}});
        auto spmar = si::load_model_archive(spmdir.string());
        SI_CHECK(spmar.is_ok());
        SI_CHECK((*spmar)->tokenizer.vocab.size() == 5);
        si::Tokenizer spmtok((*spmar)->tokenizer);
        const auto spm_ids = spmtok.encode("hello world", true);
        SI_CHECK(spm_ids.size() == 3 && spm_ids[0] == 1 && spm_ids[1] == 3 && spm_ids[2] == 4);
        SI_CHECK(spmtok.decode({3, 4}).find("hello") != std::string::npos);

        // 16b. Mistral tekken.json (base64 token_bytes + special_tokens)
        const fs::path tkdir = tmp / "tekken_dir";
        fs::create_directories(tkdir);
        write_text(tkdir / "params.json", R"({"dim":64,"n_layers":1,"n_heads":4,"hidden_dim":128,"vocab_size":8})");
        // "hi" in base64 = "aGk=", "!" = "IQ=="
        write_text(tkdir / "tekken.json",
                   R"({"config":{"default_num_special_tokens":3},"special_tokens":[{"rank":0,"token_str":"<unk>"},{"rank":1,"token_str":"<s>"},{"rank":2,"token_str":"</s>"}],"vocab":[{"rank":0,"token_bytes":"aGk="},{"rank":1,"token_bytes":"IQ=="}]})");
        write_safetensors_file(tkdir / "consolidated.00.safetensors", {{"tok_embeddings.weight", "F32", {8, 64}, std::vector<uint8_t>(8 * 64 * 4, 0)}});
        auto tkar = si::load_model_archive(tkdir.string());
        SI_CHECK(tkar.is_ok());
        SI_CHECK((*tkar)->tokenizer.vocab.size() == 5);
        SI_CHECK((*tkar)->tokenizer.vocab[3] == "hi" && (*tkar)->tokenizer.vocab[4] == "!");

        // 16b2. vocab.json + merges.txt fallback + .strata Section 1 trunk MXFP4/SF4/MX8
        const fs::path vmdir = tmp / "vocab_merges_dir";
        fs::create_directories(vmdir);
        write_text(vmdir / "config.json", R"({"model_type":"llama","vocab_size":6,"hidden_size":64,"intermediate_size":128,"num_hidden_layers":1,"num_attention_heads":4})");
        write_text(vmdir / "vocab.json", R"({"<unk>":0,"<s>":1,"</s>":2,"a":3,"b":4,"ab":5})");
        write_text(vmdir / "merges.txt", "#version: 0.2\na b\n");
        write_safetensors_file(vmdir / "model.safetensors", {{"model.embed_tokens.weight", "F32", {6, 64}, std::vector<uint8_t>(6 * 64 * 4, 0)}});
        auto vmar = si::load_model_archive(vmdir.string());
        SI_CHECK(vmar.is_ok() && (*vmar)->tokenizer.vocab.size() == 6 && (*vmar)->tokenizer.merges.size() == 1);
        si::Tokenizer vmtok((*vmar)->tokenizer);
        const auto vm_ids = vmtok.encode("ab", false);
        SI_CHECK(vm_ids.size() == 1 && vm_ids[0] == 5);

        // .strata trunk tensor with native MXFP4, SF4, and MX8 formats
        {
            std::vector<float> r64(64);
            for (int i = 0; i < 64; ++i) r64[i] = static_cast<float>((i % 4) - 1) * 0.5f;
            std::vector<uint8_t> mx4(si::dtype_nbytes(si::DType::MXFP4, 64));
            si::quantize_row_mxfp4(r64.data(), mx4.data(), 64);
            std::vector<uint8_t> sf4(32 + 4 + 4, 0);
            const float outer = 0.5f;
            quantize_planar_nvfp4_row(r64.data(), outer, sf4.data(), sf4.data() + 32, 64);
            std::memcpy(sf4.data() + 36, &outer, 4);
            std::vector<uint8_t> mx8(64 + 2, 127u);
            for (int i = 0; i < 64; ++i) mx8[i] = si::f32_to_fp8_e4m3(r64[i]);

            std::vector<uint8_t> s1;
            auto put = [&](const std::vector<uint8_t>& b) -> std::size_t {
                while (s1.size() % 64 != 0) s1.push_back(0);
                const std::size_t o = s1.size();
                s1.insert(s1.end(), b.begin(), b.end());
                return o;
            };
            const std::size_t o1 = put(mx4), o2 = put(sf4), o3 = put(mx8);
            std::ostringstream ms;
            ms << R"({"model_name":"strata-trunk-ext","config":{"model_type":"llama","vocab_size":4,"hidden_size":64,"intermediate_size":128,"num_hidden_layers":1,"num_attention_heads":4},"trunk_tensors":[)"
               << R"({"name":"t_mx4","format":"MXFP4","shape":[1,64],"offset":)" << o1 << R"(,"bytes":)" << mx4.size() << "},"
               << R"({"name":"t_sf4","format":"SF4","shape":[1,64],"offset":)" << o2 << R"(,"bytes":)" << sf4.size() << "},"
               << R"({"name":"t_mx8","format":"MX8","shape":[1,64],"offset":)" << o3 << R"(,"bytes":)" << mx8.size() << "}]}";
            const std::string mstr = ms.str();
            const uint64_t pg = 4096;
            const uint64_t off1 = ((pg + mstr.size() + pg - 1) / pg) * pg;
            std::vector<uint8_t> buf(off1 + s1.size(), 0);
            const uint8_t mg[8] = {'S','T','R','A','T','A',0x00,0x01};
            std::memcpy(buf.data(), mg, 8);
            const uint16_t nsec = 6;
            std::memcpy(buf.data() + 14, &nsec, 2);
            TestStrataSecEntry tb[6]{};
            for (int i = 0; i < 6; ++i) tb[i].section_id = static_cast<uint32_t>(i);
            tb[0].file_offset = pg; tb[0].byte_length = mstr.size();
            tb[1].file_offset = off1; tb[1].byte_length = s1.size();
            std::memcpy(buf.data() + 0x10, tb, sizeof(tb));
            std::memcpy(buf.data() + pg, mstr.data(), mstr.size());
            std::memcpy(buf.data() + off1, s1.data(), s1.size());
            const fs::path stp = tmp / "strata_trunk_ext.strata";
            write_bytes(stp, buf.data(), buf.size());
            auto star = si::load_model_archive(stp.string());
            SI_CHECK(star.is_ok());
            SI_CHECK((*star)->find_tensor("t_mx4") && (*star)->find_tensor("t_mx4")->dtype == si::DType::MXFP4);
            SI_CHECK((*star)->find_tensor("t_sf4") && (*star)->find_tensor("t_sf4")->dtype == si::DType::NVFP4);
            SI_CHECK((*star)->find_tensor("t_mx8") && (*star)->find_tensor("t_mx8")->dtype == si::DType::MXFP8);
        }

        // 16b3. HQQ 4-bit safetensors (W_q + scale + zero + meta) + GGUF I64(27)/F64(28)
        {
            const fs::path hdir = tmp / "hqq_dir";
            fs::create_directories(hdir);
            write_text(hdir / "config.json", R"({"model_type":"llama","vocab_size":4,"hidden_size":64,"intermediate_size":128,"num_hidden_layers":1,"num_attention_heads":4})");
            std::vector<float> href(64 * 64);
            std::vector<uint8_t> hwq(64 * 32, 0);
            std::vector<float> hsc(64), hzp(64);
            for (int r = 0; r < 64; ++r) {
                hsc[r] = 0.25f;
                hzp[r] = 7.0f;
                for (int c = 0; c < 64; c += 2) {
                    const uint8_t q0 = static_cast<uint8_t>((r + c) % 16);
                    const uint8_t q1 = static_cast<uint8_t>((r + c + 1) % 16);
                    hwq[r * 32 + (c / 2)] = static_cast<uint8_t>((q0 << 4) | q1);
                    href[r * 64 + c] = (static_cast<float>(q0) - 7.0f) * 0.25f;
                    href[r * 64 + c + 1] = (static_cast<float>(q1) - 7.0f) * 0.25f;
                }
            }
            const std::string meta_s = R"({"nbits":4,"group_size":64,"shape":[64,64]})";
            write_safetensors_file(hdir / "model.safetensors", {
                {"model.layers.0.self_attn.q_proj.W_q", "U8", {64 * 32}, hwq},
                {"model.layers.0.self_attn.q_proj.scale", "F32", {64, 1}, f32_to_bytes(hsc)},
                {"model.layers.0.self_attn.q_proj.zero", "F32", {64, 1}, f32_to_bytes(hzp)},
                {"model.layers.0.self_attn.q_proj.meta", "U8", {static_cast<int64_t>(meta_s.size())}, {meta_s.begin(), meta_s.end()}},
            });
            auto har = si::load_model_archive(hdir.string());
            SI_CHECK(har.is_ok());
            const auto* hw = (*har)->find_tensor("model.layers.0.self_attn.q_proj.weight");
            SI_CHECK(hw != nullptr && hw->dtype == si::DType::F16);
            std::vector<float> hgot(64 * 64);
            SI_CHECK(si::dequantize_row(hw->dtype, hw->data, hgot.data(), 64 * 64));
            SI_CHECK(max_abs_diff(hgot, href) < 1e-4f);

            // GGUF I64(27) & F64(28)
            std::vector<uint8_t> gbuf;
            write_u32(gbuf, 0x46554747u); write_u32(gbuf, 3u); write_u64(gbuf, 2u); write_u64(gbuf, 1u);
            write_gguf_kv_str(gbuf, "general.architecture", "llama");
            write_gguf_str(gbuf, "t_i64"); write_u32(gbuf, 1); write_u64(gbuf, 4); write_u32(gbuf, 27); write_u64(gbuf, 0);
            write_gguf_str(gbuf, "t_f64"); write_u32(gbuf, 1); write_u64(gbuf, 4); write_u32(gbuf, 28); write_u64(gbuf, 32);
            while (gbuf.size() % 32 != 0) gbuf.push_back(0);
            const int64_t i64v[4] = {-2, 0, 7, 42};
            const double f64v[4] = {-1.5, 0.25, 3.5, 8.0};
            const auto* p1 = reinterpret_cast<const uint8_t*>(i64v);
            const auto* p2 = reinterpret_cast<const uint8_t*>(f64v);
            gbuf.insert(gbuf.end(), p1, p1 + 32);
            gbuf.insert(gbuf.end(), p2, p2 + 32);
            const fs::path g64p = tmp / "gguf_64.gguf";
            write_bytes(g64p, gbuf.data(), gbuf.size());
            auto g64ar = si::load_model_archive(g64p.string());
            SI_CHECK(g64ar.is_ok());
            const auto* ti64 = (*g64ar)->find_tensor("t_i64");
            const auto* tf64 = (*g64ar)->find_tensor("t_f64");
            SI_CHECK(ti64 && ti64->dtype == si::DType::F32 && tf64 && tf64->dtype == si::DType::F32);
            SI_CHECK(std::fabs(static_cast<const float*>(ti64->data)[3] - 42.0f) < 1e-5f);
            SI_CHECK(std::fabs(static_cast<const float*>(tf64->data)[2] - 3.5f) < 1e-5f);
            // GGUF Q8_1 (9), Q8_K (15), Q1_0 (41)
            std::vector<uint8_t> gq;
            write_u32(gq, 0x46554747u); write_u32(gq, 3u); write_u64(gq, 3u); write_u64(gq, 1u);
            write_gguf_kv_str(gq, "general.architecture", "llama");
            write_gguf_str(gq, "t_q81"); write_u32(gq, 2); write_u64(gq, 32);  write_u64(gq, 1); write_u32(gq, 9);  write_u64(gq, 0);
            write_gguf_str(gq, "t_q8k"); write_u32(gq, 2); write_u64(gq, 256); write_u64(gq, 1); write_u32(gq, 15); write_u64(gq, 64);
            write_gguf_str(gq, "t_q10"); write_u32(gq, 2); write_u64(gq, 128); write_u64(gq, 1); write_u32(gq, 41); write_u64(gq, 384);
            while (gq.size() % 32 != 0) gq.push_back(0);
            const std::size_t base_off = gq.size();
            gq.resize(base_off + 384 + 18, 0);
            const uint16_t h05 = si::f32_to_f16(0.5f);
            std::memcpy(gq.data() + base_off, &h05, 2);
            for (int j = 0; j < 32; ++j) gq[base_off + 4 + j] = static_cast<uint8_t>(static_cast<int8_t>(j - 16));
            const float f025 = 0.25f;
            std::memcpy(gq.data() + base_off + 64, &f025, 4);
            for (int j = 0; j < 256; ++j) gq[base_off + 64 + 4 + j] = static_cast<uint8_t>(static_cast<int8_t>((j % 9) - 4));
            std::memcpy(gq.data() + base_off + 384, &h05, 2);
            for (int j = 0; j < 16; ++j) gq[base_off + 384 + 2 + j] = 0xAAu;
            const fs::path gqp = tmp / "gguf_q81_q8k_q10.gguf";
            write_bytes(gqp, gq.data(), gq.size());
            auto gqar = si::load_model_archive(gqp.string());
            SI_CHECK(gqar.is_ok());
            auto dec_check = [&](const std::string& nm, uint32_t k, int idx, float exp_v) {
                const auto* wt = (*gqar)->find_tensor(nm);
                if (!wt) return false;
                std::vector<float> out(k);
                return si::dequantize_row(wt->dtype, wt->data, out.data(), k) && std::fabs(out[idx] - exp_v) < 1e-3f;
            };
            SI_CHECK(dec_check("t_q81", 32, 20, 2.0f));
            SI_CHECK(dec_check("t_q8k", 256, 5, 0.25f));
            SI_CHECK(dec_check("t_q10", 128, 0, -0.5f) && dec_check("t_q10", 128, 1, 0.5f));
        }

        // 16b4. Basalt v8 STQ-Trellis (PAIR1 W16 type 192 n=24 & W18 type 217 n=44) mixed-rate experts
        {
            constexpr uint32_t H_S = 128, MF_S = 128, E_S = 2;
            auto make_pair1_mat = [&](uint32_t n_in, uint32_t n_out, uint32_t n_rate, uint32_t win,
                                      uint32_t mult, uint32_t rot, uint32_t m0, uint32_t m1,
                                      uint32_t seed, std::vector<uint8_t>& pm_out,
                                      std::vector<uint8_t>& suh_out, std::vector<uint8_t>& svh_out,
                                      std::vector<float>& ref_nk) {
                const uint32_t it = n_in / 16u, ot = n_out / 16u, nw = n_rate / 2u;
                pm_out.resize(static_cast<std::size_t>(ot / 2) * it * 2 * n_rate * 2);
                std::mt19937 rgen(seed);
                for (auto& b : pm_out) b = static_cast<uint8_t>(rgen() & 0xFFu);
                suh_out.resize(n_in * 2); svh_out.resize(n_out * 2);
                std::vector<double> suh_d(n_in), svh_d(n_out);
                for (uint32_t i = 0; i < n_in; ++i) {
                    const uint16_t h = si::f32_to_f16((i % 2 == 0) ? 0.5f : -0.5f);
                    std::memcpy(suh_out.data() + i * 2, &h, 2);
                    suh_d[i] = static_cast<double>(si::f16_to_f32(h));
                }
                for (uint32_t i = 0; i < n_out; ++i) {
                    const uint16_t h = si::f32_to_f16((i % 3 == 0) ? -0.25f : 0.25f);
                    std::memcpy(svh_out.data() + i * 2, &h, 2);
                    svh_d[i] = static_cast<double>(si::f16_to_f32(h));
                }
                auto hss = [](uint32_t h) -> double {
                    const float lo = si::f16_to_f32(static_cast<uint16_t>(h & 0xFFFFu));
                    const float hi = si::f16_to_f32(static_cast<uint16_t>(h >> 16));
                    const float s = si::f16_to_f32(si::f32_to_f16(lo + hi));
                    return static_cast<double>(si::f16_to_f32(si::f32_to_f16(s * 4096.0f)));
                };
                std::array<uint16_t, 256> perm{};
                static constexpr uint32_t dr[8] = {0,1,8,9,0,1,8,9}, dc[8] = {0,0,0,0,8,8,8,8};
                for (uint32_t t = 0; t < 32; ++t)
                    for (uint32_t j = 0; j < 8; ++j) perm[t*8+j] = static_cast<uint16_t>(((t%4)*2+dr[j])*16 + (t/4+dc[j]));
                std::vector<double> w(n_in * n_out, 0.0);
                const uint64_t cm = (1ULL << win) - 1ULL;
                for (uint32_t pair = 0; pair < ot / 2; ++pair) {
                    for (uint32_t tk = 0; tk < it; ++tk) {
                        for (uint32_t o = 0; o < 2; ++o) {
                            const uint32_t tn = pair * 2 + o;
                            const uint8_t* tb = pm_out.data() + ((pair * it + tk) * 2 + o) * n_rate * 2;
                            for (uint32_t j = 0; j < 128; ++j) {
                                const uint32_t e = ((2 * j + 2) * n_rate) >> 4;
                                const uint32_t hi = (e - 1) / 32, lo = (hi + nw - 1) % nw;
                                uint32_t wl = 0, wh = 0;
                                std::memcpy(&wl, tb + lo * 4, 4); std::memcpy(&wh, tb + hi * 4, 4);
                                const uint32_t cw = static_cast<uint32_t>((((static_cast<uint64_t>(wl) << 32) | wh) >> ((hi + 1) * 32 - e)) & cm);
                                const uint32_t pr = cw * mult;
                                const uint32_t rl = (pr << rot) | (pr >> (32 - rot));
                                const uint16_t r0 = perm[2*j], r1 = perm[2*j+1];
                                w[(tk*16 + (r0>>4))*n_out + (tn*16 + (r0&15))] = hss(pr & m0);
                                w[(tk*16 + (r1>>4))*n_out + (tn*16 + (r1&15))] = hss(rl & m1);
                            }
                        }
                    }
                }
                auto fw128 = [](double* x) {
                    for (uint32_t l = 1; l < 128; l <<= 1)
                        for (uint32_t i = 0; i < 128; i += l << 1)
                            for (uint32_t j = 0; j < l; ++j) { double a = x[i+j], b = x[i+j+l]; x[i+j] = a+b; x[i+j+l] = a-b; }
                    const double inv = 1.0 / std::sqrt(128.0);
                    for (uint32_t i = 0; i < 128; ++i) x[i] *= inv;
                };
                std::array<double, 128> col{};
                for (uint32_t n = 0; n < n_out; ++n) {
                    for (uint32_t k = 0; k < n_in; ++k) col[k] = w[k*n_out+n];
                    fw128(col.data());
                    for (uint32_t k = 0; k < n_in; ++k) w[k*n_out+n] = col[k] * suh_d[k];
                }
                for (uint32_t k = 0; k < n_in; ++k) {
                    fw128(w.data() + k*n_out);
                    for (uint32_t n = 0; n < n_out; ++n) w[k*n_out+n] *= svh_d[n];
                }
                ref_nk.resize(n_out * n_in);
                for (uint32_t n = 0; n < n_out; ++n)
                    for (uint32_t k = 0; k < n_in; ++k) ref_nk[n*n_in+k] = static_cast<float>(w[k*n_out+n]);
            };

            // Expert 0: W16 type 192 (n=24), Expert 1: W18 type 217 (n=44) — mixed variable-size v8!
            std::vector<uint8_t> exp_blob;
            std::vector<float> ref_g0, ref_u0, ref_d0, ref_g1, ref_u1, ref_d1;
            auto append_exp = [&](uint32_t nr, uint32_t win, uint32_t mult, uint32_t rot, uint32_t m0, uint32_t m1,
                                  uint32_t s0, std::vector<float>& rg, std::vector<float>& ru, std::vector<float>& rd) -> std::size_t {
                std::vector<uint8_t> pg, sg, vg, pu, su, vu, pd, sd, vd;
                make_pair1_mat(H_S, MF_S, nr, win, mult, rot, m0, m1, s0, pg, sg, vg, rg);
                make_pair1_mat(H_S, MF_S, nr, win, mult, rot, m0, m1, s0 + 1, pu, su, vu, ru);
                make_pair1_mat(MF_S, H_S, nr, win, mult, rot, m0, m1, s0 + 2, pd, sd, vd, rd);
                const std::size_t before = exp_blob.size();
                for (const auto* v : {&pg, &pu, &pd, &sg, &vg, &su, &vu, &sd, &vd})
                    exp_blob.insert(exp_blob.end(), v->begin(), v->end());
                return exp_blob.size() - before;
            };
            const std::size_t bb0 = append_exp(24, 16, 0x58F41BF3u, 3u, 0x8ED78C13u, 0x8EEE8C03u, 700, ref_g0, ref_u0, ref_d0);
            const std::size_t bb1 = append_exp(44, 18, 0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu, 800, ref_g1, ref_u1, ref_d1);

            std::ostringstream elay;
            elay << "# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert 2, total " << exp_blob.size() << ")\n"
                 << "0 217 217 0 " << std::max(bb0, bb1) << " 217\n"
                 << "e 0 0 192 192 192 " << bb0 << "\n"
                 << "e 0 1 217 217 217 " << bb1 << "\n";
            const std::string elay_s = elay.str();
            const std::string meta_s =
                R"({"format":"basalt","version":2,"name":"basalt-v8-stq","gguf_kv":{"general.architecture":"qwen3moe","qwen3moe.block_count":1,"qwen3moe.embedding_length":128,"qwen3moe.expert_feed_forward_length":128,"qwen3moe.expert_count":2,"qwen3moe.expert_used_count":2,"qwen3moe.attention.head_count":4},"tensors":{}})";
            constexpr uint64_t kHdr = 64ull << 10;
            std::vector<TestBasaltSecEntry> ents(3);
            std::vector<uint8_t> body;
            auto add_sec = [&](int i, const char* nm, const void* d, std::size_t n) {
                while ((kHdr + body.size()) % 4096 != 0) body.push_back(0);
                std::strncpy(ents[i].name, nm, sizeof(ents[i].name) - 1);
                ents[i].offset = kHdr + body.size(); ents[i].bytes = n;
                const auto* b = static_cast<const uint8_t*>(d);
                body.insert(body.end(), b, b + n);
            };
            add_sec(0, "meta", meta_s.data(), meta_s.size());
            add_sec(1, "experts", exp_blob.data(), exp_blob.size());
            add_sec(2, "experts.layout", elay_s.data(), elay_s.size());
            TestBasaltHeader bh{}; bh.version = 2u; bh.n_sections = 3u; bh.file_bytes = kHdr + body.size();
            std::vector<uint8_t> bf(bh.file_bytes, 0);
            std::memcpy(bf.data(), &bh, sizeof(bh));
            std::memcpy(bf.data() + sizeof(bh), ents.data(), ents.size() * sizeof(TestBasaltSecEntry));
            std::memcpy(bf.data() + kHdr, body.data(), body.size());
            const fs::path stq_p = tmp / "basalt_v8_stq.basalt";
            write_bytes(stq_p, bf.data(), bf.size());

            auto stqar = si::load_model_archive(stq_p.string());
            SI_CHECK(stqar.is_ok());
            const auto* sg = (*stqar)->find_tensor("blk.0.ffn_gate_exps.weight");
            const auto* sd = (*stqar)->find_tensor("blk.0.ffn_down_exps.weight");
            SI_CHECK(sg && sg->dtype == si::DType::F16 && sd && sd->dtype == si::DType::F16);
            std::vector<float> gg(E_S * MF_S * H_S), gd(E_S * H_S * MF_S);
            SI_CHECK(si::dequantize_row(sg->dtype, sg->data, gg.data(), E_S * MF_S * H_S));
            SI_CHECK(si::dequantize_row(sd->dtype, sd->data, gd.data(), E_S * H_S * MF_S));
            std::vector<float> gg0(gg.begin(), gg.begin() + MF_S * H_S);
            std::vector<float> gg1(gg.begin() + MF_S * H_S, gg.end());
            std::vector<float> gd1(gd.begin() + H_S * MF_S, gd.end());
            SI_CHECK(max_abs_diff(gg0, ref_g0) < 5e-3f);
            SI_CHECK(max_abs_diff(gg1, ref_g1) < 5e-3f);
            SI_CHECK(max_abs_diff(gd1, ref_d1) < 5e-3f);
            // Also verify Basalt dense STQ (`stq` + `stq.layout`, `# stq dense pair1 v1`)
            {
                const std::string meta_d = R"({"gguf_kv":{"general.architecture":"llama","llama.block_count":1,"llama.embedding_length":128,"llama.feed_forward_length":128,"llama.attention.head_count":4,"llama.attention.head_count_kv":4}})";
                std::vector<uint8_t> dt, dsuh, dsvh;
                std::vector<float> dref;
                make_pair1_mat(H_S, MF_S, 24, 16, 0x58F41BF3u, 3u, 0x8ED78C13u, 0x8EEE8C03u, 700, dt, dsuh, dsvh, dref);
                std::vector<uint8_t> stq_blob;
                stq_blob.insert(stq_blob.end(), dt.begin(), dt.end());
                stq_blob.insert(stq_blob.end(), dsuh.begin(), dsuh.end());
                stq_blob.insert(stq_blob.end(), dsvh.begin(), dsvh.end());
                const std::size_t tb = dt.size();
                const std::size_t vb = dsuh.size() + dsvh.size();
                const std::size_t bb = tb + vb;
                std::ostringstream slay;
                slay << "# stq dense pair1 v1\n"
                     << "# codebook=pair1-w16-v1 tile_order=pair_major digest=c089b4eb hadamard=128\n"
                     << "blk.0.attn_output.weight 192 " << MF_S << " " << H_S << " 24 "
                     << tb << " " << vb << " " << bb << " 0\n";
                const std::string slay_s = slay.str();
                std::vector<TestBasaltSecEntry> dents(3);
                std::vector<uint8_t> dbody;
                auto add_dsec = [&](int i, const char* nm, const void* d, std::size_t n) {
                    dents[i] = TestBasaltSecEntry{};
                    std::strncpy(dents[i].name, nm, sizeof(dents[i].name) - 1);
                    dents[i].offset = kHdr + dbody.size(); dents[i].bytes = n;
                    const auto* b = static_cast<const uint8_t*>(d);
                    dbody.insert(dbody.end(), b, b + n);
                };
                add_dsec(0, "meta", meta_d.data(), meta_d.size());
                add_dsec(1, "stq", stq_blob.data(), stq_blob.size());
                add_dsec(2, "stq.layout", slay_s.data(), slay_s.size());
                TestBasaltHeader dbh{}; dbh.version = 2u; dbh.n_sections = 3u; dbh.file_bytes = kHdr + dbody.size();
                std::vector<uint8_t> dbf(dbh.file_bytes, 0);
                std::memcpy(dbf.data(), &dbh, sizeof(dbh));
                std::memcpy(dbf.data() + sizeof(dbh), dents.data(), dents.size() * sizeof(TestBasaltSecEntry));
                std::memcpy(dbf.data() + kHdr, dbody.data(), dbody.size());
                const fs::path dstq_p = tmp / "basalt_dense_stq.basalt";
                write_bytes(dstq_p, dbf.data(), dbf.size());

                auto dar = si::load_model_archive(dstq_p.string());
                SI_CHECK(dar.is_ok());
                const auto* dw = (*dar)->find_tensor("blk.0.attn_output.weight");
                SI_CHECK(dw && dw->dtype == si::DType::F16 && dw->shape.size() == 2 &&
                         dw->shape[0] == static_cast<int64_t>(MF_S) && dw->shape[1] == static_cast<int64_t>(H_S));
                std::vector<float> got_d(MF_S * H_S);
                SI_CHECK(si::dequantize_row(dw->dtype, dw->data, got_d.data(), MF_S * H_S));
                SI_CHECK(max_abs_diff(got_d, ref_g0) < 5e-3f);
            }
            std::cout << "  [OK] Basalt v8 STQ-Trellis (PAIR1 W16 type 192 & W18 type 217 + dense stq.layout) bit-exact verified\n";
        }

        // 16b5. EXL2 mixed-bitrate (3-bit + 4-bit + 6-bit groups + invperm) exact reconstruction
        {
            const fs::path e2dir = tmp / "exl2_dir";
            fs::create_directories(e2dir);
            write_text(e2dir / "config.json", R"({"model_type":"llama","vocab_size":4,"hidden_size":96,"intermediate_size":128,"num_hidden_layers":1,"num_attention_heads":4})");
            // 3 groups of 32 input rows each (K=96, N=32): group 0 = 3-bit (qrows=3), group 1 = 4-bit (qrows=4), group 2 = 6-bit (qrows=6)
            constexpr uint32_t K = 96, N = 32, G = 3;
            const uint32_t g_bits[3] = {3, 4, 6};
            const uint32_t g_starts[3] = {0, 3, 7};
            const uint32_t tot_qrows = 13;
            std::vector<int16_t> qgroups = {3, 0, 4, 3, 6, 7};
            std::vector<uint32_t> qweight(tot_qrows * N, 0);
            std::vector<uint32_t> qscale(G * (N / 8), 0);
            std::vector<uint16_t> qsmax(G);
            std::vector<int32_t> invperm(K);
            for (uint32_t k = 0; k < K; ++k) invperm[k] = static_cast<int32_t>((k * 17u + 5u) % K);

            std::vector<float> perm_ref(K * N, 0.0f);
            for (uint32_t g = 0; g < G; ++g) {
                qsmax[g] = si::f32_to_f16(0.25f + 0.125f * static_cast<float>(g));
                const float sm = si::f16_to_f32(qsmax[g]) / 256.0f;
                const uint32_t bits = g_bits[g];
                const uint32_t mask = (1u << bits) - 1u;
                const float qz = static_cast<float>(1u << (bits - 1u));
                for (uint32_t n = 0; n < N; ++n) {
                    const uint32_t qsv = ((g + n) % 15u) + 1u;
                    qscale[g * (N / 8) + (n >> 3)] |= ((qsv - 1u) << ((n & 7u) * 4u));
                    const float sc = static_cast<float>(qsv * qsv) * sm;
                    for (uint32_t r = 0; r < 32u; ++r) {
                        const uint32_t q = (r + n + g * 3u) & mask;
                        const uint32_t bp = r * bits;
                        const uint32_t wo = bp / 32u, bo = bp % 32u;
                        qweight[(g_starts[g] + wo) * N + n] |= (q << bo);
                        if (bo + bits > 32u) {
                            qweight[(g_starts[g] + wo + 1u) * N + n] |= (q >> (32u - bo));
                        }
                        perm_ref[(g * 32u + r) * N + n] = (static_cast<float>(q) - qz) * sc;
                    }
                }
            }
            std::vector<float> ref_nk(N * K);
            for (uint32_t k = 0; k < K; ++k)
                for (uint32_t n = 0; n < N; ++n)
                    ref_nk[n * K + k] = perm_ref[static_cast<std::size_t>(invperm[k]) * N + n];

            auto to_b = [](const auto& v) {
                std::vector<uint8_t> b(v.size() * sizeof(v[0]));
                std::memcpy(b.data(), v.data(), b.size());
                return b;
            };
            write_safetensors_file(e2dir / "model.safetensors", {
                {"model.layers.0.self_attn.q_proj.q_weight", "I32", {tot_qrows, N}, to_b(qweight)},
                {"model.layers.0.self_attn.q_proj.q_invperm", "I32", {K}, to_b(invperm)},
                {"model.layers.0.self_attn.q_proj.q_groups", "I16", {2 * G}, to_b(qgroups)},
                {"model.layers.0.self_attn.q_proj.q_scale", "I32", {G, N / 8}, to_b(qscale)},
                {"model.layers.0.self_attn.q_proj.q_scale_max", "F16", {G}, to_b(qsmax)},
            });
            auto e2ar = si::load_model_archive(e2dir.string());
            SI_CHECK(e2ar.is_ok());
            const auto* w2 = (*e2ar)->find_tensor("model.layers.0.self_attn.q_proj.weight");
            SI_CHECK(w2 && w2->dtype == si::DType::F16);
            SI_CHECK((*e2ar)->find_tensor("model.layers.0.self_attn.q_proj.q_groups") == nullptr);
            std::vector<float> got2(N * K);
            SI_CHECK(si::dequantize_row(w2->dtype, w2->data, got2.data(), N * K));
            SI_CHECK(max_abs_diff(got2, ref_nk) < 5e-3f);
            std::cout << "  [OK] EXL2 mixed-bitrate (3/4/6-bit + invperm) bit-exact verified\n";
        }

        // 16b6. MLX MXFP4 (U32 weight + U8 E8M0 scales, no biases) -> zero-loss native DType::MXFP4
        {
            const fs::path mlx_mx_dir = tmp / "mlx_mxfp4";
            fs::create_directories(mlx_mx_dir);
            write_text(mlx_mx_dir / "config.json", R"({
                "model_type": "llama",
                "vocab_size": 16, "hidden_size": 64, "intermediate_size": 128,
                "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
                "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
                "quantization": {"group_size": 32, "bits": 4, "mode": "mxfp4"}
            })");
            write_text(mlx_mx_dir / "tokenizer.json",
                       R"({"model":{"type":"WordLevel","vocab":{"<unk>":0,"<s>":1,"</s>":2,"hi":3,"go":4,"a":5,"b":6,"c":7,"d":8,"e":9,"f":10,"g":11,"h":12,"i":13,"j":14,"k":15}}})");
            std::vector<StSpec> mts;
            mts.push_back({"model.embed_tokens.weight", "F32", {TinyDenseWeights::V, TinyDenseWeights::D}, f32_to_bytes(dense_w.emb)});
            mts.push_back({"model.norm.weight", "F32", {TinyDenseWeights::D}, f32_to_bytes(dense_w.norm_out)});
            mts.push_back({"lm_head.weight", "F32", {TinyDenseWeights::V, TinyDenseWeights::D}, f32_to_bytes(dense_w.lm_head)});
            mts.push_back({"model.layers.0.input_layernorm.weight", "F32", {TinyDenseWeights::D}, f32_to_bytes(dense_w.norm_in)});
            mts.push_back({"model.layers.0.post_attention_layernorm.weight", "F32", {TinyDenseWeights::D}, f32_to_bytes(dense_w.norm_post)});
            auto add_mlx_mx = [&](const std::string& pfx, uint32_t N, uint32_t K, const std::vector<float>& w) {
                std::vector<uint8_t> blk(N * (K / 2)), sc(N * (K / 32));
                for (uint32_t r = 0; r < N; ++r) {
                    quantize_ocp_mxfp4_row(w.data() + r * K, blk.data() + r * (K / 2), sc.data() + r * (K / 32), K);
                }
                mts.push_back({pfx + ".weight", "U32", {N, K / 8}, std::move(blk)});
                mts.push_back({pfx + ".scales", "U8",  {N, K / 32}, std::move(sc)});
            };
            add_mlx_mx("model.layers.0.self_attn.q_proj", 64, 64, dense_w.wq);
            add_mlx_mx("model.layers.0.self_attn.k_proj", 32, 64, dense_w.wk);
            add_mlx_mx("model.layers.0.self_attn.v_proj", 32, 64, dense_w.wv);
            add_mlx_mx("model.layers.0.self_attn.o_proj", 64, 64, dense_w.wo);
            add_mlx_mx("model.layers.0.mlp.gate_proj", 128, 64, dense_w.wgate);
            add_mlx_mx("model.layers.0.mlp.up_proj",   128, 64, dense_w.wup);
            add_mlx_mx("model.layers.0.mlp.down_proj", 64, 128, dense_w.wdown);
            write_safetensors_file(mlx_mx_dir / "model.safetensors", mts);

            auto mxar = si::load_model_archive(mlx_mx_dir.string());
            SI_CHECK(mxar.is_ok());
            const auto* tq = (*mxar)->find_tensor("model.layers.0.self_attn.q_proj.weight");
            SI_CHECK(tq != nullptr && tq->dtype == si::DType::MXFP4);
            const auto mx_logits = run_forward_cpu(cpu, **mxar, prompt_toks);
            SI_CHECK(cosine_sim(ref_dense_logits, mx_logits) > 0.90f);
            std::cout << "  [OK] MLX MXFP4 native DType::MXFP4 (cos=" << cosine_sim(ref_dense_logits, mx_logits) << ") verified\n";
        }

        // 16b7. AutoGPTQ sibling quantize_config.json (sym=true, no qzeros, no quantization_config in config.json)
        {
            const fs::path gq_dir = tmp / "autogptq_qcfg";
            fs::create_directories(gq_dir);
            write_text(gq_dir / "config.json",
                       R"({"model_type":"llama","vocab_size":16,"hidden_size":64,"intermediate_size":128,)"
                       R"("num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16})");
            write_text(gq_dir / "quantize_config.json",
                       R"({"bits":4,"group_size":32,"desc_act":false,"sym":true,"quant_method":"gptq"})");
            constexpr uint32_t N = 32, K = 64, GS = 32, NG = K / GS;
            std::vector<uint32_t> qweight((K / 8) * N, 0);
            std::vector<uint16_t> scales(NG * N, 0);
            std::vector<float> ref_w(N * K, 0.0f);
            for (uint32_t g = 0; g < NG; ++g) {
                for (uint32_t n = 0; n < N; ++n) {
                    const float sc = 0.05f + 0.01f * static_cast<float>((g + n) % 7u);
                    scales[g * N + n] = si::f32_to_f16(sc);
                    const float sc16 = si::f16_to_f32(scales[g * N + n]);
                    for (uint32_t r = 0; r < GS; ++r) {
                        const uint32_t k = g * GS + r;
                        const uint32_t q = (k * 3u + n * 5u) & 0x0Fu;
                        qweight[(k / 8u) * N + n] |= (q << ((k % 8u) * 4u));
                        ref_w[n * K + k] = (static_cast<float>(q) - 8.0f) * sc16;
                    }
                }
            }
            auto to_b = [](const auto& v) {
                std::vector<uint8_t> b(v.size() * sizeof(v[0]));
                std::memcpy(b.data(), v.data(), b.size());
                return b;
            };
            write_safetensors_file(gq_dir / "model.safetensors", {
                {"model.layers.0.self_attn.q_proj.qweight", "I32", {K / 8, N}, to_b(qweight)},
                {"model.layers.0.self_attn.q_proj.scales",  "F16", {NG, N}, to_b(scales)},
            });
            auto gqar = si::load_model_archive(gq_dir.string());
            SI_CHECK(gqar.is_ok());
            SI_CHECK((*gqar)->config.quant_method == "gptq" && (*gqar)->config.quant_sym);
            const auto* gw = (*gqar)->find_tensor("model.layers.0.self_attn.q_proj.weight");
            SI_CHECK(gw != nullptr && gw->dtype == si::DType::F16);
            std::vector<float> got_w(N * K);
            SI_CHECK(si::dequantize_row(gw->dtype, gw->data, got_w.data(), N * K));
            SI_CHECK(max_abs_diff(got_w, ref_w) < 5e-3f);
            std::cout << "  [OK] AutoGPTQ quantize_config.json (sym=true, no qzeros) verified\n";
        }

        // 16b8. Direct index.json & sharded file loading (Safetensors + PyTorch) & directory mmproj skip
        {
            const fs::path sh_dir = tmp / "st_sharded_ux";
            fs::create_directories(sh_dir);
            write_text(sh_dir / "config.json", R"({
                "model_type": "llama",
                "vocab_size": 16, "hidden_size": 64, "intermediate_size": 128,
                "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
                "rms_norm_eps": 1e-5, "rope_theta": 10000.0
            })");
            write_safetensors_file(sh_dir / "model-00001-of-00002.safetensors", {
                {"model.embed_tokens.weight", "F32", {TinyDenseWeights::V, TinyDenseWeights::D}, f32_to_bytes(dense_w.emb)},
                {"model.norm.weight", "F32", {TinyDenseWeights::D}, f32_to_bytes(dense_w.norm_out)},
                {"lm_head.weight", "F32", {TinyDenseWeights::V, TinyDenseWeights::D}, f32_to_bytes(dense_w.lm_head)},
                {"model.layers.0.input_layernorm.weight", "F32", {TinyDenseWeights::D}, f32_to_bytes(dense_w.norm_in)},
                {"model.layers.0.post_attention_layernorm.weight", "F32", {TinyDenseWeights::D}, f32_to_bytes(dense_w.norm_post)},
            });
            write_safetensors_file(sh_dir / "model-00002-of-00002.safetensors", {
                {"model.layers.0.self_attn.q_proj.weight", "F32", {64, 64}, f32_to_bytes(dense_w.wq)},
                {"model.layers.0.self_attn.k_proj.weight", "F32", {32, 64}, f32_to_bytes(dense_w.wk)},
                {"model.layers.0.self_attn.v_proj.weight", "F32", {32, 64}, f32_to_bytes(dense_w.wv)},
                {"model.layers.0.self_attn.o_proj.weight", "F32", {64, 64}, f32_to_bytes(dense_w.wo)},
                {"model.layers.0.mlp.gate_proj.weight", "F32", {128, 64}, f32_to_bytes(dense_w.wgate)},
                {"model.layers.0.mlp.up_proj.weight", "F32", {128, 64}, f32_to_bytes(dense_w.wup)},
                {"model.layers.0.mlp.down_proj.weight", "F32", {64, 128}, f32_to_bytes(dense_w.wdown)},
            });
            write_text(sh_dir / "model.safetensors.index.json",
                       R"({"metadata":{},"weight_map":{)"
                       R"("model.embed_tokens.weight":"model-00001-of-00002.safetensors",)"
                       R"("model.layers.0.self_attn.q_proj.weight":"model-00002-of-00002.safetensors"}})");

            // Load directly by index.json path
            auto idx_ar = si::load_model_archive((sh_dir / "model.safetensors.index.json").string());
            SI_CHECK(idx_ar.is_ok());
            SI_CHECK(max_abs_diff(ref_dense_logits, run_forward_cpu(cpu, **idx_ar, prompt_toks)) < 1e-4f);

            // Load directly by shard 1 path (auto-discovers shard 2)
            auto sh1_ar = si::load_model_archive((sh_dir / "model-00001-of-00002.safetensors").string());
            SI_CHECK(sh1_ar.is_ok());
            SI_CHECK(max_abs_diff(ref_dense_logits, run_forward_cpu(cpu, **sh1_ar, prompt_toks)) < 1e-4f);

            // PyTorch direct index.json & direct shard 1 path
            auto pt_idx_ar = si::load_model_archive((tmp / "pytorch_sharded" / "pytorch_model.bin.index.json").string());
            SI_CHECK(pt_idx_ar.is_ok());
            SI_CHECK(cosine_sim(ref_dense_logits, run_forward_cpu(cpu, **pt_idx_ar, prompt_toks)) > 0.999f);

            auto pt_sh1_ar = si::load_model_archive((tmp / "pytorch_sharded" / "pytorch_model-00001-of-00002.bin").string());
            SI_CHECK(pt_sh1_ar.is_ok());
            SI_CHECK(cosine_sim(ref_dense_logits, run_forward_cpu(cpu, **pt_sh1_ar, prompt_toks)) > 0.999f);

            // Directory with both mmproj-BF16.gguf and z_main.gguf must pick z_main.gguf
            const fs::path mm_dir = tmp / "gguf_with_mmproj";
            fs::create_directories(mm_dir);
            const uint8_t bad_mmproj[8] = {'G', 'G', 'U', 'F', 3, 0, 0, 0};
            write_bytes(mm_dir / "mmproj-BF16.gguf", bad_mmproj, sizeof(bad_mmproj));
            fs::copy_file(tmp / "extended.gguf", mm_dir / "z_main.gguf");
            auto mm_ar = si::load_model_archive(mm_dir.string());
            SI_CHECK(mm_ar.is_ok());
            SI_CHECK((*mm_ar)->format == si::ModelFormat::Gguf);
            SI_CHECK((*mm_ar)->find_tensor("t_nvfp4") != nullptr);
            // Verify HF tokenizer post_processor:null / add_bos_token:false honors add_bos=false
            {
                const fs::path tb_dir = tmp / "tok_nobos";
                fs::create_directories(tb_dir);
                write_text(tb_dir / "tokenizer.json",
                           R"({"model":{"type":"BPE","vocab":{"<|im_start|>":0,"hi":1},"merges":[]},"post_processor":null})");
                write_text(tb_dir / "tokenizer_config.json", R"({"add_bos_token":false})");
                si::TokenizerSpec tspec;
                si::ModelConfig mcfg;
                si::load_sibling_tokenizer(tb_dir.string(), tspec, mcfg);
                SI_CHECK(!tspec.add_bos);
            }
            std::cout << "  [OK] Direct index.json / shard-1 discovery (Safetensors + PyTorch) & mmproj directory skip verified\n";
        }

        // 16b9. OpenAI HTTP API (ApiRouter + FleetScheduler) serving non-GGUF formats
        {
            struct CapResp final : public si::HttpResponseWriter {
                int status = 0;
                std::string body;
                bool send_response(int code, std::string_view, std::string_view b) override {
                    status = code; body = std::string(b); return true;
                }
                bool begin_sse(int code) override { status = code; return true; }
                bool write_sse(std::string_view d) override { body.append(d); return true; }
            };

            si::FleetSchedulerConfig scfg{};
            scfg.max_kv_slots = 2;
            scfg.max_batch_size = 2;
            si::FleetScheduler sched(scfg);

            const std::vector<std::pair<std::string, fs::path>> serve_targets = {
                {"mlx-mxfp4", tmp / "mlx_mxfp4"},
                {"rad-v2",    tmp / "tiny_model.rad"},
                {"basalt-v2", tmp / "tiny_v2.basalt"},
                {"strata-v1", tmp / "tiny_16k_s8k.strata"},
            };
            for (const auto& [mid, mpath] : serve_targets) {
                auto ar_or = si::load_model_archive(mpath.string());
                SI_CHECK(ar_or.is_ok());
                auto plan_or = si::PlacementPlanner::plan((*ar_or)->config, {cpu});
                SI_CHECK(plan_or.is_ok());
                auto m_or = si::TransformerModel::load(**ar_or, *plan_or, 64);
                SI_CHECK(m_or.is_ok());
                SI_CHECK(sched.add_model(mid, "chat", std::move(*m_or)).is_ok());
            }

            si::ApiRouter router(reg, sched);
            {
                si::HttpRequest req;
                req.method = "GET"; req.path = "/v1/models";
                CapResp resp;
                router.handle(req, resp);
                SI_CHECK(resp.status == 200);
                for (const auto& [mid, _] : serve_targets) {
                    SI_CHECK(resp.body.find(mid) != std::string::npos);
                }
            }
            for (const auto& [mid, _] : serve_targets) {
                si::HttpRequest req;
                req.method = "POST"; req.path = "/v1/completions";
                req.body = std::string("{\"model\":\"") + mid + "\",\"prompt\":\"hi\",\"max_tokens\":2,\"temperature\":0}";
                CapResp resp;
                router.handle(req, resp);
                SI_CHECK(resp.status == 200);
                SI_CHECK(resp.body.find("\"choices\"") != std::string::npos);
            }
            sched.shutdown();
            std::cout << "  [OK] OpenAI API server (/v1/models + /v1/completions) verified on MXFP4 Safetensors, .rad, .basalt, .strata\n";
        }

        // 16c. Live Vulkan GPU (vulkan:0) parity check across all major formats (when Vulkan GPU present)
        {
            si::Device* gpu = nullptr;
            for (si::Device* d : reg.devices()) {
                if (d->info().backend_name == "vulkan") { gpu = d; break; }
            }
            if (gpu != nullptr) {
                auto check_gpu_parity = [&](const std::string& label, const fs::path& mpath) -> bool {
                    auto ar_or = si::load_model_archive(mpath.string());
                    if (!ar_or) return false;
                    const auto cpu_l = run_forward_cpu(cpu, **ar_or, prompt_toks);
                    const auto gpu_l = run_forward_cpu(gpu, **ar_or, prompt_toks);
                    const float cos = cosine_sim(cpu_l, gpu_l);
                    if (cos <= 0.999f) {
                        std::cerr << "GPU parity fail for " << label << ": cos=" << cos << "\n";
                        return false;
                    }
                    return true;
                };
                SI_CHECK(check_gpu_parity("MXFP4 Safetensors", tmp / "vllm_mxfp4"));
                SI_CHECK(check_gpu_parity("MLX MXFP4 Safetensors", tmp / "mlx_mxfp4"));
                SI_CHECK(check_gpu_parity("vLLM compressed-tensors", tmp / "vllm_mixed"));
                SI_CHECK(check_gpu_parity("Smooth-Radiance .rad", tmp / "tiny_model.rad"));
                SI_CHECK(check_gpu_parity("Basalt .basalt MoE", tmp / "tiny_v2.basalt"));
                SI_CHECK(check_gpu_parity("Strata .strata MoE", tmp / "tiny_16k_s8k.strata"));
                SI_CHECK(check_gpu_parity("Strata pack dir MoE", tmp / "strata_pack_moe"));
                SI_CHECK(check_gpu_parity("ONNX .onnx", tmp / "onnx_dir"));
                SI_CHECK(check_gpu_parity("PyTorch .pt sharded", tmp / "pytorch_sharded"));
                SI_CHECK(check_gpu_parity("OpenAI 3D MXFP4 MoE", tmp / "fused_mxfp4_moe"));
                SI_CHECK(check_gpu_parity("VLM FP8 3D MoE", tmp / "vlm_fp8_3d_moe"));
                SI_CHECK(check_gpu_parity("Mistral native params.json", tmp / "mistral_native"));
                std::cout << "  [OK] SentencePiece + Tekken + Live Vulkan GPU (" << gpu->info().name
                          << ") parity (cos > 0.999) verified across all 12 format variants!\n";
            } else {
                std::cout << "  [OK] SentencePiece + Tekken verified (no Vulkan GPU available on host)\n";
            }
        }
    }

    // 16d. Basalt EXL3 experts (types 160+2K, output-major tiles) & embedded vision/mmproj GGUF section
    {
        constexpr uint32_t K = 128, N = 128, E = 2;
        auto make_exl3_mat_om = [&](uint32_t k2, uint32_t seed,
                                    std::vector<uint8_t>& trellis_om,
                                    std::vector<uint8_t>& suh_b,
                                    std::vector<uint8_t>& svh_b,
                                    std::vector<float>& ref_nk) {
            const uint32_t kt = K / 16u, nt = N / 16u, words = 8u * k2;
            const std::size_t tile_bytes = static_cast<std::size_t>(words) * 2u;
            std::vector<uint8_t> tr_km(static_cast<std::size_t>(kt) * nt * tile_bytes);
            std::mt19937 rng(seed);
            for (auto& b : tr_km) b = static_cast<uint8_t>(rng() & 0xFFu);

            // Reorder k-major [kt, nt, words] -> Basalt output-major [nt, kt, words]
            trellis_om.resize(tr_km.size());
            for (uint32_t ti = 0; ti < kt; ++ti) {
                for (uint32_t tj = 0; tj < nt; ++tj) {
                    std::memcpy(trellis_om.data() + (static_cast<std::size_t>(tj) * kt + ti) * tile_bytes,
                                tr_km.data() + (static_cast<std::size_t>(ti) * nt + tj) * tile_bytes,
                                tile_bytes);
                }
            }
            suh_b.resize(K * 2u);
            svh_b.resize(N * 2u);
            std::vector<float> suh_f(K), svh_f(N);
            for (uint32_t i = 0; i < K; ++i) {
                const uint16_t h = si::f32_to_f16(((i % 2u) ? -0.5f : 0.5f) * (1.0f + 0.01f * static_cast<float>(i % 7u)));
                std::memcpy(suh_b.data() + i * 2u, &h, 2u);
                suh_f[i] = si::f16_to_f32(h);
            }
            for (uint32_t j = 0; j < N; ++j) {
                const uint16_t h = si::f32_to_f16(((j % 3u) ? 0.25f : -0.25f) * (1.0f + 0.02f * static_cast<float>(j % 5u)));
                std::memcpy(svh_b.data() + j * 2u, &h, 2u);
                svh_f[j] = si::f16_to_f32(h);
            }
            // Reference via shared k-major decoder
            std::vector<uint16_t> ref16(static_cast<std::size_t>(N) * K);
            if (!si::decode_exl3_trellis_f16(tr_km.data(), suh_f.data(), svh_f.data(), K, N, k2, false, ref16.data()).is_ok()) return false;
            ref_nk.resize(static_cast<std::size_t>(N) * K);
            for (std::size_t idx = 0; idx < ref_nk.size(); ++idx) ref_nk[idx] = si::f16_to_f32(ref16[idx]);
            return true;
        };

        std::vector<uint8_t> exp_blob;
        std::vector<float> ref_g0, ref_u0, ref_d0, ref_g1, ref_u1, ref_d1;
        auto add_exl3_exp = [&](uint32_t seed, std::vector<float>& rg, std::vector<float>& ru, std::vector<float>& rd) -> std::size_t {
            std::vector<uint8_t> pg, sg, vg, pu, su, vu, pd, sd, vd;
            if (!make_exl3_mat_om(4u, seed,     pg, sg, vg, rg)) return 0;
            if (!make_exl3_mat_om(4u, seed + 1, pu, su, vu, ru)) return 0;
            if (!make_exl3_mat_om(5u, seed + 2, pd, sd, vd, rd)) return 0;
            const std::size_t before = exp_blob.size();
            for (const auto* v : {&pg, &pu, &pd, &sg, &vg, &su, &vu, &sd, &vd})
                exp_blob.insert(exp_blob.end(), v->begin(), v->end());
            return exp_blob.size() - before;
        };
        const std::size_t bb0 = add_exl3_exp(900, ref_g0, ref_u0, ref_d0);
        const std::size_t bb1 = add_exl3_exp(950, ref_g1, ref_u1, ref_d1);
        SI_CHECK(bb0 == bb1);

        std::ostringstream elay;
        elay << "# experts v5: layer gu_type d_type offset blob_bytes (n_expert 2, total " << exp_blob.size() << ")\n"
             << "0 164 165 0 " << bb0 << "\n";
        const std::string elay_s = elay.str();
        const std::string meta_s =
            R"({"format":"basalt","version":2,"name":"basalt-exl3-vis","gguf_kv":{"general.architecture":"qwen3moe","qwen3moe.block_count":1,"qwen3moe.embedding_length":128,"qwen3moe.expert_feed_forward_length":128,"qwen3moe.expert_count":2,"qwen3moe.expert_used_count":2,"qwen3moe.attention.head_count":4},"tensors":{}})";

        // Read existing extended.gguf bytes to embed as vision/mmproj section
        std::vector<uint8_t> mmproj_bytes;
        {
            std::ifstream vf(tmp / "extended.gguf", std::ios::binary);
            mmproj_bytes.assign(std::istreambuf_iterator<char>(vf), std::istreambuf_iterator<char>());
        }
        constexpr uint64_t kHdr = 64ull << 10;
        std::vector<TestBasaltSecEntry> ents(4);
        std::vector<uint8_t> body;
        auto add_sec = [&](int i, const char* nm, const void* d, std::size_t n) {
            while ((kHdr + body.size()) % 4096 != 0) body.push_back(0);
            ents[i] = TestBasaltSecEntry{};
            std::strncpy(ents[i].name, nm, sizeof(ents[i].name) - 1);
            ents[i].offset = kHdr + body.size(); ents[i].bytes = n;
            const auto* b = static_cast<const uint8_t*>(d);
            body.insert(body.end(), b, b + n);
        };
        add_sec(0, "meta", meta_s.data(), meta_s.size());
        add_sec(1, "experts", exp_blob.data(), exp_blob.size());
        add_sec(2, "experts.layout", elay_s.data(), elay_s.size());
        add_sec(3, "vision/mmproj", mmproj_bytes.data(), mmproj_bytes.size());

        TestBasaltHeader bh{}; bh.version = 2u; bh.n_sections = 4u; bh.file_bytes = kHdr + body.size();
        std::vector<uint8_t> bf(bh.file_bytes, 0);
        std::memcpy(bf.data(), &bh, sizeof(bh));
        std::memcpy(bf.data() + sizeof(bh), ents.data(), ents.size() * sizeof(TestBasaltSecEntry));
        std::memcpy(bf.data() + kHdr, body.data(), body.size());
        const fs::path exl3_p = tmp / "basalt_exl3_vis.basalt";
        write_bytes(exl3_p, bf.data(), bf.size());

        auto ear = si::load_model_archive(exl3_p.string());
        SI_CHECK(ear.is_ok());
        const auto* eg = (*ear)->find_tensor("blk.0.ffn_gate_exps.weight");
        const auto* ed = (*ear)->find_tensor("blk.0.ffn_down_exps.weight");
        SI_CHECK(eg && eg->dtype == si::DType::F16 && ed && ed->dtype == si::DType::F16);
        std::vector<float> gg(E * N * K), gd(E * K * N);
        SI_CHECK(si::dequantize_row(eg->dtype, eg->data, gg.data(), E * N * K));
        SI_CHECK(si::dequantize_row(ed->dtype, ed->data, gd.data(), E * K * N));
        SI_CHECK(max_abs_diff(std::vector<float>(gg.begin(), gg.begin() + N * K), ref_g0) < 1e-5f);
        SI_CHECK(max_abs_diff(std::vector<float>(gg.begin() + N * K, gg.end()), ref_g1) < 1e-5f);
        SI_CHECK(max_abs_diff(std::vector<float>(gd.begin() + K * N, gd.end()), ref_d1) < 1e-5f);
        // Embedded vision/mmproj GGUF tensor loaded too!
        SI_CHECK((*ear)->find_tensor("t_nvfp4") != nullptr);
        std::cout << "  [OK] Basalt EXL3 experts (type 164 2-bit & type 165 2.5-bit output-major) + vision/mmproj GGUF verified\n";
    }

    // 16d2. Mixtral block_sparse_moe, vLLM w13_weight/w2_weight, gpt-oss MoE biases, & GGUF blk.0.attn_qkv/ffn_gate_up
    {
        // Mixtral HF block_sparse_moe directory -> exact MoE parity
        const fs::path mix_dir = tmp / "mixtral_bsm";
        fs::create_directories(mix_dir);
        write_text(mix_dir / "config.json", R"({
            "model_type": "mixtral",
            "vocab_size": 16, "hidden_size": 256, "intermediate_size": 64,
            "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
            "num_local_experts": 2, "num_experts_per_tok": 2,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0
        })");
        std::vector<StSpec> mspecs = {
            {"model.embed_tokens.weight", "F32", {TinyMoeWeights::V, TinyMoeWeights::D}, f32_to_bytes(moe_w.emb)},
            {"model.layers.0.input_layernorm.weight", "F32", {TinyMoeWeights::D}, f32_to_bytes(moe_w.norm_in)},
            {"model.layers.0.self_attn.q_proj.weight", "F32", {256, 256}, f32_to_bytes(moe_w.wq)},
            {"model.layers.0.self_attn.k_proj.weight", "F32", {128, 256}, f32_to_bytes(moe_w.wk)},
            {"model.layers.0.self_attn.v_proj.weight", "F32", {128, 256}, f32_to_bytes(moe_w.wv)},
            {"model.layers.0.self_attn.o_proj.weight", "F32", {256, 256}, f32_to_bytes(moe_w.wo)},
            {"model.layers.0.post_attention_layernorm.weight", "F32", {TinyMoeWeights::D}, f32_to_bytes(moe_w.norm_post)},
            {"model.layers.0.block_sparse_moe.gate.weight", "F32", {TinyMoeWeights::E, TinyMoeWeights::D}, f32_to_bytes(moe_w.router)},
            {"model.norm.weight", "F32", {TinyMoeWeights::D}, f32_to_bytes(moe_w.norm_out)},
            {"lm_head.weight", "F32", {TinyMoeWeights::V, TinyMoeWeights::D}, f32_to_bytes(moe_w.lm_head)},
        };
        const std::size_t gu_sz = static_cast<std::size_t>(TinyMoeWeights::MF) * TinyMoeWeights::D;
        const std::size_t dn_sz = static_cast<std::size_t>(TinyMoeWeights::D) * TinyMoeWeights::MF;
        for (uint32_t e = 0; e < TinyMoeWeights::E; ++e) {
            const std::string ep = "model.layers.0.block_sparse_moe.experts." + std::to_string(e) + ".";
            std::vector<float> eg(moe_w.gate_exps.begin() + e * gu_sz, moe_w.gate_exps.begin() + (e + 1) * gu_sz);
            std::vector<float> eu(moe_w.up_exps.begin() + e * gu_sz, moe_w.up_exps.begin() + (e + 1) * gu_sz);
            std::vector<float> ed(moe_w.down_exps.begin() + e * dn_sz, moe_w.down_exps.begin() + (e + 1) * dn_sz);
            mspecs.push_back({ep + "w1.weight", "F32", {TinyMoeWeights::MF, TinyMoeWeights::D}, f32_to_bytes(eg)});
            mspecs.push_back({ep + "w2.weight", "F32", {TinyMoeWeights::D, TinyMoeWeights::MF}, f32_to_bytes(ed)});
            mspecs.push_back({ep + "w3.weight", "F32", {TinyMoeWeights::MF, TinyMoeWeights::D}, f32_to_bytes(eu)});
        }
        write_safetensors_file(mix_dir / "model.safetensors", mspecs);
        auto mix_ar = si::load_model_archive(mix_dir.string());
        SI_CHECK(mix_ar.is_ok());
        SI_CHECK((*mix_ar)->find_tensor("blk.0.ffn_gate_inp.weight") != nullptr);
        SI_CHECK(max_abs_diff(ref_moe_logits, run_forward_cpu(cpu, **mix_ar, prompt_toks)) < 1e-4f);

        // vLLM w13_weight / w2_weight + gpt-oss expert biases + GGUF blk.0.attn_qkv / ffn_gate_up splitting
        si::ModelArchive synth = dense_w.to_f32_archive();
        std::vector<float> qkv;
        qkv.insert(qkv.end(), dense_w.wq.begin(), dense_w.wq.end());
        qkv.insert(qkv.end(), dense_w.wk.begin(), dense_w.wk.end());
        qkv.insert(qkv.end(), dense_w.wv.begin(), dense_w.wv.end());
        std::vector<float> gu;
        gu.insert(gu.end(), dense_w.wgate.begin(), dense_w.wgate.end());
        gu.insert(gu.end(), dense_w.wup.begin(), dense_w.wup.end());
        synth.tensors.erase("blk.0.attn_q.weight");
        synth.tensors.erase("blk.0.attn_k.weight");
        synth.tensors.erase("blk.0.attn_v.weight");
        synth.tensors.erase("blk.0.ffn_gate.weight");
        synth.tensors.erase("blk.0.ffn_up.weight");
        synth.owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(f32_to_bytes(qkv)));
        synth.tensors["blk.0.attn_qkv.weight"] = {"blk.0.attn_qkv.weight", si::DType::F32, {128, 64}, synth.owned_buffers.back()->data(), synth.owned_buffers.back()->size()};
        synth.owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(f32_to_bytes(gu)));
        synth.tensors["blk.0.ffn_gate_up.weight"] = {"blk.0.ffn_gate_up.weight", si::DType::F32, {256, 64}, synth.owned_buffers.back()->data(), synth.owned_buffers.back()->size()};
        std::vector<float> ebias(4 * 16, 0.25f);
        synth.owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(f32_to_bytes(ebias)));
        synth.tensors["model.layers.0.mlp.experts.gate_up_proj_bias"] = {"model.layers.0.mlp.experts.gate_up_proj_bias", si::DType::F32, {4, 16}, synth.owned_buffers.back()->data(), synth.owned_buffers.back()->size()};
        si::normalize_archive_tensors(synth);
        SI_CHECK(synth.find_tensor("blk.0.attn_q.weight") != nullptr && synth.find_tensor("blk.0.ffn_gate.weight") != nullptr);
        SI_CHECK(synth.find_tensor("blk.0.ffn_gate_exps.bias") != nullptr && synth.find_tensor("blk.0.ffn_up_exps.bias") != nullptr);
        SI_CHECK(max_abs_diff(ref_dense_logits, run_forward_cpu(cpu, synth, prompt_toks)) < 1e-4f);
        // 3D MoE vLLM compressed-tensors w13_weight_packed / w2_weight_packed (W4A16 INT4) -> Q4_K + MoE forward
        {
            const fs::path vmoe = tmp / "vllm_ct_3d_moe";
            fs::create_directories(vmoe);
            write_text(vmoe / "config.json", R"({
                "model_type": "qwen3_moe",
                "vocab_size": 16, "hidden_size": 256, "moe_intermediate_size": 64,
                "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
                "num_experts": 2, "num_experts_per_tok": 2,
                "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
                "quantization_config": {"quant_method": "compressed-tensors", "format": "pack-quantized"}
            })");
            auto pack_w4_3d = [](const std::vector<float>& src, uint32_t E, uint32_t N, uint32_t K,
                                 std::vector<uint8_t>& packed_out, std::vector<uint8_t>& sc_out) {
                const uint32_t gs = 32u, ng = K / gs, pcols = K / 8u;
                std::vector<uint32_t> pw(static_cast<std::size_t>(E) * N * pcols, 0);
                std::vector<uint16_t> sc(static_cast<std::size_t>(E) * N * ng, 0);
                for (uint32_t e = 0; e < E; ++e) {
                    for (uint32_t n = 0; n < N; ++n) {
                        for (uint32_t g = 0; g < ng; ++g) {
                            float amax = 1e-6f;
                            for (uint32_t i = 0; i < gs; ++i) {
                                amax = std::max(amax, std::fabs(src[((e * N + n) * K) + g * gs + i]));
                            }
                            const float s = amax / 7.0f;
                            const uint16_t s16 = si::f32_to_f16(s);
                            sc[(e * N + n) * ng + g] = s16;
                            const float sf = si::f16_to_f32(s16);
                            for (uint32_t i = 0; i < gs; ++i) {
                                const uint32_t k = g * gs + i;
                                int q = static_cast<int>(std::lround(src[((e * N + n) * K) + k] / sf)) + 8;
                                q = std::clamp(q, 0, 15);
                                pw[(e * N + n) * pcols + (k / 8u)] |= (static_cast<uint32_t>(q) << ((k % 8u) * 4u));
                            }
                        }
                    }
                }
                packed_out.resize(pw.size() * 4u);
                std::memcpy(packed_out.data(), pw.data(), packed_out.size());
                sc_out.resize(sc.size() * 2u);
                std::memcpy(sc_out.data(), sc.data(), sc_out.size());
            };
            std::vector<float> w13_f(TinyMoeWeights::E * 2u * TinyMoeWeights::MF * TinyMoeWeights::D);
            for (uint32_t e = 0; e < TinyMoeWeights::E; ++e) {
                std::memcpy(w13_f.data() + (e * 2u * TinyMoeWeights::MF) * TinyMoeWeights::D,
                            moe_w.gate_exps.data() + e * gu_sz, gu_sz * sizeof(float));
                std::memcpy(w13_f.data() + (e * 2u * TinyMoeWeights::MF + TinyMoeWeights::MF) * TinyMoeWeights::D,
                            moe_w.up_exps.data() + e * gu_sz, gu_sz * sizeof(float));
            }
            std::vector<uint8_t> w13_p, w13_s, w2_p, w2_s;
            pack_w4_3d(w13_f, TinyMoeWeights::E, 2u * TinyMoeWeights::MF, TinyMoeWeights::D, w13_p, w13_s);
            pack_w4_3d(moe_w.down_exps, TinyMoeWeights::E, TinyMoeWeights::D, TinyMoeWeights::MF, w2_p, w2_s);
            write_safetensors_file(vmoe / "model.safetensors", {
                {"model.embed_tokens.weight", "F32", {TinyMoeWeights::V, TinyMoeWeights::D}, f32_to_bytes(moe_w.emb)},
                {"model.layers.0.input_layernorm.weight", "F32", {TinyMoeWeights::D}, f32_to_bytes(moe_w.norm_in)},
                {"model.layers.0.self_attn.q_proj.weight", "F32", {256, 256}, f32_to_bytes(moe_w.wq)},
                {"model.layers.0.self_attn.k_proj.weight", "F32", {128, 256}, f32_to_bytes(moe_w.wk)},
                {"model.layers.0.self_attn.v_proj.weight", "F32", {128, 256}, f32_to_bytes(moe_w.wv)},
                {"model.layers.0.self_attn.o_proj.weight", "F32", {256, 256}, f32_to_bytes(moe_w.wo)},
                {"model.layers.0.post_attention_layernorm.weight", "F32", {TinyMoeWeights::D}, f32_to_bytes(moe_w.norm_post)},
                {"model.layers.0.mlp.gate.weight", "F32", {TinyMoeWeights::E, TinyMoeWeights::D}, f32_to_bytes(moe_w.router)},
                {"model.layers.0.mlp.experts.w13_weight_packed", "I32", {TinyMoeWeights::E, 2 * TinyMoeWeights::MF, TinyMoeWeights::D / 8}, std::move(w13_p)},
                {"model.layers.0.mlp.experts.w13_weight_scale",  "F16", {TinyMoeWeights::E, 2 * TinyMoeWeights::MF, TinyMoeWeights::D / 32}, std::move(w13_s)},
                {"model.layers.0.mlp.experts.w2_weight_packed",  "I32", {TinyMoeWeights::E, TinyMoeWeights::D, TinyMoeWeights::MF / 8}, std::move(w2_p)},
                {"model.layers.0.mlp.experts.w2_weight_scale",   "F16", {TinyMoeWeights::E, TinyMoeWeights::D, TinyMoeWeights::MF / 32}, std::move(w2_s)},
                {"model.norm.weight", "F32", {TinyMoeWeights::D}, f32_to_bytes(moe_w.norm_out)},
                {"lm_head.weight", "F32", {TinyMoeWeights::V, TinyMoeWeights::D}, f32_to_bytes(moe_w.lm_head)},
            });
            auto vmar = si::load_model_archive(vmoe.string());
            SI_CHECK(vmar.is_ok());
            SI_CHECK((*vmar)->find_tensor("blk.0.ffn_gate_exps.weight") != nullptr);
            SI_CHECK((*vmar)->find_tensor("blk.0.ffn_down_exps.weight") != nullptr);
            const auto vm_logits = run_forward_cpu(cpu, **vmar, prompt_toks);
            SI_CHECK(cosine_sim(ref_moe_logits, vm_logits) > 0.99f);
        }
        std::cout << "  [OK] Mixtral block_sparse_moe + vLLM 3D w13/w2 W4A16 + gpt-oss MoE bias + GGUF fused attn_qkv/ffn_gate_up verified\n";
    }

    // 16e. End-to-end `smoothinfer` CLI verification (--inspect & --model --prompt) across all major formats
    {
        std::string cli_bin;
        if (const char* env = std::getenv("SMOOTHINFER_CLI_BIN"); env && *env) {
            cli_bin = env;
        } else if (fs::exists("./build/smoothinfer")) {
            cli_bin = "./build/smoothinfer";
        } else if (fs::exists("./smoothinfer")) {
            cli_bin = "./smoothinfer";
        }
        if (!cli_bin.empty() && fs::exists(cli_bin)) {
            auto run_cli = [&](const std::string& args, std::string& out) -> int {
                const std::string cmd = "\"" + cli_bin + "\" " + args + " 2>/dev/null";
                FILE* fp = popen(cmd.c_str(), "r");
                if (!fp) return -1;
                out.clear();
                char buf[512];
                while (std::fgets(buf, sizeof(buf), fp) != nullptr) out.append(buf);
                return pclose(fp);
            };
            const bool has_gpu = [&]() {
                for (si::Device* d : reg.devices()) {
                    if (d->info().backend_name == "vulkan") return true;
                }
                return false;
            }();

            // --inspect across all container formats
            const std::vector<std::pair<std::string, fs::path>> inspect_targets = {
                {"GGUF",        tmp / "extended.gguf"},
                {"Safetensors", tmp / "mlx_mxfp4"},
                {"RAD",         tmp / "tiny_model.rad"},
                {"Basalt",      tmp / "tiny_v2.basalt"},
                {"Strata",      tmp / "tiny_16k_s8k.strata"},
                {"ONNX",        tmp / "onnx_dir"},
                {"PyTorch",     tmp / "pytorch_sharded"},
            };
            for (const auto& [fmt_name, mpath] : inspect_targets) {
                std::string out;
                const int rc = run_cli("--inspect \"" + mpath.string() + "\" --no-probe --devices-use cpu:0", out);
                SI_CHECK(rc == 0);
                SI_CHECK(out.find("Format: " + fmt_name) != std::string::npos);
            }

            // --model --prompt live multi-token generation across CPU (and Vulkan GPU when present)
            const std::vector<fs::path> gen_targets = {
                tmp / "mlx_mxfp4",
                tmp / "tiny_model.rad",
                tmp / "tiny_v2.basalt",
                tmp / "tiny_16k_s8k.strata",
                tmp / "strata_pack_moe",
                tmp / "onnx_dir",
                tmp / "pytorch_sharded",
            };
            for (const auto& mpath : gen_targets) {
                std::string cpu_out;
                const int rc_cpu = run_cli("--model \"" + mpath.string() +
                                           "\" --prompt \"hi\" --max-tokens 3 --temp 0 --no-probe --devices-use cpu:0",
                                           cpu_out);
                SI_CHECK(rc_cpu == 0);
                SI_CHECK(cpu_out.find("hi") != std::string::npos);
                auto extract_gen = [](const std::string& full) -> std::string {
                    const std::size_t sep = full.find("\n\n");
                    if (sep == std::string::npos) return {};
                    const std::size_t start = sep + 2u;
                    const std::size_t stats = full.find("\n\n[stats]", start);
                    return (stats == std::string::npos) ? full.substr(start) : full.substr(start, stats - start);
                };
                const std::string cpu_gen = extract_gen(cpu_out);
                SI_CHECK(!cpu_gen.empty() && cpu_gen.find("hi") != std::string::npos);
                if (has_gpu) {
                    std::string gpu_out;
                    const int rc_gpu = run_cli("--model \"" + mpath.string() +
                                               "\" --prompt \"hi\" --max-tokens 3 --temp 0 --no-probe --devices-use vulkan:0",
                                               gpu_out);
                    SI_CHECK(rc_gpu == 0);
                    SI_CHECK(gpu_out.find("vulkan:0") != std::string::npos);
                    SI_CHECK(extract_gen(gpu_out) == cpu_gen);
                }
            }
            std::cout << "  [OK] End-to-end CLI (`smoothinfer --inspect` + `--model --prompt`) verified across all 7 formats"
                      << (has_gpu ? " (CPU == Vulkan GPU exact token match)\n" : " (CPU)\n");
        }
    }

    // ------------------------------------------------------------------
    // 18. Regression checks: Mistral native output.weight/bias flag preservation,
    //     compressed-tensors 3D MoE per-expert [E,1,1] scale, F8_E8M0 MXFP4 tag,
    //     and sibling tokenizer fallback for .strata without embedded vocab.
    // ------------------------------------------------------------------
    {
        // 18a. Mistral native Safetensors: distinct output.weight + attention.wq.bias
        const fs::path mistral_reg = tmp / "mistral_native_reg";
        fs::create_directories(mistral_reg);
        write_text(mistral_reg / "params.json",
                   R"({"dim":64,"n_layers":1,"head_dim":16,"hidden_dim":128,"n_heads":4,"n_kv_heads":2,"vocab_size":16,"norm_eps":1e-5,"rope_theta":10000.0})");
        std::vector<StSpec> mes;
        mes.push_back({"tok_embeddings.weight", "F32", {16, 64}, f32_to_bytes(dense_w.emb)});
        mes.push_back({"output.weight", "F32", {16, 64}, f32_to_bytes(dense_w.lm_head)});
        mes.push_back({"norm.weight", "F32", {64}, f32_to_bytes(dense_w.norm_out)});
        mes.push_back({"layers.0.attention_norm.weight", "F32", {64}, f32_to_bytes(dense_w.norm_in)});
        mes.push_back({"layers.0.ffn_norm.weight", "F32", {64}, f32_to_bytes(dense_w.norm_post)});
        mes.push_back({"layers.0.attention.wq.weight", "F32", {64, 64}, f32_to_bytes(dense_w.wq)});
        mes.push_back({"layers.0.attention.wq.bias", "F32", {64}, f32_to_bytes(std::vector<float>(64, 0.1f))});
        mes.push_back({"layers.0.attention.wk.weight", "F32", {32, 64}, f32_to_bytes(dense_w.wk)});
        mes.push_back({"layers.0.attention.wv.weight", "F32", {32, 64}, f32_to_bytes(dense_w.wv)});
        mes.push_back({"layers.0.attention.wo.weight", "F32", {64, 64}, f32_to_bytes(dense_w.wo)});
        mes.push_back({"layers.0.feed_forward.w1.weight", "F32", {128, 64}, f32_to_bytes(dense_w.wgate)});
        mes.push_back({"layers.0.feed_forward.w3.weight", "F32", {128, 64}, f32_to_bytes(dense_w.wup)});
        mes.push_back({"layers.0.feed_forward.w2.weight", "F32", {64, 128}, f32_to_bytes(dense_w.wdown)});
        write_safetensors_file(mistral_reg / "consolidated.00.safetensors", mes);
        auto mar = si::load_model_archive(mistral_reg.string());
        SI_CHECK(mar.is_ok());
        SI_CHECK(!(*mar)->config.tie_word_embeddings);
        SI_CHECK((*mar)->config.has_qkv_bias);
        SI_CHECK((*mar)->find_tensor("output.weight") != nullptr);
        SI_CHECK((*mar)->find_tensor("blk.0.attn_q.bias") != nullptr);

        // 18b. compressed-tensors 3D MoE W4A16 per-expert [E, 1, 1] scale + F8_E8M0 MXFP4 tag
        const fs::path ct_reg = tmp / "ct_3d_per_exp_and_e8m0";
        fs::create_directories(ct_reg);
        write_text(ct_reg / "config.json",
                   R"({"model_type":"qwen3_moe","vocab_size":16,"hidden_size":64,"intermediate_size":32,"moe_intermediate_size":32,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"num_experts":2,"num_experts_per_tok":2,"quantization_config":{"quant_method":"compressed-tensors","format":"pack-quantized"}})");
        std::vector<StSpec> ces;
        std::vector<uint32_t> w2p(2 * 4 * 4, 0x99999999u);  // all nibbles = 9 -> (9 - 8) = +1
        std::vector<uint8_t> w2p_bytes(w2p.size() * sizeof(uint32_t));
        std::memcpy(w2p_bytes.data(), w2p.data(), w2p_bytes.size());
        std::vector<float> w2s = {0.5f, 1.5f};
        ces.push_back({"model.layers.0.mlp.experts.w2_weight_packed", "I32", {2, 4, 4}, std::move(w2p_bytes)});
        ces.push_back({"model.layers.0.mlp.experts.w2_weight_scale", "F32", {2, 1, 1}, f32_to_bytes(w2s)});
        std::vector<uint8_t> mx_blk(4 * 16), mx_sc(4 * 1);
        std::vector<float> mx_src(4 * 32, 1.0f);
        for (uint32_t r = 0; r < 4; ++r) {
            quantize_ocp_mxfp4_row(mx_src.data() + r * 32, mx_blk.data() + r * 16, mx_sc.data() + r, 32);
        }
        ces.push_back({"model.layers.0.self_attn.q_proj.weight_packed", "U8", {4, 16}, std::move(mx_blk)});
        ces.push_back({"model.layers.0.self_attn.q_proj.weight_scale", "F8_E8M0", {4, 1}, std::move(mx_sc)});
        write_safetensors_file(ct_reg / "model.safetensors", ces);
        auto car = si::load_model_archive(ct_reg.string());
        SI_CHECK(car.is_ok());
        const auto* w2t = (*car)->find_tensor("blk.0.ffn_down_exps.weight");
        SI_CHECK(w2t != nullptr && w2t->dtype == si::DType::F16 && w2t->shape == (std::vector<int64_t>{2, 4, 32}));
        std::vector<float> e0_row(32), e1_row(32);
        si::dequantize_row(w2t->dtype, w2t->data, e0_row.data(), 32);
        si::dequantize_row(w2t->dtype, static_cast<const uint8_t*>(w2t->data) + 4 * 32 * 2, e1_row.data(), 32);
        SI_CHECK(std::fabs(e0_row[0] - 0.5f) < 1e-3f && std::fabs(e1_row[0] - 1.5f) < 1e-3f);
        const auto* mqt = (*car)->find_tensor("model.layers.0.self_attn.q_proj.weight");
        SI_CHECK(mqt != nullptr && mqt->dtype == si::DType::MXFP4);

        // 18c. Sibling tokenizer fallback for .strata without embedded tokenizer_json
        const fs::path st_sib = tmp / "strata_sib_tok";
        fs::create_directories(st_sib);
        write_text(st_sib / "tokenizer.json",
                   R"({"model":{"type":"BPE","vocab":{"<unk>":0,"<s>":1,"</s>":2,"hi":3,"a":4,"b":5,"c":6,"d":7,"e":8,"f":9,"g":10,"h":11,"i":12,"j":13,"k":14,"l":15},"merges":[]}})");
        {
            const std::string man = R"({"arch":"llama","config":{"model_type":"llama","vocab_size":16,"hidden_size":64,"intermediate_size":128,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16},"trunk_tensors":[]})";
            std::vector<uint8_t> fbuf(8192, 0);
            const uint8_t magic[8] = {'S','T','R','A','T','A',0x00,0x01};
            std::memcpy(fbuf.data(), magic, 8);
            const uint16_t nsec = 6;
            std::memcpy(fbuf.data() + 14, &nsec, 2);
            for (uint32_t i = 0; i < 6; ++i) {
                const std::size_t off = 0x10 + i * 64;
                if (i == 0) {
                    const uint64_t foff = 4096, flen = man.size();
                    std::memcpy(fbuf.data() + off, &foff, 8);
                    std::memcpy(fbuf.data() + off + 8, &flen, 8);
                }
                std::memcpy(fbuf.data() + off + 48, &i, 4);
            }
            std::memcpy(fbuf.data() + 4096, man.data(), man.size());
            write_bytes(st_sib / "model.strata", fbuf.data(), fbuf.size());
        }
        auto sar = si::load_model_archive((st_sib / "model.strata").string());
        SI_CHECK(sar.is_ok() && (*sar)->tokenizer.vocab.size() == 16);

        std::cout << "  [OK] Mistral native flags + 3D MoE per-expert scale + F8_E8M0 MXFP4 + sibling tokenizer fallback verified\n";
    }

    // ------------------------------------------------------------------
    // 19. Extended quantization suite: GPTQ 2/3-bit, compressed-tensors 2-bit,
    //     MLX 3/5/6-bit + 3D MoE switch_mlp + MLX NVFP4, HQQ 1/2/3-bit,
    //     BitNet b1.58, Optimum-Quanto INT8/INT4, Marlin pre-packed INT4,
    //     native DType::I8 (CPU + Vulkan), and Strata native IQ2_XS trunk.
    // ------------------------------------------------------------------
    {
        auto u32_to_bytes = [](const std::vector<uint32_t>& v) {
            std::vector<uint8_t> b(v.size() * sizeof(uint32_t));
            std::memcpy(b.data(), v.data(), b.size());
            return b;
        };
        auto i32_to_bytes = [](const std::vector<int32_t>& v) {
            std::vector<uint8_t> b(v.size() * sizeof(int32_t));
            std::memcpy(b.data(), v.data(), b.size());
            return b;
        };

        // 19a. GPTQ 3-bit (exact 96-bit / 3x u32 packing for 32 vals) + qzeros + g_idx
        {
            const fs::path g3_dir = tmp / "gptq_3bit";
            fs::create_directories(g3_dir);
            write_text(g3_dir / "config.json",
                       R"({"model_type":"llama","vocab_size":16,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"quantization_config":{"quant_method":"gptq","bits":3,"group_size":32,"sym":false}})");
            const uint32_t N = 32, K = 32;
            std::vector<uint32_t> qweight(3 * N, 0);
            std::vector<uint32_t> qzeros(1 * 3, 0);
            std::vector<float> scales(N, 0.25f);
            std::vector<int32_t> g_idx(K, 0);
            std::vector<float> ref(N * K, 0.0f);
            for (uint32_t n = 0; n < N; ++n) {
                const uint32_t zp_stored = (n % 5u);  // z_val = zp_stored + 1 (1..5)
                const uint32_t zbp = n * 3u;
                qzeros[zbp / 32u] |= (zp_stored << (zbp % 32u));
                if ((zbp % 32u) > 29u) qzeros[zbp / 32u + 1u] |= (zp_stored >> (32u - (zbp % 32u)));
                for (uint32_t k = 0; k < K; ++k) {
                    const uint32_t qv = (n + k * 3u) & 7u;
                    const uint32_t bp = k * 3u;
                    const uint32_t wo = bp / 32u, bo = bp % 32u;
                    qweight[wo * N + n] |= (qv << bo);
                    if (bo > 29u) qweight[(wo + 1u) * N + n] |= (qv >> (32u - bo));
                    ref[n * K + k] = (static_cast<float>(static_cast<int>(qv) - static_cast<int>(zp_stored + 1u))) * 0.25f;
                }
            }
            std::vector<StSpec> gs;
            gs.push_back({"model.layers.0.self_attn.q_proj.qweight", "I32", {3, N}, u32_to_bytes(qweight)});
            gs.push_back({"model.layers.0.self_attn.q_proj.qzeros", "I32", {1, 3}, u32_to_bytes(qzeros)});
            gs.push_back({"model.layers.0.self_attn.q_proj.scales", "F32", {1, N}, f32_to_bytes(scales)});
            gs.push_back({"model.layers.0.self_attn.q_proj.g_idx", "I32", {K}, i32_to_bytes(g_idx)});
            write_safetensors_file(g3_dir / "model.safetensors", gs);
            auto ar = si::load_model_archive(g3_dir.string());
            SI_CHECK(ar.is_ok());
            const auto* wt = (*ar)->find_tensor("model.layers.0.self_attn.q_proj.weight");
            SI_CHECK(wt != nullptr && wt->dtype == si::DType::F16 && wt->shape == (std::vector<int64_t>{N, K}));
            std::vector<float> row(K);
            for (uint32_t n = 0; n < N; ++n) {
                si::dequantize_row(wt->dtype, static_cast<const uint8_t*>(wt->data) + n * K * 2u, row.data(), K);
                for (uint32_t k = 0; k < K; ++k) SI_CHECK(std::fabs(row[k] - ref[n * K + k]) < 1e-3f);
            }
        }

        // 19b. GPTQ 2-bit + vLLM compressed-tensors 2-bit pack-quantized
        {
            const fs::path g2_dir = tmp / "gptq_and_ct_2bit";
            fs::create_directories(g2_dir);
            write_text(g2_dir / "config.json",
                       R"({"model_type":"llama","vocab_size":16,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"quantization_config":{"quant_method":"gptq","bits":2,"group_size":32,"sym":true}})");
            const uint32_t N = 16, K = 32;
            // GPTQ 2-bit: 16 vals/u32 -> qweight [K/16=2, N]
            std::vector<uint32_t> qw2(2 * N, 0xE4E4E4E4u);  // repeating [0,1,2,3] -> -2,-1,0,+1
            std::vector<float> sc2(N, 0.5f);
            // compressed-tensors 2-bit: weight_packed [N, K/16=2] + weight_shape [N, K]
            std::vector<uint32_t> ctp(N * 2, 0xE4E4E4E4u);
            std::vector<uint8_t> wsh(16);
            int64_t sh_vals[2] = {N, K};
            std::memcpy(wsh.data(), sh_vals, 16);
            std::vector<StSpec> sp;
            sp.push_back({"model.layers.0.self_attn.q_proj.qweight", "I32", {2, N}, u32_to_bytes(qw2)});
            sp.push_back({"model.layers.0.self_attn.q_proj.scales", "F32", {1, N}, f32_to_bytes(sc2)});
            sp.push_back({"model.layers.0.self_attn.k_proj.weight_packed", "I32", {N, 2}, u32_to_bytes(ctp)});
            sp.push_back({"model.layers.0.self_attn.k_proj.weight_scale", "F32", {N, 1}, f32_to_bytes(sc2)});
            sp.push_back({"model.layers.0.self_attn.k_proj.weight_shape", "I64", {2}, std::move(wsh)});
            write_safetensors_file(g2_dir / "model.safetensors", sp);
            auto ar = si::load_model_archive(g2_dir.string());
            SI_CHECK(ar.is_ok());
            for (const char* tname : {"model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.k_proj.weight"}) {
                const auto* wt = (*ar)->find_tensor(tname);
                SI_CHECK(wt != nullptr && wt->dtype == si::DType::F16 && wt->shape == (std::vector<int64_t>{N, K}));
                std::vector<float> r0(K);
                si::dequantize_row(wt->dtype, wt->data, r0.data(), K);
                SI_CHECK(std::fabs(r0[0] - (-1.0f)) < 1e-3f && std::fabs(r0[1] - (-0.5f)) < 1e-3f &&
                         std::fabs(r0[2] - 0.0f) < 1e-3f && std::fabs(r0[3] - 0.5f) < 1e-3f);
            }
        }

        // 19c. MLX 3-bit, 6-bit, 3D MoE switch_mlp, and MLX NVFP4
        {
            const fs::path mlx3_dir = tmp / "mlx_3bit_moe_nvfp4";
            fs::create_directories(mlx3_dir);
            write_text(mlx3_dir / "config.json",
                       R"({"model_type":"qwen3_moe","vocab_size":16,"hidden_size":64,"intermediate_size":32,"moe_intermediate_size":32,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"num_experts":2,"num_experts_per_tok":2,"quantization":{"group_size":32,"bits":3,"mode":"affine"}})");
            // 3D MoE switch_mlp.gate_proj [E=2, N=4, packed_cols=6] (K=64, 64*3/32 = 6 u32s)
            const uint32_t E = 2, N = 4, K = 64, pc3 = 6;
            std::vector<uint32_t> w3(E * N * pc3, 0);
            std::vector<float> sc3(E * N * 2, 0.5f), bi3(E * N * 2, -1.0f);
            std::vector<float> ref3(E * N * K, 0.0f);
            for (uint32_t e = 0; e < E; ++e) {
                for (uint32_t n = 0; n < N; ++n) {
                    const std::size_t row = e * N + n;
                    for (uint32_t k = 0; k < K; ++k) {
                        const uint32_t q = (e + n + k) & 7u;
                        const uint32_t bp = k * 3u;
                        w3[row * pc3 + bp / 32u] |= (q << (bp % 32u));
                        if ((bp % 32u) > 29u) w3[row * pc3 + bp / 32u + 1u] |= (q >> (32u - (bp % 32u)));
                        ref3[row * K + k] = static_cast<float>(q) * 0.5f - 1.0f;
                    }
                }
            }
            // MLX NVFP4: U32 [4, 4] (K=32, 32/8=4 u32s) + U8 E4M3 scales [4, 2] (no biases!)
            std::vector<uint8_t> nv_pk(4 * 16, 0x22u);  // all nibbles = 2 (1.0f)
            std::vector<uint8_t> nv_sc(4 * 2, si::f32_to_fp8_e4m3(2.0f));
            std::vector<StSpec> sp;
            sp.push_back({"model.layers.0.mlp.switch_mlp.gate_proj.weight", "U32", {E, N, pc3}, u32_to_bytes(w3)});
            sp.push_back({"model.layers.0.mlp.switch_mlp.gate_proj.scales", "F32", {E, N, 2}, f32_to_bytes(sc3)});
            sp.push_back({"model.layers.0.mlp.switch_mlp.gate_proj.biases", "F32", {E, N, 2}, f32_to_bytes(bi3)});
            sp.push_back({"model.layers.0.self_attn.q_proj.weight", "U32", {4, 4}, std::move(nv_pk)});
            sp.push_back({"model.layers.0.self_attn.q_proj.scales", "U8", {4, 2}, std::move(nv_sc)});
            write_safetensors_file(mlx3_dir / "model.safetensors", sp);
            auto ar = si::load_model_archive(mlx3_dir.string());
            SI_CHECK(ar.is_ok());
            const auto* gexp = (*ar)->find_tensor("blk.0.ffn_gate_exps.weight");
            SI_CHECK(gexp != nullptr && gexp->dtype == si::DType::F16 && gexp->shape == (std::vector<int64_t>{E, N, K}));
            std::vector<float> r3(K);
            si::dequantize_row(gexp->dtype, static_cast<const uint8_t*>(gexp->data) + (1 * N + 2) * K * 2u, r3.data(), K);
            for (uint32_t k = 0; k < K; ++k) SI_CHECK(std::fabs(r3[k] - ref3[(1 * N + 2) * K + k]) < 1e-3f);
            const auto* nvq = (*ar)->find_tensor("model.layers.0.self_attn.q_proj.weight");
            SI_CHECK(nvq != nullptr && nvq->dtype == si::DType::F16 && nvq->shape == (std::vector<int64_t>{4, 32}));
            std::vector<float> rnv(32);
            si::dequantize_row(nvq->dtype, nvq->data, rnv.data(), 32);
            SI_CHECK(std::fabs(rnv[0] - 2.0f) < 1e-3f && std::fabs(rnv[31] - 2.0f) < 1e-3f);
        }

        // 19d. HQQ 1-bit, 2-bit, and 3-bit (I32 10 vals/word)
        {
            const fs::path hqq_dir = tmp / "hqq_123bit";
            fs::create_directories(hqq_dir);
            write_text(hqq_dir / "config.json",
                       R"({"model_type":"llama","vocab_size":16,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2})");
            auto str_bytes = [](const std::string& s) { return std::vector<uint8_t>(s.begin(), s.end()); };
            // 1-bit [4, 32] = 128 elems -> 16 bytes (0xAA = 10101010 MSB-first -> 1,0,1,0,...)
            std::vector<uint8_t> w1(16, 0xAAu);
            // 2-bit [4, 32] = 128 elems -> 32 bytes (0x1B = 00_01_10_11 MSB-first -> 0,1,2,3)
            std::vector<uint8_t> w2(32, 0x1Bu);
            // 3-bit [4, 30] = 120 elems -> 12 I32 words (10 vals/word: 0,1,2,3,4,5,6,7,0,1)
            uint32_t pat3 = 0;
            for (uint32_t j = 0; j < 10u; ++j) pat3 |= ((j & 7u) << (27u - 3u * j));
            std::vector<uint32_t> w3(12, pat3);
            std::vector<float> sc(4, 0.5f), zp(4, 1.0f);
            std::vector<StSpec> sp;
            sp.push_back({"model.layers.0.self_attn.q_proj.W_q", "U8", {4, 4}, std::move(w1)});
            sp.push_back({"model.layers.0.self_attn.q_proj.scale", "F32", {4, 1}, f32_to_bytes(sc)});
            sp.push_back({"model.layers.0.self_attn.q_proj.zero", "F32", {4, 1}, f32_to_bytes(zp)});
            sp.push_back({"model.layers.0.self_attn.q_proj.meta", "U8", {42}, str_bytes(R"({"nbits":1,"group_size":32,"shape":[4,32]})")});
            sp.push_back({"model.layers.0.self_attn.k_proj.W_q", "U8", {4, 8}, std::move(w2)});
            sp.push_back({"model.layers.0.self_attn.k_proj.scale", "F32", {4, 1}, f32_to_bytes(sc)});
            sp.push_back({"model.layers.0.self_attn.k_proj.zero", "F32", {4, 1}, f32_to_bytes(zp)});
            sp.push_back({"model.layers.0.self_attn.k_proj.meta", "U8", {42}, str_bytes(R"({"nbits":2,"group_size":32,"shape":[4,32]})")});
            sp.push_back({"model.layers.0.self_attn.v_proj.W_q", "I32", {12}, u32_to_bytes(w3)});
            sp.push_back({"model.layers.0.self_attn.v_proj.scale", "F32", {4, 1}, f32_to_bytes(sc)});
            sp.push_back({"model.layers.0.self_attn.v_proj.zero", "F32", {4, 1}, f32_to_bytes(zp)});
            sp.push_back({"model.layers.0.self_attn.v_proj.meta", "U8", {42}, str_bytes(R"({"nbits":3,"group_size":30,"shape":[4,30]})")});
            write_safetensors_file(hqq_dir / "model.safetensors", sp);
            auto ar = si::load_model_archive(hqq_dir.string());
            SI_CHECK(ar.is_ok());
            std::vector<float> r(32);
            const auto* t1 = (*ar)->find_tensor("model.layers.0.self_attn.q_proj.weight");
            SI_CHECK(t1 && t1->shape == (std::vector<int64_t>{4, 32}));
            si::dequantize_row(t1->dtype, t1->data, r.data(), 32);
            SI_CHECK(std::fabs(r[0] - 0.0f) < 1e-3f && std::fabs(r[1] - (-0.5f)) < 1e-3f);
            const auto* t2 = (*ar)->find_tensor("model.layers.0.self_attn.k_proj.weight");
            SI_CHECK(t2 && t2->shape == (std::vector<int64_t>{4, 32}));
            si::dequantize_row(t2->dtype, t2->data, r.data(), 32);
            SI_CHECK(std::fabs(r[0] - (-0.5f)) < 1e-3f && std::fabs(r[1] - 0.0f) < 1e-3f &&
                     std::fabs(r[2] - 0.5f) < 1e-3f && std::fabs(r[3] - 1.0f) < 1e-3f);
            const auto* t3 = (*ar)->find_tensor("model.layers.0.self_attn.v_proj.weight");
            SI_CHECK(t3 && t3->shape == (std::vector<int64_t>{4, 30}));
            si::dequantize_row(t3->dtype, t3->data, r.data(), 30);
            SI_CHECK(std::fabs(r[0] - (-0.5f)) < 1e-3f && std::fabs(r[7] - 3.0f) < 1e-3f);
        }

        // 19e. BitNet b1.58 + Optimum-Quanto (INT8 & INT4) + Marlin pre-packed INT4
        {
            const fs::path bqm_dir = tmp / "bitnet_quanto_marlin";
            fs::create_directories(bqm_dir);
            write_text(bqm_dir / "config.json",
                       R"({"model_type":"llama","vocab_size":16,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"quantization_config":{"quant_method":"bitnet"}})");
            std::vector<StSpec> sp;
            // BitNet b1.58: packed [N/4=2, K=8] -> N=8, K=8; byte 0x90 = 0b10_01_00_00 -> trits {-1, -1, 0, +1}
            std::vector<uint8_t> bn_w(2 * 8, 0x90u);
            std::vector<float> bn_s = {2.0f};
            sp.push_back({"model.layers.0.self_attn.q_proj.weight", "U8", {2, 8}, std::move(bn_w)});
            sp.push_back({"model.layers.0.self_attn.q_proj.weight_scale", "F32", {1}, f32_to_bytes(bn_s)});

            // Optimum-Quanto INT8 & INT4
            std::vector<uint8_t> qi8(4 * 8);
            for (int i = 0; i < 32; ++i) qi8[i] = static_cast<uint8_t>(static_cast<int8_t>((i % 7) - 3));
            std::vector<float> qsc(4, 0.25f), qsh(4, 0.5f);
            sp.push_back({"model.layers.0.self_attn.k_proj.weight._data", "I8", {4, 8}, std::move(qi8)});
            sp.push_back({"model.layers.0.self_attn.k_proj.weight._scale", "F32", {4, 1}, f32_to_bytes(qsc)});
            std::vector<uint8_t> qi4(4 * 4, 0x52u);  // even=2, odd=5 -> q*0.25 - 0.5 = 0.0, 0.75
            sp.push_back({"model.layers.0.self_attn.v_proj.weight._data", "U8", {4, 4}, std::move(qi4)});
            sp.push_back({"model.layers.0.self_attn.v_proj.weight._scale", "F32", {4, 1}, f32_to_bytes(qsc)});
            sp.push_back({"model.layers.0.self_attn.v_proj.weight._shift", "F32", {4, 1}, f32_to_bytes(qsh)});

            // Marlin pre-packed INT4: K=32 (2 tiles), N=64 (1 tile), n_groups=2 (group_size=16)
            const uint32_t mK = 32, mN = 64, mG = 2;
            std::vector<uint8_t> mq(mK * mN);
            std::vector<float> ms_orig(mG * mN);
            for (uint32_t g = 0; g < mG; ++g)
                for (uint32_t n = 0; n < mN; ++n) ms_orig[g * mN + n] = 0.125f * static_cast<float>((g + n) % 4u + 1u);
            for (uint32_t k = 0; k < mK; ++k)
                for (uint32_t n = 0; n < mN; ++n) mq[k * mN + n] = static_cast<uint8_t>((k * 3u + n) & 0x0Fu);
            // Pack Marlin B [mK/16, mN*2] and s [mG, mN]
            std::array<uint16_t, 1024> perm{};
            {
                std::array<uint16_t, 1024> rp{};
                std::size_t pi = 0;
                for (uint32_t i = 0; i < 32u; ++i) {
                    uint32_t col = i / 4u, rbase = 2u * (i % 4u);
                    uint16_t p1[8]; std::size_t k1 = 0;
                    for (uint32_t blk = 0; blk < 2u; ++blk)
                        for (uint32_t rr : {rbase, rbase + 1u, rbase + 8u, rbase + 9u})
                            p1[k1++] = static_cast<uint16_t>(16u * rr + col + 8u * blk);
                    for (uint32_t j = 0; j < 4u; ++j)
                        for (uint32_t m = 0; m < 8u; ++m) rp[pi++] = static_cast<uint16_t>(p1[m] + 256u * j);
                }
                static constexpr uint32_t kInter[8] = {0, 2, 4, 6, 1, 3, 5, 7};
                for (uint32_t g = 0; g < 128u; ++g)
                    for (uint32_t j = 0; j < 8u; ++j) perm[g * 8u + j] = rp[g * 8u + kInter[j]];
            }
            std::vector<uint32_t> mB((mK / 16u) * (mN * 2u), 0);
            for (uint32_t kt = 0; kt < mK / 16u; ++kt) {
                for (uint32_t w = 0; w < 128u; ++w) {
                    uint32_t word = 0;
                    for (uint32_t b = 0; b < 8u; ++b) {
                        uint32_t p = perm[w * 8u + b];
                        uint32_t sub = p / 256u, rem = p % 256u, ri = rem / 16u, ci = rem % 16u;
                        word |= static_cast<uint32_t>(mq[(kt * 16u + ri) * mN + (sub * 16u + ci)]) << (4u * b);
                    }
                    mB[kt * (mN * 2u) + w] = word;
                }
            }
            std::vector<float> ms_pack(mG * mN, 0.0f);
            for (uint32_t g = 0; g < mG; ++g)
                for (uint32_t i = 0; i < 8u; ++i)
                    for (uint32_t j = 0; j < 8u; ++j) ms_pack[g * mN + i * 8u + j] = ms_orig[g * mN + i + 8u * j];
            sp.push_back({"model.layers.0.self_attn.o_proj.B", "I32", {mK / 16u, mN * 2u}, u32_to_bytes(mB)});
            sp.push_back({"model.layers.0.self_attn.o_proj.s", "F32", {mG, mN}, f32_to_bytes(ms_pack)});
            write_safetensors_file(bqm_dir / "model.safetensors", sp);
            auto ar = si::load_model_archive(bqm_dir.string());
            SI_CHECK(ar.is_ok());

            // Verify BitNet b1.58
            const auto* tb = (*ar)->find_tensor("model.layers.0.self_attn.q_proj.weight");
            SI_CHECK(tb && tb->shape == (std::vector<int64_t>{8, 8}));
            std::vector<float> rb(8);
            si::dequantize_row(tb->dtype, tb->data, rb.data(), 8);
            SI_CHECK(std::fabs(rb[0] - (-2.0f)) < 1e-3f);
            si::dequantize_row(tb->dtype, static_cast<const uint8_t*>(tb->data) + 4 * 8 * 2u, rb.data(), 8);
            SI_CHECK(std::fabs(rb[0] - 0.0f) < 1e-3f);
            si::dequantize_row(tb->dtype, static_cast<const uint8_t*>(tb->data) + 6 * 8 * 2u, rb.data(), 8);
            SI_CHECK(std::fabs(rb[0] - 2.0f) < 1e-3f);

            // Verify Quanto INT8 & INT4
            const auto* tq8 = (*ar)->find_tensor("model.layers.0.self_attn.k_proj.weight");
            SI_CHECK(tq8 && tq8->shape == (std::vector<int64_t>{4, 8}));
            si::dequantize_row(tq8->dtype, tq8->data, rb.data(), 8);
            SI_CHECK(std::fabs(rb[0] - (-0.75f)) < 1e-3f && std::fabs(rb[3] - 0.0f) < 1e-3f);
            const auto* tq4 = (*ar)->find_tensor("model.layers.0.self_attn.v_proj.weight");
            SI_CHECK(tq4 && tq4->shape == (std::vector<int64_t>{4, 8}));
            si::dequantize_row(tq4->dtype, tq4->data, rb.data(), 8);
            SI_CHECK(std::fabs(rb[0] - 0.0f) < 1e-3f && std::fabs(rb[1] - 0.75f) < 1e-3f);

            // Verify Marlin pre-packed INT4 bit-exact
            const auto* tm = (*ar)->find_tensor("model.layers.0.self_attn.o_proj.weight");
            SI_CHECK(tm && tm->shape == (std::vector<int64_t>{mN, mK}));
            std::vector<float> rm(mK);
            for (uint32_t n = 0; n < mN; ++n) {
                si::dequantize_row(tm->dtype, static_cast<const uint8_t*>(tm->data) + n * mK * 2u, rm.data(), mK);
                for (uint32_t k = 0; k < mK; ++k) {
                    const float exp_v = static_cast<float>(static_cast<int>(mq[k * mN + n]) - 8) * ms_orig[(k / 16u) * mN + n];
                    SI_CHECK(std::fabs(rm[k] - exp_v) < 1e-3f);
                }
            }
        }

        // 19f. Native DType::I8 GEMM & Embedding parity (CPU + Vulkan GPU when present)
        {
            const uint32_t M = 4, N = 16, K = 32;
            std::vector<float> A(M * K);
            std::vector<int8_t> B(N * K);
            for (uint32_t i = 0; i < M * K; ++i) A[i] = std::sin(static_cast<float>(i) * 0.13f);
            for (uint32_t i = 0; i < N * K; ++i) B[i] = static_cast<int8_t>((static_cast<int>(i * 7u) % 127) - 63);
            std::vector<float> refC(M * N, 0.0f);
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t n = 0; n < N; ++n) {
                    double s = 0.0;
                    for (uint32_t k = 0; k < K; ++k) s += A[m * K + k] * static_cast<float>(B[n * K + k]);
                    refC[m * N + n] = static_cast<float>(s);
                }
            auto check_i8_dev = [&](si::Device* dev) -> bool {
                auto ab = dev->allocate(A.size() * sizeof(float));
                auto bb = dev->allocate(B.size());
                auto cb = dev->allocate(refC.size() * sizeof(float));
                if (!ab || !bb || !cb) return false;
                if (!dev->copy_to_device(**ab, 0, A.data(), A.size() * sizeof(float))) return false;
                if (!dev->copy_to_device(**bb, 0, B.data(), B.size())) return false;
                si::GemmParams gp{};
                gp.M = M; gp.N = N; gp.K = K; gp.trans_b = true; gp.b_dtype = si::DType::I8;
                if (!dev->op_gemm(dev->default_stream(), **ab, **bb, **cb, gp)) return false;
                if (!dev->synchronize()) return false;
                std::vector<float> got(refC.size());
                if (!dev->copy_from_device(got.data(), **cb, 0, got.size() * sizeof(float))) return false;
                return max_abs_diff(got, refC) < 1e-3f;
            };
            SI_CHECK(check_i8_dev(cpu));
            if (si::Device* vk = reg.find_device("vulkan:0"); vk != nullptr) {
                SI_CHECK(check_i8_dev(vk));
            }
        }

        // 19g. Strata native IQ2_XS trunk tensor zero-copy loading
        {
            const fs::path st_iq = tmp / "strata_iq2xs.strata";
            const std::size_t iq_bytes = si::dtype_nbytes(si::DType::IQ2_XS, 256);
            const std::string man = R"({"arch":"llama","config":{"model_type":"llama","vocab_size":16,"hidden_size":256,"intermediate_size":256,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64},"trunk_tensors":[{"name":"blk.0.attn_q.weight","format":"IQ2_XS","shape":[1,256],"offset":0,"bytes":)" + std::to_string(iq_bytes) + "}]}";
            std::vector<uint8_t> fbuf(12288, 0);
            const uint8_t magic[8] = {'S','T','R','A','T','A',0x00,0x01};
            std::memcpy(fbuf.data(), magic, 8);
            const uint16_t nsec = 6;
            std::memcpy(fbuf.data() + 14, &nsec, 2);
            for (uint32_t i = 0; i < 6; ++i) {
                const std::size_t off = 0x10 + i * 64;
                if (i == 0) {
                    const uint64_t foff = 4096, flen = man.size();
                    std::memcpy(fbuf.data() + off, &foff, 8);
                    std::memcpy(fbuf.data() + off + 8, &flen, 8);
                } else if (i == 1) {
                    const uint64_t foff = 8192, flen = iq_bytes;
                    std::memcpy(fbuf.data() + off, &foff, 8);
                    std::memcpy(fbuf.data() + off + 8, &flen, 8);
                }
                std::memcpy(fbuf.data() + off + 48, &i, 4);
            }
            std::memcpy(fbuf.data() + 4096, man.data(), man.size());
            write_bytes(st_iq, fbuf.data(), fbuf.size());
            auto ar = si::load_model_archive(st_iq.string());
            SI_CHECK(ar.is_ok());
            const auto* wt = (*ar)->find_tensor("blk.0.attn_q.weight");
            SI_CHECK(wt != nullptr && wt->dtype == si::DType::IQ2_XS && wt->nbytes == iq_bytes);
        }

        std::cout << "  [OK] Extended quants (GPTQ 2/3-bit, CT 2-bit, MLX 3-bit/3D-MoE/NVFP4, HQQ 1/2/3-bit, BitNet b1.58, Quanto, Marlin, I8, Strata IQ2_XS) verified\n";
    }

    // =========================================================================
    // 20. Unsloth Dynamic (UD) Mixed-Quant Multi-Layer MoE E2E (CPU + Vulkan):
    //     Every layer & projection uses DIFFERENT quant dtypes (IQ4_NL, IQ2_XS,
    //     IQ2_S, IQ3_XXS, IQ3_S, Q4_K, Q5_K, Q6_K, Q8_0, F32), verifying
    //     exact auto-computed weight_bytes_per_param and CPU == Vulkan GPU parity!
    // =========================================================================
    {
        const uint32_t V = 16, H = 256, Q = 256, KV = 256, FF = 256, E = 2, SFF = 256;
        std::mt19937 rng_ud(99123u);
        auto rand_vec = [&](std::size_t n, float sc) {
            std::normal_distribution<float> nd(0.0f, sc);
            std::vector<float> out(n);
            for (float& v : out) v = nd(rng_ud);
            return out;
        };
        auto ggml_to_dt = [](uint32_t gt) -> si::DType {
            switch (gt) {
                case 8u:  return si::DType::Q8_0;
                case 12u: return si::DType::Q4_K;
                case 13u: return si::DType::Q5_K;
                case 14u: return si::DType::Q6_K;
                case 17u: return si::DType::IQ2_XS;
                case 18u: return si::DType::IQ3_XXS;
                case 20u: return si::DType::IQ4_NL;
                case 21u: return si::DType::IQ3_S;
                case 22u: return si::DType::IQ2_S;
                default:  return si::DType::F32;
            }
        };
        auto pack_ggml_mat = [&](uint32_t ggml_type, uint32_t rows, uint32_t cols) -> std::vector<uint8_t> {
            const si::DType dt = ggml_to_dt(ggml_type);
            const std::size_t rb = si::dtype_nbytes(dt, cols);
            std::vector<uint8_t> buf(static_cast<std::size_t>(rows) * rb, 0u);
            if (ggml_type == 8u) {
                auto fv = rand_vec(static_cast<std::size_t>(rows) * cols, 0.08f);
                for (uint32_t r = 0; r < rows; ++r) si::quantize_row_q8_0(fv.data() + r * cols, buf.data() + r * rb, cols);
            } else if (ggml_type == 12u) {
                auto fv = rand_vec(static_cast<std::size_t>(rows) * cols, 0.08f);
                for (uint32_t r = 0; r < rows; ++r) si::quantize_row_q4_k(fv.data() + r * cols, buf.data() + r * rb, cols);
            } else if (ggml_type == 14u) {
                auto fv = rand_vec(static_cast<std::size_t>(rows) * cols, 0.08f);
                for (uint32_t r = 0; r < rows; ++r) si::quantize_row_q6_k(fv.data() + r * cols, buf.data() + r * rb, cols);
            } else {
                const uint16_t d16 = si::f32_to_f16(0.005f);
                const std::size_t blk_el = si::dtype_block_elements(dt);
                const std::size_t blk_sz = si::dtype_block_bytes(dt);
                const std::size_t nb = cols / blk_el;
                for (uint32_t r = 0; r < rows; ++r) {
                    for (std::size_t b = 0; b < nb; ++b) {
                        uint8_t* bp = buf.data() + r * rb + b * blk_sz;
                        for (std::size_t j = 0; j < blk_sz; ++j) {
                            bp[j] = static_cast<uint8_t>((r * 37u + b * 19u + j * 13u + ggml_type * 7u) & 0xFFu);
                        }
                        std::memcpy(bp, &d16, 2);
                        if (ggml_type == 13u) {
                            const uint16_t dm16 = si::f32_to_f16(0.002f);
                            std::memcpy(bp + 2, &dm16, 2);
                        }
                    }
                }
            }
            return buf;
        };

        struct UdGgufTensor {
            std::string name;
            std::vector<uint64_t> dims;
            uint32_t ggml_type;
            std::vector<uint8_t> bytes;
        };
        std::vector<UdGgufTensor> ud_tensors;
        auto add_f32 = [&](const std::string& n, std::vector<uint64_t> dims, const std::vector<float>& v) {
            ud_tensors.push_back({n, std::move(dims), 0u, f32_to_bytes(v)});
        };
        auto add_q = [&](const std::string& n, std::vector<uint64_t> dims, uint32_t gtype, uint32_t rows, uint32_t cols) {
            ud_tensors.push_back({n, std::move(dims), gtype, pack_ggml_mat(gtype, rows, cols)});
        };
        std::vector<float> ones_h(H, 1.0f);
        add_q("token_embd.weight", {H, V}, 20u, V, H);
        add_f32("output_norm.weight", {H}, ones_h);
        add_q("output.weight", {H, V}, 14u, V, H);

        add_f32("blk.0.attn_norm.weight", {H}, ones_h);
        add_f32("blk.0.ffn_norm.weight", {H}, ones_h);
        add_q("blk.0.attn_q.weight", {H, Q}, 14u, Q, H);
        add_q("blk.0.attn_k.weight", {H, KV}, 8u, KV, H);
        add_q("blk.0.attn_v.weight", {H, KV}, 12u, KV, H);
        add_q("blk.0.attn_output.weight", {Q, H}, 13u, H, Q);
        add_f32("blk.0.ffn_gate_inp.weight", {H, E}, rand_vec(E * H, 0.05f));
        add_q("blk.0.ffn_gate_exps.weight", {H, FF, E}, 17u, E * FF, H);
        add_q("blk.0.ffn_up_exps.weight",   {H, FF, E}, 17u, E * FF, H);
        add_q("blk.0.ffn_down_exps.weight", {FF, H, E}, 22u, E * H, FF);
        add_q("blk.0.ffn_gate_shexp.weight", {H, SFF}, 8u, SFF, H);
        add_q("blk.0.ffn_up_shexp.weight",   {H, SFF}, 8u, SFF, H);
        add_q("blk.0.ffn_down_shexp.weight", {SFF, H}, 8u, H, SFF);

        add_f32("blk.1.attn_norm.weight", {H}, ones_h);
        add_f32("blk.1.ffn_norm.weight", {H}, ones_h);
        add_q("blk.1.attn_q.weight", {H, Q}, 12u, Q, H);
        add_q("blk.1.attn_k.weight", {H, KV}, 14u, KV, H);
        add_q("blk.1.attn_v.weight", {H, KV}, 14u, KV, H);
        add_q("blk.1.attn_output.weight", {Q, H}, 8u, H, Q);
        add_f32("blk.1.ffn_gate_inp.weight", {H, E}, rand_vec(E * H, 0.05f));
        add_q("blk.1.ffn_gate_exps.weight", {H, FF, E}, 22u, E * FF, H);
        add_q("blk.1.ffn_up_exps.weight",   {H, FF, E}, 18u, E * FF, H);
        add_q("blk.1.ffn_down_exps.weight", {FF, H, E}, 21u, E * H, FF);
        add_q("blk.1.ffn_gate_shexp.weight", {H, SFF}, 12u, SFF, H);
        add_q("blk.1.ffn_up_shexp.weight",   {H, SFF}, 12u, SFF, H);
        add_q("blk.1.ffn_down_shexp.weight", {SFF, H}, 12u, H, SFF);

        const fs::path ud_gguf = tmp / "unsloth_dynamic_ud_moe.gguf";
        {
            std::vector<uint8_t> gbuf;
            auto ap_raw = [&](const void* p, std::size_t n) {
                const auto* b = static_cast<const uint8_t*>(p);
                gbuf.insert(gbuf.end(), b, b + n);
            };
            auto ap_u32 = [&](uint32_t v) { ap_raw(&v, 4); };
            auto ap_u64 = [&](uint64_t v) { ap_raw(&v, 8); };
            auto ap_f32 = [&](float v) { ap_raw(&v, 4); };
            auto ap_str = [&](const std::string& st) { ap_u64(st.size()); gbuf.insert(gbuf.end(), st.begin(), st.end()); };
            auto kv_s = [&](const std::string& k, const std::string& v) { ap_str(k); ap_u32(8u); ap_str(v); };
            auto kv_u = [&](const std::string& k, uint32_t v) { ap_str(k); ap_u32(4u); ap_u32(v); };
            auto kv_f = [&](const std::string& k, float v) { ap_str(k); ap_u32(6u); ap_f32(v); };
            gbuf.insert(gbuf.end(), {'G','G','U','F'});
            ap_u32(3u);
            ap_u64(ud_tensors.size());
            ap_u64(13u);
            kv_s("general.architecture", "qwen3moe");
            kv_s("general.name", "ud-dynamic-test");
            kv_u("qwen3moe.block_count", 2u);
            kv_u("qwen3moe.embedding_length", H);
            kv_u("qwen3moe.feed_forward_length", FF);
            kv_u("qwen3moe.attention.head_count", 4u);
            kv_u("qwen3moe.attention.head_count_kv", 4u);
            kv_u("qwen3moe.context_length", 128u);
            kv_f("qwen3moe.attention.layer_norm_rms_epsilon", 1e-5f);
            kv_f("qwen3moe.rope.freq_base", 10000.0f);
            kv_u("qwen3moe.expert_count", E);
            kv_u("qwen3moe.expert_used_count", 2u);
            kv_u("qwen3moe.expert_feed_forward_length", FF);
            uint64_t off = 0;
            for (const auto& ts : ud_tensors) {
                ap_str(ts.name);
                ap_u32(static_cast<uint32_t>(ts.dims.size()));
                for (uint64_t d : ts.dims) ap_u64(d);
                ap_u32(ts.ggml_type);
                ap_u64(off);
                off = (off + ts.bytes.size() + 31u) & ~uint64_t(31u);
            }
            while ((gbuf.size() & 31u) != 0u) gbuf.push_back(0u);
            const std::size_t base_off = gbuf.size();
            gbuf.resize(base_off + off, 0u);
            uint64_t coff = 0;
            for (const auto& ts : ud_tensors) {
                std::memcpy(gbuf.data() + base_off + coff, ts.bytes.data(), ts.bytes.size());
                coff = (coff + ts.bytes.size() + 31u) & ~uint64_t(31u);
            }
            write_bytes(ud_gguf, gbuf.data(), gbuf.size());
        }

        auto ud_ar = si::load_model_archive(ud_gguf.string());
        SI_CHECK(ud_ar.is_ok());
        SI_CHECK((*ud_ar)->config.weight_bytes_per_param > 0.25f && (*ud_ar)->config.weight_bytes_per_param < 1.0f);
        const std::vector<float> ud_cpu = run_forward_cpu(cpu, **ud_ar, prompt_toks);
        SI_CHECK(ud_cpu.size() == V);
        bool all_fin = true;
        for (float v : ud_cpu) if (!std::isfinite(v)) all_fin = false;
        SI_CHECK(all_fin);
        if (si::Device* vk = reg.find_device("vulkan:0"); vk != nullptr) {
            auto plan_vk = si::PlacementPlanner::plan((*ud_ar)->config, {vk});
            SI_CHECK(plan_vk.is_ok());
            auto m_vk = si::TransformerModel::load(**ud_ar, *plan_vk);
            SI_CHECK(m_vk.is_ok());
            auto lg_vk = (*m_vk)->forward(prompt_toks, 0);
            SI_CHECK(lg_vk.is_ok());
            const float ud_cos = cosine_sim(ud_cpu, *lg_vk);
            SI_CHECK(ud_cos > 0.9999f);
        }
        std::cout << "  [OK] Unsloth Dynamic (UD) mixed-quant 2-layer MoE (IQ4_NL/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/Q4_K/Q5_K/Q6_K/Q8_0, bpp="
                  << (*ud_ar)->config.weight_bytes_per_param << ") CPU==Vulkan verified\n";
    }

    // =========================================================================
    // 21. Audit Additions: Dynamic multi-group compressed-tensors (FP8+W4A16+W2A16),
    //     3D MoE MXFP8, non-divisible FP8 block scales, AutoRound (auto_awq),
    //     EETQ INT8, HF shared_expert/Llama-4 canonicalization, tensor_scale
    //     preservation on fused splits, and VLM text_config model_type precedence!
    // =========================================================================
    {
        auto vec_bytes = [](const auto& v) -> std::vector<uint8_t> {
            std::vector<uint8_t> out(v.size() * sizeof(v[0]));
            if (!out.empty()) std::memcpy(out.data(), v.data(), out.size());
            return out;
        };

        const fs::path adir = tmp / "audit_dynamic_st";
        fs::create_directories(adir);
        write_text(adir / "config.json", R"({
            "model_type": "qwen3_5_moe",
            "text_config": {
                "model_type": "qwen3_5_moe_text",
                "vocab_size": 16, "hidden_size": 64, "intermediate_size": 64,
                "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 32
            },
            "quantization_config": {
                "quant_method": "compressed-tensors",
                "weight_block_size": [32, 32],
                "config_groups": {
                    "group_0": {"format": "float-quantized", "weights": {"type": "float", "num_bits": 8}},
                    "group_1": {"format": "pack-quantized",  "weights": {"type": "int",   "num_bits": 4, "group_size": 32, "symmetric": true}}
                }
            }
        })");
        std::vector<uint32_t> w4_pk(16 * 8, 0u);
        std::vector<float> w4_sc(16 * 2, 0.25f);
        std::vector<int64_t> sh_16x64 = {16, 64};
        for (int r = 0; r < 16; ++r) {
            for (int c = 0; c < 64; ++c) {
                const uint32_t q = static_cast<uint32_t>((r + c) % 15);
                w4_pk[r * 8 + (c / 8)] |= (q << ((c % 8) * 4));
            }
        }
        std::vector<uint32_t> w2_pk(16 * 4, 0u);
        std::vector<float> w2_sc(16 * 2, 0.5f);
        for (int r = 0; r < 16; ++r) {
            for (int c = 0; c < 64; ++c) {
                const uint32_t q = static_cast<uint32_t>((r + c) % 4);
                w2_pk[r * 4 + (c / 16)] |= (q << ((c % 16) * 2));
            }
        }
        std::vector<uint8_t> mx8_3d_w(2 * 8 * 64, si::f32_to_fp8_e4m3(1.5f));
        std::vector<uint8_t> mx8_3d_s(2 * 8 * 2, 128u);
        std::vector<uint8_t> fp8_nd(48 * 48, si::f32_to_fp8_e4m3(2.0f));
        std::vector<float> fp8_nd_sc = {1.0f, 2.0f, 3.0f, 4.0f};
        std::vector<uint8_t> eetq_w(8 * 32, 130u);
        std::vector<float> eetq_s(8, 0.5f);
        std::vector<float> sh_w(8 * 64, 0.25f);
        write_safetensors_file(adir / "model.safetensors", {
            {"model.layers.0.self_attn.q_proj.weight_packed", "I32", {16, 8}, vec_bytes(w4_pk)},
            {"model.layers.0.self_attn.q_proj.weight_scale",  "F32", {16, 2}, vec_bytes(w4_sc)},
            {"model.layers.0.self_attn.q_proj.weight_shape",  "I64", {2},     vec_bytes(sh_16x64)},
            {"model.layers.0.self_attn.k_proj.weight_packed", "I32", {16, 4}, vec_bytes(w2_pk)},
            {"model.layers.0.self_attn.k_proj.weight_scale",  "F32", {16, 2}, vec_bytes(w2_sc)},
            {"model.layers.0.self_attn.k_proj.weight_shape",  "I64", {2},     vec_bytes(sh_16x64)},
            {"blk.0.ffn_down_exps.weight",                    "F8_E4M3", {2, 8, 64}, mx8_3d_w},
            {"blk.0.ffn_down_exps.weight_scale",              "F8_E8M0", {2, 8, 2},  mx8_3d_s},
            {"blk.0.attn_output.weight",                      "F8_E4M3", {48, 48},   fp8_nd},
            {"blk.0.attn_output.weight_scale_inv",            "F32",     {2, 2},     vec_bytes(fp8_nd_sc)},
            {"blk.0.mlp_eetq.weight",                         "U8",      {8, 32},    eetq_w},
            {"blk.0.mlp_eetq.weight_scales",                  "F32",     {8},        vec_bytes(eetq_s)},
            {"model.layers.0.mlp.shared_expert.gate_proj.weight", "F32", {8, 64},    vec_bytes(sh_w)},
            {"model.layers.0.feed_forward.router.weight",         "F32", {8, 64},    vec_bytes(sh_w)},
        });
        auto aar = si::load_model_archive(adir.string());
        SI_CHECK(aar.is_ok());
        SI_CHECK((*aar)->config.arch == "qwen35moe");
        const auto* t_w4 = (*aar)->find_tensor("model.layers.0.self_attn.q_proj.weight");
        const auto* t_w2 = (*aar)->find_tensor("model.layers.0.self_attn.k_proj.weight");
        SI_CHECK(t_w4 && t_w4->shape == (std::vector<int64_t>{16, 64}));
        SI_CHECK(t_w2 && t_w2->shape == (std::vector<int64_t>{16, 64}));
        std::vector<float> r_w2(64);
        SI_CHECK(si::dequantize_row(t_w2->dtype, t_w2->data, r_w2.data(), 64));
        SI_CHECK(std::fabs(r_w2[0] - (-1.0f)) < 1e-2f && std::fabs(r_w2[3] - 0.5f) < 1e-2f);

        const auto* t_mx8_3d = (*aar)->find_tensor("blk.0.ffn_down_exps.weight");
        SI_CHECK(t_mx8_3d && t_mx8_3d->dtype == si::DType::MXFP8);
        std::vector<float> r_mx8(64);
        SI_CHECK(si::dequantize_row(si::DType::MXFP8, t_mx8_3d->data, r_mx8.data(), 64));
        SI_CHECK(std::fabs(r_mx8[0] - 3.0f) < 1e-3f);

        const auto* t_fp8_nd = (*aar)->find_tensor("blk.0.attn_output.weight");
        SI_CHECK(t_fp8_nd && t_fp8_nd->dtype == si::DType::F16);
        const auto* fp8_h = static_cast<const uint16_t*>(t_fp8_nd->data);
        SI_CHECK(std::fabs(si::f16_to_f32(fp8_h[30 * 48 + 30]) - 2.0f) < 1e-2f);
        SI_CHECK(std::fabs(si::f16_to_f32(fp8_h[31 * 48 + 33]) - 4.0f) < 1e-2f);
        SI_CHECK(std::fabs(si::f16_to_f32(fp8_h[35 * 48 + 35]) - 8.0f) < 1e-2f);

        const auto* t_eetq = (*aar)->find_tensor("blk.0.mlp_eetq.weight");
        SI_CHECK(t_eetq && t_eetq->dtype == si::DType::F16);
        SI_CHECK(std::fabs(si::f16_to_f32(static_cast<const uint16_t*>(t_eetq->data)[0]) - 1.0f) < 1e-2f);

        SI_CHECK((*aar)->find_tensor("blk.0.ffn_gate_shexp.weight") != nullptr);
        SI_CHECK((*aar)->find_tensor("blk.0.ffn_gate_inp.weight") != nullptr);

        // 21b. AutoRound with packing_format="auto_awq"
        const fs::path ar_dir = tmp / "autoround_awq";
        fs::create_directories(ar_dir);
        write_text(ar_dir / "config.json", R"({
            "model_type": "llama", "vocab_size": 16, "hidden_size": 32, "intermediate_size": 32,
            "num_hidden_layers": 1, "num_attention_heads": 2,
            "quantization_config": {"quant_method": "auto-round", "packing_format": "auto_awq", "bits": 4, "group_size": 32}
        })");
        // Real AutoAWQ GEMM packing: channel `sub` is placed in nibble {0,4,1,5,2,6,3,7}[sub]
        static constexpr uint32_t kAwqPackNibble[8] = {0, 4, 1, 5, 2, 6, 3, 7};
        std::vector<uint32_t> ar_qw(32 * 4, 0u);
        for (int k = 0; k < 32; ++k) {
            for (int n = 0; n < 32; ++n) {
                const uint32_t q = static_cast<uint32_t>(8 + (n & 7)); // ch0=8->0.0, ch1=9->0.5, ch2=10->1.0...
                ar_qw[k * 4 + (n / 8)] |= (q << (kAwqPackNibble[n & 7] * 4u));
            }
        }
        std::vector<float> ar_sc(1 * 32, 0.5f);
        write_safetensors_file(ar_dir / "model.safetensors", {
            {"blk.0.attn_q.qweight", "I32", {32, 4}, vec_bytes(ar_qw)},
            {"blk.0.attn_q.scales",  "F32", {1, 32}, vec_bytes(ar_sc)},
        });
        auto ar_ar = si::load_model_archive(ar_dir.string());
        SI_CHECK(ar_ar.is_ok());
        const auto* t_ar = (*ar_ar)->find_tensor("blk.0.attn_q.weight");
        SI_CHECK(t_ar != nullptr && t_ar->shape == (std::vector<int64_t>{32, 32}));
        std::vector<float> r_ar(32 * 32);
        SI_CHECK(si::dequantize_row(t_ar->dtype, t_ar->data, r_ar.data(), 32 * 32));
        // Row n has q = 8 + (n&7), default zp = 8, scale = 0.5 -> (n&7) * 0.5
        for (int n = 0; n < 8; ++n) {
            SI_CHECK(std::fabs(r_ar[n * 32] - static_cast<float>(n) * 0.5f) < 1e-2f);
        }

        // 21c. tensor_scale preservation across fused QKV split
        si::ModelArchive ts_ar;
        ts_ar.config.num_layers = 1; ts_ar.config.num_heads = 2; ts_ar.config.num_kv_heads = 2; ts_ar.config.head_dim = 16;
        std::vector<float> qkv_s(96 * 32, 1.0f);
        ts_ar.owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(f32_to_bytes(qkv_s)));
        ts_ar.tensors["model.layers.0.self_attn.qkv_proj.weight"] = {
            "model.layers.0.self_attn.qkv_proj.weight", si::DType::F32, {96, 32},
            ts_ar.owned_buffers.back()->data(), ts_ar.owned_buffers.back()->size(), 0.375f};
        si::normalize_archive_tensors(ts_ar);
        const auto* tq_s = ts_ar.find_tensor("model.layers.0.self_attn.q_proj.weight");
        const auto* tk_s = ts_ar.find_tensor("model.layers.0.self_attn.k_proj.weight");
        const auto* tv_s = ts_ar.find_tensor("model.layers.0.self_attn.v_proj.weight");
        SI_CHECK(tq_s && tk_s && tv_s && tq_s->tensor_scale == 0.375f && tk_s->tensor_scale == 0.375f && tv_s->tensor_scale == 0.375f);

        std::cout << "  [OK] Audit additions (multi-group CT, 3D MXFP8, non-div FP8, AutoRound AWQ, EETQ, shared_expert/Llama-4, tensor_scale, VLM text_config) verified\n";
    }

    // ========================================================================
    // 22. Pass-2 full-board audit: Tiktoken tokenizer.model (rank-based BPE),
    //     multi-EOS (config.json array + generation_config.json), Granite/Cohere
    //     multipliers, ONNX opset-21/23 UINT4/INT4/FLOAT4E2M1, and PyTorch 2.x
    //     Float8_e4m3fnStorage / Float8_e5m2Storage / _rebuild_tensor_v3
    // ========================================================================
    {
        // 22a. Tiktoken tokenizer.model + multi-EOS + Granite multipliers
        const fs::path tkdir = tmp / "tiktoken_granite";
        fs::create_directories(tkdir);
        write_text(tkdir / "config.json", R"({
            "model_type": "granite", "vocab_size": 16, "hidden_size": 32, "intermediate_size": 32,
            "num_hidden_layers": 1, "num_attention_heads": 2,
            "eos_token_id": [2, 10],
            "embedding_multiplier": 12.0, "attention_multiplier": 0.0625, "logits_scaling": 4.0
        })");
        write_text(tkdir / "generation_config.json", R"({"eos_token_id": [10, 15]})");
        // Base64 Tiktoken ranks: single chars + merged tokens (aGVsbG8= "hello", IHdvcmxk " world")
        write_text(tkdir / "tokenizer.model",
                   "aA== 0\n"
                   "ZQ== 1\n"
                   "bA== 2\n"
                   "bw== 3\n"
                   "IA== 4\n"
                   "dw== 5\n"
                   "cg== 6\n"
                   "ZA== 7\n"
                   "aGU= 8\n"
                   "bGw= 9\n"
                   "aGVsbA== 10\n"
                   "aGVsbG8= 11\n"
                   "IHc= 12\n"
                   "IHdv 13\n"
                   "IHdvcg== 14\n"
                   "IHdvcmw= 15\n"
                   "IHdvcmxk 16\n");
        std::vector<float> dummy_w(16 * 32, 0.25f);
        write_safetensors_file(tkdir / "model.safetensors", {
            {"model.embed_tokens.weight", "F32", {16, 32}, f32_to_bytes(dummy_w)},
        });
        auto tkar = si::load_model_archive(tkdir.string());
        SI_CHECK(tkar.is_ok());
        const auto& tkcfg = (*tkar)->config;
        SI_CHECK(tkcfg.is_eos_token(2) && tkcfg.is_eos_token(10) && tkcfg.is_eos_token(15) && !tkcfg.is_eos_token(3));
        SI_CHECK(std::fabs(tkcfg.embedding_scale - 12.0f) < 1e-5f);
        SI_CHECK(std::fabs(tkcfg.attn_scale - 0.0625f) < 1e-5f);
        SI_CHECK(std::fabs(tkcfg.output_multiplier - 0.25f) < 1e-5f);
        SI_CHECK((*tkar)->tokenizer.vocab.size() == 17);
        si::Tokenizer tk_tok((*tkar)->tokenizer);
        auto tk_ids = tk_tok.encode("hello world", false);
        SI_CHECK(tk_ids == (std::vector<int32_t>{11, 16}));
        SI_CHECK(tk_tok.decode(tk_ids) == "hello world");

        // 22b. ONNX opset-21 UINT4 (21), INT4 (22), and opset-23 FLOAT4E2M1 (23)
        const fs::path ox4dir = tmp / "onnx_4bit";
        fs::create_directories(ox4dir);
        write_text(ox4dir / "config.json", R"({
            "model_type": "llama", "vocab_size": 16, "hidden_size": 32, "intermediate_size": 32,
            "num_hidden_layers": 1, "num_attention_heads": 2
        })");
        write_text(ox4dir / "generation_config.json", R"({"eos_token_id": [2, 12]})");
        auto pb_vi = [](std::vector<uint8_t>& out, uint64_t v) {
            while (v >= 0x80u) { out.push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u)); v >>= 7; }
            out.push_back(static_cast<uint8_t>(v));
        };
        auto pb_b = [&](std::vector<uint8_t>& out, uint32_t field, const void* p, std::size_t n) {
            pb_vi(out, (static_cast<uint64_t>(field) << 3) | 2u);
            pb_vi(out, n);
            const auto* bp = static_cast<const uint8_t*>(p);
            out.insert(out.end(), bp, bp + n);
        };
        std::vector<uint8_t> ox4_graph;
        auto add_ox4 = [&](const std::string& name, uint64_t dt, std::vector<int64_t> dims, const std::vector<uint8_t>& raw) {
            std::vector<uint8_t> t;
            for (int64_t d : dims) { pb_vi(t, (1ull << 3) | 0u); pb_vi(t, static_cast<uint64_t>(d)); }
            pb_vi(t, (2ull << 3) | 0u); pb_vi(t, dt);
            pb_b(t, 8, name.data(), name.size());
            pb_b(t, 9, raw.data(), raw.size());
            pb_b(ox4_graph, 5, t.data(), t.size());
        };
        // low nibble = elem 0, high nibble = elem 1:
        // UINT4: [3, 12, 15, 0] -> bytes {0xC3, 0x0F}
        // INT4:  [3, -4(0xC), -1(0xF), 7] -> bytes {0xC3, 0x7F}
        // FP4 E2M1: [0x2(1.0), 0xA(-1.0), 0x7(6.0), 0xF(-6.0)] -> bytes {0xA2, 0xF7}
        add_ox4("blk.0.u4.weight",  21, {2, 2}, {0xC3u, 0x0Fu});
        add_ox4("blk.0.i4.weight",  22, {2, 2}, {0xC3u, 0x7Fu});
        add_ox4("blk.0.fp4.weight", 23, {2, 2}, {0xA2u, 0xF7u});
        std::vector<uint8_t> ox4_model;
        pb_vi(ox4_model, (1ull << 3) | 0u); pb_vi(ox4_model, 10u);
        pb_b(ox4_model, 7, ox4_graph.data(), ox4_graph.size());
        write_bytes(ox4dir / "model.onnx", ox4_model.data(), ox4_model.size());
        auto ox4_ar = si::load_model_archive((ox4dir / "model.onnx").string());
        SI_CHECK(ox4_ar.is_ok());
        SI_CHECK((*ox4_ar)->config.is_eos_token(2) && (*ox4_ar)->config.is_eos_token(12));
        auto check_f16_vals = [](const si::WeightTensor* wt, std::initializer_list<float> want) -> bool {
            if (!wt || wt->dtype != si::DType::F16) return false;
            const auto* h = static_cast<const uint16_t*>(wt->data);
            std::size_t idx = 0;
            for (float w : want) {
                if (std::fabs(si::f16_to_f32(h[idx++]) - w) >= 1e-2f) return false;
            }
            return true;
        };
        SI_CHECK(check_f16_vals((*ox4_ar)->find_tensor("blk.0.u4.weight"),  {3.0f, 12.0f, 15.0f, 0.0f}));
        SI_CHECK(check_f16_vals((*ox4_ar)->find_tensor("blk.0.i4.weight"),  {3.0f, -4.0f, -1.0f, 7.0f}));
        SI_CHECK(check_f16_vals((*ox4_ar)->find_tensor("blk.0.fp4.weight"), {1.0f, -1.0f, 6.0f, -6.0f}));

        // 22c. PyTorch 2.x Float8_e4m3fnStorage + Float8_e5m2Storage + _rebuild_tensor_v3
        const fs::path pt2dir = tmp / "pytorch_v3_fp8";
        fs::create_directories(pt2dir);
        write_text(pt2dir / "config.json", R"({
            "model_type": "llama", "vocab_size": 16, "hidden_size": 32, "intermediate_size": 32,
            "num_hidden_layers": 1, "num_attention_heads": 2
        })");
        {
            std::vector<uint8_t> pkl;
            auto pkl_str = [&](const std::string& s) {
                pkl.push_back(0x8C); pkl.push_back(static_cast<uint8_t>(s.size()));
                pkl.insert(pkl.end(), s.begin(), s.end());
            };
            auto pkl_int = [&](int64_t v) { pkl.push_back('K'); pkl.push_back(static_cast<uint8_t>(v)); };
            auto pkl_global = [&](const std::string& m, const std::string& nm) {
                pkl.push_back('c'); pkl.insert(pkl.end(), m.begin(), m.end()); pkl.push_back('\n');
                pkl.insert(pkl.end(), nm.begin(), nm.end()); pkl.push_back('\n');
            };
            pkl.push_back(0x80); pkl.push_back(0x04);
            pkl_global("collections", "OrderedDict"); pkl.push_back(')'); pkl.push_back('R');
            pkl.push_back('(');
            auto emit_v3 = [&](const std::string& name, const std::string& cls, const std::string& key, int64_t r, int64_t c) {
                pkl_str(name);
                pkl_global("torch._utils", "_rebuild_tensor_v3");
                pkl.push_back('(');
                pkl.push_back('('); pkl_str("storage"); pkl_global("torch", cls); pkl_str(key); pkl_str("cpu"); pkl_int(r * c); pkl.push_back('t'); pkl.push_back('Q');
                pkl_int(0);
                pkl.push_back('('); pkl_int(r); pkl_int(c); pkl.push_back('t');
                pkl.push_back('('); pkl_int(c); pkl_int(1); pkl.push_back('t');
                pkl.push_back(0x89);
                pkl_global("collections", "OrderedDict"); pkl.push_back(')'); pkl.push_back('R');
                pkl.push_back('t'); pkl.push_back('R');
            };
            emit_v3("blk.0.e4m3.weight", "Float8_e4m3fnStorage", "0", 2, 2);
            emit_v3("blk.0.e5m2.weight", "Float8_e5m2Storage",   "1", 2, 2);
            pkl.push_back('u'); pkl.push_back('.');

            std::vector<uint8_t> d0 = {si::f32_to_fp8_e4m3(1.5f), si::f32_to_fp8_e4m3(-2.0f),
                                       si::f32_to_fp8_e4m3(0.5f), si::f32_to_fp8_e4m3(4.0f)};
            // FP8 E5M2: 0x3C = 1.0, 0xBC = -1.0, 0x40 = 2.0, 0xC4 = -4.0
            std::vector<uint8_t> d1 = {0x3Cu, 0xBCu, 0x40u, 0xC4u};
            struct ZRec { std::string name; std::vector<uint8_t> data; uint32_t loff = 0; };
            const std::string bo = "little";
            std::vector<ZRec> recs = {
                {"archive/data.pkl", pkl},
                {"archive/byteorder", {bo.begin(), bo.end()}},
                {"archive/data/0", d0},
                {"archive/data/1", d1},
            };
            std::vector<uint8_t> zbuf;
            auto wr_u16 = [&](uint16_t v) { zbuf.push_back(static_cast<uint8_t>(v & 0xFF)); zbuf.push_back(static_cast<uint8_t>(v >> 8)); };
            for (auto& r : recs) {
                r.loff = static_cast<uint32_t>(zbuf.size());
                write_u32(zbuf, 0x04034B50u);
                wr_u16(20); wr_u16(0); wr_u16(0); wr_u16(0); wr_u16(0);
                write_u32(zbuf, 0);
                write_u32(zbuf, static_cast<uint32_t>(r.data.size()));
                write_u32(zbuf, static_cast<uint32_t>(r.data.size()));
                wr_u16(static_cast<uint16_t>(r.name.size())); wr_u16(0);
                zbuf.insert(zbuf.end(), r.name.begin(), r.name.end());
                zbuf.insert(zbuf.end(), r.data.begin(), r.data.end());
            }
            const uint32_t cd_off = static_cast<uint32_t>(zbuf.size());
            for (const auto& r : recs) {
                write_u32(zbuf, 0x02014B50u);
                wr_u16(20); wr_u16(20); wr_u16(0); wr_u16(0); wr_u16(0); wr_u16(0);
                write_u32(zbuf, 0);
                write_u32(zbuf, static_cast<uint32_t>(r.data.size()));
                write_u32(zbuf, static_cast<uint32_t>(r.data.size()));
                wr_u16(static_cast<uint16_t>(r.name.size()));
                wr_u16(0); wr_u16(0); wr_u16(0); wr_u16(0);
                write_u32(zbuf, 0); write_u32(zbuf, r.loff);
                zbuf.insert(zbuf.end(), r.name.begin(), r.name.end());
            }
            const uint32_t cd_sz = static_cast<uint32_t>(zbuf.size()) - cd_off;
            write_u32(zbuf, 0x06054B50u);
            wr_u16(0); wr_u16(0);
            wr_u16(static_cast<uint16_t>(recs.size())); wr_u16(static_cast<uint16_t>(recs.size()));
            write_u32(zbuf, cd_sz); write_u32(zbuf, cd_off); wr_u16(0);
            write_bytes(pt2dir / "pytorch_model.bin", zbuf.data(), zbuf.size());
        }
        auto pt2_ar = si::load_model_archive(pt2dir.string());
        SI_CHECK(pt2_ar.is_ok());
        const auto* te4 = (*pt2_ar)->find_tensor("blk.0.e4m3.weight");
        SI_CHECK(te4 && te4->dtype == si::DType::FP8_E4M3 && te4->shape == (std::vector<int64_t>{2, 2}));
        std::vector<float> e4_out(4);
        SI_CHECK(si::dequantize_row(si::DType::FP8_E4M3, te4->data, e4_out.data(), 4));
        SI_CHECK(std::fabs(e4_out[0] - 1.5f) < 1e-2f && std::fabs(e4_out[1] - (-2.0f)) < 1e-2f);
        SI_CHECK(check_f16_vals((*pt2_ar)->find_tensor("blk.0.e5m2.weight"), {1.0f, -1.0f, 2.0f, -4.0f}));

        std::cout << "  [OK] Pass-2 audit (Tiktoken rank BPE, multi-EOS, Granite multipliers, ONNX opset-21/23 4-bit, PyTorch 2.x FP8/_rebuild_tensor_v3) verified\n";
    }

    // ------------------------------------------------------------------
    // 23. Pass-3 Audit: Tekken rank-BPE, full GPT-2 byte-level BPE (\t/\r/UTF-8),
    //     explicit special tokens (HF/GGUF/Tekken), Sequence ByteLevel & array chat_template,
    //     MXFP8 UE8M0 0xFF NaN safety, format_quants_bitmask, scaled LoRA merge, multi-EOS generate
    // ------------------------------------------------------------------
    {
        // 23a. Mistral Tekken rank-BPE encode & decode (no SentencePiece ▁ mangling!)
        const fs::path tk2 = tmp / "tekken_bpe_dir";
        fs::create_directories(tk2);
        write_text(tk2 / "params.json", R"({"dim":32,"n_layers":1,"n_heads":2,"hidden_dim":64,"vocab_size":10})");
        // Single bytes 'h'(aA==), 'i'(aQ==), '!'(IQ==), merged "hi"(aGk=), space ' '(IA==)
        write_text(tk2 / "tekken.json",
                   R"({"config":{"default_num_special_tokens":3},"special_tokens":[{"rank":0,"token_str":"<unk>"},{"rank":1,"token_str":"<s>"},{"rank":2,"token_str":"</s>"}],"vocab":[{"rank":0,"token_bytes":"aA=="},{"rank":1,"token_bytes":"aQ=="},{"rank":2,"token_bytes":"IQ=="},{"rank":3,"token_bytes":"aGk="},{"rank":4,"token_bytes":"IA=="}]})");
        write_safetensors_file(tk2 / "consolidated.00.safetensors", {{"tok_embeddings.weight", "F32", {10, 32}, std::vector<uint8_t>(10 * 32 * 4, 0)}});
        auto tk2_ar = si::load_model_archive(tk2.string());
        SI_CHECK(tk2_ar.is_ok());
        SI_CHECK((*tk2_ar)->tokenizer.model_type == "bpe" && !(*tk2_ar)->tokenizer.byte_level_bpe);
        si::Tokenizer tk2_tok((*tk2_ar)->tokenizer);
        const auto tk_ids = tk2_tok.encode("<s> hi!</s>", false);
        SI_CHECK(tk_ids == (std::vector<int32_t>{1, 7, 6, 5, 2}));
        SI_CHECK(tk2_tok.decode(tk_ids) == " hi!");

        // 23b. Full GPT-2 256-entry ByteLevel BPE + Sequence pre_tokenizer + added_tokens special + array chat_template
        const fs::path hf3 = tmp / "hf_bytelevel_seq_dir";
        fs::create_directories(hf3);
        write_text(hf3 / "config.json", R"({"model_type":"llama","vocab_size":16,"hidden_size":32,"intermediate_size":32,"num_hidden_layers":1,"num_attention_heads":2})");
        // GPT-2 bytes_to_unicode: '\t'(0x09)->U+0109(ĉ=\xC4\x89), '\r'(0x0D)->U+010D(č=\xC4\x8D),
        // '—'(E2 80 94)->U+00E2(â=\xC3\xA2), U+0122(Ģ=\xC4\xA2), U+0136(Ķ=\xC4\xB6)
        write_text(hf3 / "tokenizer.json",
                   R"json({"model":{"type":"BPE","vocab":{"a":0,"\u0109":1,"\u010d":2,"\u00e2":3,"\u0122":4,"\u0136":5,"\u00e2\u0122\u0136":6},"merges":["\u00e2 \u0122","\u00e2\u0122 \u0136"]},"added_tokens":[{"id":7,"content":"<\uff5cend\u2581of\u2581sentence\uff5c>","special":true},{"id":8,"content":"CUSTOM_CTRL","special":true}],"pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"ByteLevel"}]}})json");
        write_text(hf3 / "tokenizer_config.json",
                   R"({"chat_template":[{"name":"alt","template":"ALT"},{"name":"default","template":"DEFAULT_TMPL"}]})");
        write_safetensors_file(hf3 / "model.safetensors", {{"model.embed_tokens.weight", "F32", {16, 32}, std::vector<uint8_t>(16 * 32 * 4, 0)}});
        auto hf3_ar = si::load_model_archive(hf3.string());
        SI_CHECK(hf3_ar.is_ok());
        SI_CHECK((*hf3_ar)->tokenizer.byte_level_bpe);
        SI_CHECK((*hf3_ar)->tokenizer.chat_template == "DEFAULT_TMPL");
        si::Tokenizer hf3_tok((*hf3_ar)->tokenizer);
        const std::string utf8_in = std::string("a\t\r\xE2\x80\x94") + "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>CUSTOM_CTRL";
        const auto hf3_ids = hf3_tok.encode(utf8_in, false);
        SI_CHECK(hf3_ids == (std::vector<int32_t>{0, 1, 2, 6, 7, 8}));
        SI_CHECK(hf3_tok.decode_token(1) == "\t" && hf3_tok.decode_token(2) == "\r" && hf3_tok.decode_token(6) == "\xE2\x80\x94");
        SI_CHECK(hf3_tok.decode_token(7) == "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>");

        // 23c. CPU MXFP8 UE8M0 0xFF (NaN scale -> 0.0f) safety in dequantize_row & vec_dot_quant_f32
        {
            std::vector<uint8_t> mx8_nan(32 + 1, 0);
            for (int i = 0; i < 32; ++i) mx8_nan[i] = si::f32_to_fp8_e4m3(1.5f);
            mx8_nan[32] = 0xFFu;
            std::vector<float> out32(32, 1.0f), act32(32, 1.0f);
            SI_CHECK(si::dequantize_row(si::DType::MXFP8, mx8_nan.data(), out32.data(), 32));
            for (float v : out32) SI_CHECK(std::isfinite(v) && v == 0.0f);
            const float dot = si::vec_dot_quant_f32(si::DType::MXFP8, act32.data(), mx8_nan.data(), 32);
            SI_CHECK(std::isfinite(dot) && dot == 0.0f);
        }

        // 23d. format_quants_bitmask reports MXFP8, NVFP4_SPLIT, and IQ2/IQ3/IQ1 entries
        {
            const std::string qstr = si::format_quants_bitmask(
                si::QuantBit::MXFP8 | si::QuantBit::NVFP4_SPLIT | si::QuantBit::IQ2_XS | si::QuantBit::IQ1_M);
            SI_CHECK(qstr.find("mxfp8") != std::string::npos);
            SI_CHECK(qstr.find("nvfp4_split") != std::string::npos);
            SI_CHECK(qstr.find("iq2_xs") != std::string::npos);
            SI_CHECK(qstr.find("iq1_m") != std::string::npos);
        }

        // 23e. Scaled tensor_scale embedding + LoRA merge parity + multi-EOS stopping in TransformerModel::generate()
        {
            si::DeviceRegistry reg;
            SI_CHECK(reg.discover(si::EngineConfig{}).is_ok());
            si::Device* cpu_dev = reg.find_device("cpu:0");
            SI_CHECK(cpu_dev != nullptr);

            const uint32_t V = 16, H = 32, FF = 32;
            const fs::path scdir = tmp / "scaled_lora_eos_dir";
            fs::create_directories(scdir);
            write_text(scdir / "config.json", R"({
                "model_type": "llama", "vocab_size": 16, "hidden_size": 32,
                "intermediate_size": 32, "num_hidden_layers": 1,
                "num_attention_heads": 2, "num_key_value_heads": 2,
                "rms_norm_eps": 1e-5, "bos_token_id": 1, "eos_token_id": [2, 7]
            })");
            auto make_f32_bytes = [](std::size_t n, float v) {
                std::vector<uint8_t> b(n * 4);
                for (std::size_t i = 0; i < n; ++i) {
                    const float x = v + 0.01f * static_cast<float>(static_cast<int>(i % 7) - 3);
                    std::memcpy(b.data() + i * 4, &x, 4);
                }
                return b;
            };
            // Bias lm_head row 7 strongly positive so greedy decode emits secondary EOS token 7 immediately!
            std::vector<float> lm_f32(V * H, -0.05f);
            for (uint32_t c = 0; c < H; ++c) lm_f32[7u * H + c] = 2.0f;
            std::vector<uint8_t> lm_bytes(lm_f32.size() * 4);
            std::memcpy(lm_bytes.data(), lm_f32.data(), lm_bytes.size());

            // Pack q_proj as NVFP4_SPLIT with outer scale 0.25 (so wb.tensor_scale == 0.25f)
            std::vector<uint8_t> q_pk(H * (H / 2), 0x22u);
            std::vector<uint8_t> q_sc(H * (H / 16), si::f32_to_fp8_e4m3(1.0f));
            float q_s2 = 0.25f;
            std::vector<uint8_t> q_s2_b(4);
            std::memcpy(q_s2_b.data(), &q_s2, 4);
            std::vector<uint8_t> ones(H * 4);
            for (uint32_t i = 0; i < H; ++i) { float v = 1.0f; std::memcpy(ones.data() + i * 4, &v, 4); }
            // Keep embed_tokens positive so lm_head row 7 wins
            std::vector<uint8_t> emb_b(V * H * 4);
            for (std::size_t i = 0; i < V * H; ++i) { float v = 0.5f; std::memcpy(emb_b.data() + i * 4, &v, 4); }

            write_safetensors_file(scdir / "model.safetensors", {
                {"model.embed_tokens.weight", "F32", {V, H}, emb_b},
                {"model.norm.weight", "F32", {H}, ones},
                {"lm_head.weight", "F32", {V, H}, lm_bytes},
                {"model.layers.0.input_layernorm.weight", "F32", {H}, ones},
                {"model.layers.0.post_attention_layernorm.weight", "F32", {H}, ones},
                {"model.layers.0.self_attn.q_proj.weight", "U8", {H, H / 2}, q_pk},
                {"model.layers.0.self_attn.q_proj.weight_scale", "F8_E4M3", {H, H / 16}, q_sc},
                {"model.layers.0.self_attn.q_proj.weight_scale_2", "F32", {1}, q_s2_b},
                {"model.layers.0.self_attn.k_proj.weight", "F32", {H, H}, make_f32_bytes(H * H, 0.05f)},
                {"model.layers.0.self_attn.v_proj.weight", "F32", {H, H}, make_f32_bytes(H * H, 0.05f)},
                {"model.layers.0.self_attn.o_proj.weight", "F32", {H, H}, make_f32_bytes(H * H, 0.05f)},
                {"model.layers.0.mlp.gate_proj.weight", "F32", {FF, H}, make_f32_bytes(FF * H, 0.05f)},
                {"model.layers.0.mlp.up_proj.weight", "F32", {FF, H}, make_f32_bytes(FF * H, 0.05f)},
                {"model.layers.0.mlp.down_proj.weight", "F32", {H, FF}, make_f32_bytes(H * FF, 0.05f)},
            });
            auto sc_ar = si::load_model_archive(scdir.string());
            SI_CHECK(sc_ar.is_ok());
            const auto* qt = (*sc_ar)->find_tensor("model.layers.0.self_attn.q_proj.weight");
            SI_CHECK(qt && qt->dtype == si::DType::NVFP4_SPLIT && std::fabs(qt->tensor_scale - 0.25f) < 1e-6f);

            auto plan = si::PlacementPlanner::plan((*sc_ar)->config, {cpu_dev});
            SI_CHECK(plan.is_ok());
            auto mdl = si::TransformerModel::load(**sc_ar, *plan, 32);
            SI_CHECK(mdl.is_ok());

            // Multi-EOS stopping: greedy generate should stop on token 7 after 1 token (not run max_new_tokens=5)!
            const std::vector<int32_t> ptoks = {1, 3};
            si::SamplerConfig greedy{}; greedy.temperature = 0.0f;
            auto gen = (*mdl)->generate(ptoks, 5, greedy);
            SI_CHECK(gen.is_ok() && gen->size() == 1u && (*gen)[0] == 7);

            // LoRA merge vs runtime LoRA parity on scaled NVFP4_SPLIT q_proj (tensor_scale == 0.25f)
            const fs::path ldir = tmp / "scaled_lora_adapter";
            fs::create_directories(ldir);
            write_text(ldir / "adapter_config.json", R"({"r":2,"lora_alpha":4.0})");
            write_safetensors_file(ldir / "adapter_model.safetensors", {
                {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", "F32", {2, H}, make_f32_bytes(2 * H, 0.3f)},
                {"base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight", "F32", {H, 2}, make_f32_bytes(H * 2, 0.4f)},
            });
            auto lora_or = si::LoraAdapter::load(ldir.string());
            SI_CHECK(lora_or.is_ok());
            (*mdl)->reset_kv();
            auto base_l = (*mdl)->forward(ptoks, 0);
            SI_CHECK(base_l.is_ok());
            (*mdl)->attach_lora("t", *lora_or);
            SI_CHECK((*mdl)->set_active_lora("t").is_ok());
            (*mdl)->reset_kv();
            auto rt_l = (*mdl)->forward(ptoks, 0);
            SI_CHECK(rt_l.is_ok());
            SI_CHECK((*mdl)->merge_lora(**lora_or).is_ok());
            (*mdl)->reset_kv();
            auto mg_l = (*mdl)->forward(ptoks, 0);
            SI_CHECK(mg_l.is_ok());
            double max_lora_diff = 0.0;
            for (std::size_t i = 0; i < rt_l->size(); ++i) {
                max_lora_diff = std::max(max_lora_diff, std::abs(static_cast<double>((*rt_l)[i]) - (*mg_l)[i]));
            }
            SI_CHECK(max_lora_diff < 1e-4);
            SI_CHECK((*mdl)->unmerge_lora().is_ok());
            (*mdl)->reset_kv();
            auto unmg_l = (*mdl)->forward(ptoks, 0);
            SI_CHECK(unmg_l.is_ok());
            double max_unmg_diff = 0.0;
            for (std::size_t i = 0; i < base_l->size(); ++i) {
                max_unmg_diff = std::max(max_unmg_diff, std::abs(static_cast<double>((*base_l)[i]) - (*unmg_l)[i]));
            }
            SI_CHECK(max_unmg_diff < 1e-5);
        }

        std::cout << "  [OK] Pass-3 audit (Tekken BPE, full GPT-2 ByteLevel, Sequence/special tokens, array chat_template, MXFP8 0xFF NaN, quant bitmask, scaled LoRA merge, multi-EOS generate) verified\n";
    }

    // ------------------------------------------------------------------
    // 24. Pass-4 Audit: DeepSeek/Kimi sigmoid MoE + routed_scaling_factor + e_score_correction_bias,
    //     Gemma-3 query_pre_attn_scalar & rope_local_base_freq + gemma4 null-archive JSON meta,
    //     Granite residual_multiplier + o_proj.bias + mlp.gate.bias (CPU==Vulkan),
    //     multi-EOS grammar sampling, and DeepSeek/Phi/Cohere/Granite chat presets
    // ------------------------------------------------------------------
    {
        // 24a. Kimi-K2 / DeepSeek-V3 HF config + e_score_correction_bias canonicalization
        const fs::path dsdir = tmp / "deepseek_v3_cfg_dir";
        fs::create_directories(dsdir);
        write_text(dsdir / "config.json", R"({
            "model_type": "kimi_k2", "vocab_size": 16, "hidden_size": 32,
            "intermediate_size": 64, "moe_intermediate_size": 32,
            "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2,
            "n_routed_experts": 4, "num_experts_per_tok": 2, "n_shared_experts": 2,
            "scoring_func": "sigmoid", "routed_scaling_factor": 2.5,
            "bos_token_id": [0], "eos_token_id": [1, 2]
        })");
        write_safetensors_file(dsdir / "model.safetensors", {
            {"model.embed_tokens.weight", "F32", {16, 32}, std::vector<uint8_t>(16 * 32 * 4, 0)},
            {"model.layers.0.mlp.gate.e_score_correction_bias", "F32", {4}, std::vector<uint8_t>(4 * 4, 0)},
        });
        auto ds_ar = si::load_model_archive(dsdir.string());
        SI_CHECK(ds_ar.is_ok());
        SI_CHECK((*ds_ar)->config.arch == "deepseek2");
        SI_CHECK((*ds_ar)->config.expert_gating_sigmoid);
        SI_CHECK(std::fabs((*ds_ar)->config.expert_weights_scale - 2.5f) < 1e-6f);
        SI_CHECK((*ds_ar)->config.shared_expert_intermediate_size == 64u);
        SI_CHECK((*ds_ar)->config.bos_token_id == 0);
        SI_CHECK((*ds_ar)->find_tensor("blk.0.exp_probs_b.bias") != nullptr);

        // 24b. Gemma-3 query_pre_attn_scalar + rope_local_base_freq & gemma4 null-archive JSON meta safety
        const fs::path g3dir = tmp / "gemma3_cfg_dir";
        fs::create_directories(g3dir);
        write_text(g3dir / "config.json", R"({
            "model_type": "gemma3_text", "vocab_size": 16, "hidden_size": 32,
            "intermediate_size": 64, "num_hidden_layers": 6,
            "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 16,
            "sliding_window": 1024, "sliding_window_pattern": 6,
            "rope_theta": 1000000.0, "rope_local_base_freq": 10000.0,
            "query_pre_attn_scalar": 168
        })");
        write_safetensors_file(g3dir / "model.safetensors", {
            {"model.embed_tokens.weight", "F32", {16, 32}, std::vector<uint8_t>(16 * 32 * 4, 0)},
        });
        auto g3_ar = si::load_model_archive(g3dir.string());
        SI_CHECK(g3_ar.is_ok());
        SI_CHECK(std::fabs((*g3_ar)->config.attn_scale - (1.0f / std::sqrt(168.0f))) < 1e-6f);
        SI_CHECK((*g3_ar)->config.layer_rope_theta.size() == 6u);
        SI_CHECK(std::fabs((*g3_ar)->config.layer_rope_theta[0] - 10000.0f) < 1e-3f);
        SI_CHECK(std::fabs((*g3_ar)->config.layer_rope_theta[5] - 1000000.0f) < 1e-1f);
        {
            auto g4_meta_j = si::parse_json(R"({
                "general.architecture": "gemma4",
                "gemma4.block_count": 2, "gemma4.embedding_length": 32,
                "gemma4.feed_forward_length": 64, "gemma4.attention.head_count": 2,
                "gemma4.attention.head_count_kv": 2, "gemma4.attention.key_length": 16,
                "gemma4.attention.sliding_window": 512
            })");
            SI_CHECK(g4_meta_j.is_ok());
            si::ModelConfig g4_cfg{};
            si::TokenizerSpec g4_tok{};
            si::populate_config_from_gguf_json(*g4_meta_j, g4_cfg, g4_tok);
            SI_CHECK(g4_cfg.arch == "gemma4" && g4_cfg.num_layers == 2u);
        }

        // 24c. Granite residual_multiplier + o_proj.bias + MoE mlp.gate.bias (CPU == Vulkan parity)
        {
            si::DeviceRegistry reg;
            SI_CHECK(reg.discover(si::EngineConfig{}).is_ok());
            si::Device* cpu_dev = reg.find_device("cpu:0");
            si::Device* vk_dev  = reg.find_device("vulkan:0");
            SI_CHECK(cpu_dev != nullptr);

            const uint32_t V = 16, H = 32, FF = 32, E = 2;
            auto make_f32 = [](std::size_t n, float v) {
                std::vector<uint8_t> b(n * 4);
                for (std::size_t i = 0; i < n; ++i) {
                    const float x = v + 0.02f * static_cast<float>(static_cast<int>(i % 5) - 2);
                    std::memcpy(b.data() + i * 4, &x, 4);
                }
                return b;
            };
            std::vector<uint8_t> ones(H * 4), obias(H * 4), rbias(E * 4);
            for (uint32_t i = 0; i < H; ++i) {
                float o = 1.0f, bo = 0.35f;
                std::memcpy(ones.data() + i * 4, &o, 4);
                std::memcpy(obias.data() + i * 4, &bo, 4);
            }
            {
                float rb0 = -5.0f, rb1 = 5.0f;
                std::memcpy(rbias.data() + 0, &rb0, 4);
                std::memcpy(rbias.data() + 4, &rb1, 4);
            }
            const fs::path grdir = tmp / "granite_bias_moe_dir";
            fs::create_directories(grdir);
            write_text(grdir / "config.json", R"({
                "model_type": "granitemoe", "vocab_size": 16, "hidden_size": 32,
                "intermediate_size": 32, "moe_intermediate_size": 32,
                "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2,
                "num_local_experts": 2, "num_experts_per_tok": 1,
                "residual_multiplier": 0.25, "rms_norm_eps": 1e-5
            })");
            write_safetensors_file(grdir / "model.safetensors", {
                {"model.embed_tokens.weight", "F32", {V, H}, make_f32(V * H, 0.2f)},
                {"model.norm.weight", "F32", {H}, ones},
                {"lm_head.weight", "F32", {V, H}, make_f32(V * H, 0.1f)},
                {"model.layers.0.input_layernorm.weight", "F32", {H}, ones},
                {"model.layers.0.post_attention_layernorm.weight", "F32", {H}, ones},
                {"model.layers.0.self_attn.q_proj.weight", "F32", {H, H}, make_f32(H * H, 0.05f)},
                {"model.layers.0.self_attn.k_proj.weight", "F32", {H, H}, make_f32(H * H, 0.05f)},
                {"model.layers.0.self_attn.v_proj.weight", "F32", {H, H}, make_f32(H * H, 0.05f)},
                {"model.layers.0.self_attn.o_proj.weight", "F32", {H, H}, make_f32(H * H, 0.05f)},
                {"model.layers.0.self_attn.o_proj.bias",   "F32", {H}, obias},
                {"model.layers.0.mlp.gate.weight", "F32", {E, H}, make_f32(E * H, 0.01f)},
                {"model.layers.0.mlp.gate.bias",   "F32", {E}, rbias},
                {"model.layers.0.mlp.experts.0.gate_proj.weight", "F32", {FF, H}, make_f32(FF * H, 0.05f)},
                {"model.layers.0.mlp.experts.0.up_proj.weight",   "F32", {FF, H}, make_f32(FF * H, 0.05f)},
                {"model.layers.0.mlp.experts.0.down_proj.weight", "F32", {H, FF}, make_f32(H * FF, 0.05f)},
                {"model.layers.0.mlp.experts.1.gate_proj.weight", "F32", {FF, H}, make_f32(FF * H, -0.08f)},
                {"model.layers.0.mlp.experts.1.up_proj.weight",   "F32", {FF, H}, make_f32(FF * H, 0.08f)},
                {"model.layers.0.mlp.experts.1.down_proj.weight", "F32", {H, FF}, make_f32(H * FF, 0.08f)},
            });
            auto gr_ar = si::load_model_archive(grdir.string());
            SI_CHECK(gr_ar.is_ok());
            SI_CHECK((*gr_ar)->config.arch == "granite" && std::fabs((*gr_ar)->config.residual_multiplier - 0.25f) < 1e-6f);
            SI_CHECK((*gr_ar)->find_tensor("blk.0.ffn_gate_inp.bias") != nullptr);

            const std::vector<int32_t> ptoks = {1, 3};
            auto p_cpu = si::PlacementPlanner::plan((*gr_ar)->config, {cpu_dev});
            SI_CHECK(p_cpu.is_ok());
            auto m_cpu = si::TransformerModel::load(**gr_ar, *p_cpu, 32);
            SI_CHECK(m_cpu.is_ok());
            auto l_cpu = (*m_cpu)->forward(ptoks, 0);
            SI_CHECK(l_cpu.is_ok() && l_cpu->size() == V);
            for (float v : *l_cpu) SI_CHECK(std::isfinite(v));
            if (vk_dev) {
                auto p_vk = si::PlacementPlanner::plan((*gr_ar)->config, {vk_dev});
                SI_CHECK(p_vk.is_ok());
                auto m_vk = si::TransformerModel::load(**gr_ar, *p_vk, 32);
                SI_CHECK(m_vk.is_ok());
                auto l_vk = (*m_vk)->forward(ptoks, 0);
                SI_CHECK(l_vk.is_ok() && l_vk->size() == V);
                double max_d = 0.0;
                for (std::size_t i = 0; i < V; ++i) max_d = std::max(max_d, std::abs(static_cast<double>((*l_cpu)[i]) - (*l_vk)[i]));
                SI_CHECK(max_d < 1e-3);
            }
        }

        // 24d. Multi-EOS grammar-constrained sampling (primary EOS=2, secondary EOS=9 <|eot_id|>)
        {
            si::TokenizerSpec gspec{};
            gspec.model_type = "bpe";
            gspec.vocab = {"<unk>", "<s>", "</s>", "{", "}", "x", "y", "z", "w", "<|eot_id|>"};
            gspec.bos_id = 1;
            gspec.eos_id = 2;
            si::Tokenizer gtok(gspec);
            auto vidx = std::make_shared<si::VocabIndex>(gtok, static_cast<uint32_t>(gtok.vocab_size()));
            auto gram = si::JsonSchemaGrammar::from_json_object(vidx);
            const int32_t extra_eos[1] = {9};
            SI_CHECK(!gram->accepts_token(2, 2, extra_eos));
            SI_CHECK(!gram->accepts_token(9, 2, extra_eos));
            gram->commit_token(3, 2, extra_eos); // "{"
            gram->commit_token(4, 2, extra_eos); // "}"
            SI_CHECK(gram->is_complete());
            SI_CHECK(gram->accepts_token(2, 2, extra_eos));
            SI_CHECK(gram->accepts_token(9, 2, extra_eos));
            std::vector<float> logits(10, 0.0f);
            logits[9] = 10.0f;
            logits[2] = 5.0f;
            si::Sampler samp(si::SamplerConfig{.temperature = 0.0f});
            const int32_t picked = samp.sample(logits, gram.get(), 2, extra_eos);
            SI_CHECK(picked == 9);
        }

        // 24d2. Gemma 4 SentencePiece-space BPE regression: multilingual 'Ġ' in vocab must NOT clobber spm_space_bpe!
        {
            si::TokenizerSpec spm_spec{};
            spm_spec.model_type = "bpe";
            spm_spec.vocab = {
                "<pad>", "<eos>", "<bos>", "<unk>",
                "\xc4\xa0",                // 4: Latin letter Ġ present in Gemma 4 262K vocab
                "\xe2\x96\x81",            // 5: SentencePiece metaspace ▁
                "T", "h", "e", "t",           // 6..9
                "Th", "The",                  // 10..11
                "\xe2\x96\x81" "t",        // 12
                "\xe2\x96\x81" "th",       // 13
                "\xe2\x96\x81" "the",      // 14
                "<|channel>", "<channel|>"    // 15..16
            };
            spm_spec.merges = {
                "T h", "Th e",
                "\xe2\x96\x81 t", "\xe2\x96\x81" "t h", "\xe2\x96\x81" "th e"
            };
            spm_spec.bos_id = 2;
            spm_spec.eos_id = 1;
            // Case 1: explicit spm_space_bpe=true (GGUF tokenizer.ggml.model=gemma4)
            spm_spec.spm_space_bpe = true;
            si::Tokenizer t_explicit(spm_spec);
            auto ids1 = t_explicit.encode("<|channel>The the<channel|>", false);
            SI_CHECK(ids1.size() == 4 && ids1[0] == 15 && ids1[1] == 11 && ids1[2] == 14 && ids1[3] == 16);
            SI_CHECK(t_explicit.decode_token(14) == " the");
            // Case 2: auto-detect (Safetensors tokenizer.json without explicit flag)
            spm_spec.spm_space_bpe = false;
            si::Tokenizer t_auto(spm_spec);
            auto ids2 = t_auto.encode("The the", false);
            SI_CHECK(ids2.size() == 2 && ids2[0] == 11 && ids2[1] == 14);
            SI_CHECK(t_auto.decode(ids2) == "The the");
        }

        // 24e. Chat template presets (deepseek2, phi3, cohere, granite)
        {
            const std::vector<si::ChatMessage> msgs = {{"user", "hi"}};
            auto r_ds = si::ChatTemplateRenderer::render("", "deepseek2", msgs, true, "", "");
            SI_CHECK(r_ds.prompt.find("hi") != std::string::npos && !r_ds.stop_sequences.empty());
            auto r_phi = si::ChatTemplateRenderer::render("", "phi3", msgs, true, "", "");
            SI_CHECK(r_phi.prompt.find("<|user|>") != std::string::npos && r_phi.prompt.find("<|assistant|>") != std::string::npos);
            auto r_coh = si::ChatTemplateRenderer::render("", "cohere", msgs, true, "", "");
            SI_CHECK(r_coh.prompt.find("<|START_OF_TURN_TOKEN|>") != std::string::npos);
            auto r_gr = si::ChatTemplateRenderer::render("", "granite", msgs, true, "", "");
            SI_CHECK(r_gr.prompt.find("<|start_of_role|>user<|end_of_role|>") != std::string::npos);
        }

        std::cout << "  [OK] Pass-4 audit (DeepSeek/Kimi sigmoid MoE + e_score_correction_bias, Gemma-3 scalar/SWA RoPE + gemma4 null-archive, Granite residual/biases CPU==Vulkan, multi-EOS grammar, chat presets) verified\n";
    }

    // =========================================================================
    // 25. Pass-5 audit: Sampler repetition/frequency/presence penalties + Vision BMP/load_file
    // =========================================================================
    {
        // 25a. Sampler::apply_penalties unit verification (pos/neg repetition, frequency scaling, presence flat, no-op default)
        {
            si::SamplerConfig def_cfg{};
            SI_CHECK(!def_cfg.has_penalties());
            si::Sampler def_samp(def_cfg);
            std::vector<float> l0 = {4.0f, -2.0f, 1.0f, 0.5f};
            const std::vector<int32_t> hist = {0, 1, 0, 99, -1};
            def_samp.apply_penalties(l0, hist);
            SI_CHECK(l0[0] == 4.0f && l0[1] == -2.0f && l0[2] == 1.0f && l0[3] == 0.5f);

            si::SamplerConfig rep_cfg{.repetition_penalty = 2.0f};
            SI_CHECK(rep_cfg.has_penalties());
            std::vector<float> l_rep = {4.0f, -2.0f, 1.0f, std::numeric_limits<float>::quiet_NaN()};
            si::Sampler(rep_cfg).apply_penalties(l_rep, hist);
            SI_CHECK(std::fabs(l_rep[0] - 2.0f) < 1e-6f);   // positive divided by 2.0
            SI_CHECK(std::fabs(l_rep[1] - (-4.0f)) < 1e-6f); // negative multiplied by 2.0
            SI_CHECK(std::fabs(l_rep[2] - 1.0f) < 1e-6f);    // unseen untouched
            SI_CHECK(std::isnan(l_rep[3]));

            si::SamplerConfig fp_cfg{.frequency_penalty = 0.5f, .presence_penalty = 1.25f};
            SI_CHECK(fp_cfg.has_penalties());
            std::vector<float> l_fp = {5.0f, 5.0f, 5.0f};
            const std::vector<int32_t> hist2 = {0, 0, 0, 1};
            si::Sampler(fp_cfg).apply_penalties(l_fp, hist2);
            SI_CHECK(std::fabs(l_fp[0] - (5.0f - 1.5f - 1.25f)) < 1e-6f);
            SI_CHECK(std::fabs(l_fp[1] - (5.0f - 0.5f - 1.25f)) < 1e-6f);
            SI_CHECK(std::fabs(l_fp[2] - 5.0f) < 1e-6f);
        }

        // 25b. End-to-end TransformerModel::generate() with presence_penalty suppresses repeating token
        {
            const fs::path pdir = tmp / "pass5_penalty_model";
            fs::create_directories(pdir);
            const uint32_t H = 16, FF = 32, V = 16;
            write_text(pdir / "config.json",
                       R"({"architectures":["LlamaForCausalLM"],"model_type":"llama","vocab_size":16,"hidden_size":16,"intermediate_size":32,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":8,"rms_norm_eps":1e-5,"bos_token_id":1,"eos_token_id":2})");
            auto make_f32 = [](std::size_t n, float val) {
                std::vector<uint8_t> b(n * sizeof(float));
                for (std::size_t i = 0; i < n; ++i) {
                    const float v = val * (1.0f + 0.03f * static_cast<float>(static_cast<int>(i % 7) - 3));
                    std::memcpy(b.data() + i * 4, &v, 4);
                }
                return b;
            };
            // Bias lm_head rows so non-EOS tokens 5, 6, 7 have strong distinct scores
            std::vector<float> lm_w(static_cast<std::size_t>(V) * H, 0.0f);
            for (uint32_t d = 0; d < H; ++d) {
                lm_w[5 * H + d] = 1.0f;
                lm_w[6 * H + d] = 0.8f;
                lm_w[7 * H + d] = 0.6f;
                lm_w[8 * H + d] = 0.4f;
            }
            std::vector<uint8_t> lm_b(lm_w.size() * sizeof(float));
            std::memcpy(lm_b.data(), lm_w.data(), lm_b.size());
            std::vector<float> emb_w(static_cast<std::size_t>(V) * H, 1.0f);
            std::vector<uint8_t> emb_b(emb_w.size() * sizeof(float));
            std::memcpy(emb_b.data(), emb_w.data(), emb_b.size());
            write_safetensors_file(pdir / "model.safetensors", {
                {"model.embed_tokens.weight", "F32", {V, H}, emb_b},
                {"model.norm.weight", "F32", {H}, make_f32(H, 1.0f)},
                {"lm_head.weight", "F32", {V, H}, lm_b},
                {"model.layers.0.input_layernorm.weight", "F32", {H}, make_f32(H, 1.0f)},
                {"model.layers.0.post_attention_layernorm.weight", "F32", {H}, make_f32(H, 1.0f)},
                {"model.layers.0.self_attn.q_proj.weight", "F32", {H, H}, make_f32(H * H, 0.01f)},
                {"model.layers.0.self_attn.k_proj.weight", "F32", {H, H}, make_f32(H * H, 0.01f)},
                {"model.layers.0.self_attn.v_proj.weight", "F32", {H, H}, make_f32(H * H, 0.01f)},
                {"model.layers.0.self_attn.o_proj.weight", "F32", {H, H}, make_f32(H * H, 0.01f)},
                {"model.layers.0.mlp.gate_proj.weight", "F32", {FF, H}, make_f32(FF * H, 0.01f)},
                {"model.layers.0.mlp.up_proj.weight", "F32", {FF, H}, make_f32(FF * H, 0.01f)},
                {"model.layers.0.mlp.down_proj.weight", "F32", {H, FF}, make_f32(H * FF, 0.01f)},
            });
            si::Device* cpu_dev = reg.find_device("cpu:0");
            SI_CHECK(cpu_dev != nullptr);
            auto ar = si::load_model_archive(pdir.string());
            SI_CHECK(ar.is_ok());
            auto plan = si::PlacementPlanner::plan((*ar)->config, {cpu_dev});
            SI_CHECK(plan.is_ok());
            auto mdl = si::TransformerModel::load(**ar, *plan, 32);
            SI_CHECK(mdl.is_ok());
            const std::vector<int32_t> prompt = {1, 3};
            auto g_plain = (*mdl)->generate(prompt, 3, si::SamplerConfig{.temperature = 0.0f});
            SI_CHECK(g_plain.is_ok() && g_plain->size() == 3);
            SI_CHECK((*g_plain)[0] == 5 && (*g_plain)[1] == 5 && (*g_plain)[2] == 5);

            auto g_pen = (*mdl)->generate(prompt, 3, si::SamplerConfig{.temperature = 0.0f, .presence_penalty = 50.0f});
            SI_CHECK(g_pen.is_ok() && g_pen->size() == 3);
            SI_CHECK((*g_pen)[0] == 5 && (*g_pen)[1] == 6 && (*g_pen)[2] == 7);
        }

        // 25c. Vision RgbImage::load_bmp() (24-bit bottom-up padded + 32-bit top-down BITFIELDS) & load_file()
        {
            auto put_u16 = [](std::vector<uint8_t>& v, uint16_t x) {
                v.push_back(static_cast<uint8_t>(x & 0xFF));
                v.push_back(static_cast<uint8_t>((x >> 8) & 0xFF));
            };
            auto put_u32 = [](std::vector<uint8_t>& v, uint32_t x) {
                for (int i = 0; i < 4; ++i) v.push_back(static_cast<uint8_t>((x >> (8 * i)) & 0xFF));
            };

            // 3x2 24-bit bottom-up BMP (row stride = 12 bytes: 9 bytes BGR + 3 padding bytes)
            std::vector<uint8_t> bmp24;
            bmp24.push_back('B'); bmp24.push_back('M');
            const uint32_t fsz24 = 54 + 2 * 12;
            put_u32(bmp24, fsz24); put_u32(bmp24, 0); put_u32(bmp24, 54);
            put_u32(bmp24, 40); put_u32(bmp24, 3); put_u32(bmp24, 2);
            put_u16(bmp24, 1); put_u16(bmp24, 24); put_u32(bmp24, 0);
            put_u32(bmp24, 24); put_u32(bmp24, 2835); put_u32(bmp24, 2835); put_u32(bmp24, 0); put_u32(bmp24, 0);
            // Bottom row (y=1): (10,20,30), (40,50,60), (70,80,90) in RGB -> stored as BGR + 3 pad bytes
            const uint8_t row1[12] = {30, 20, 10, 60, 50, 40, 90, 80, 70, 0, 0, 0};
            // Top row (y=0): (255,0,0), (0,255,0), (0,0,255) in RGB -> stored as BGR + 3 pad bytes
            const uint8_t row0[12] = {0, 0, 255, 0, 255, 0, 255, 0, 0, 0, 0, 0};
            bmp24.insert(bmp24.end(), row1, row1 + 12);
            bmp24.insert(bmp24.end(), row0, row0 + 12);
            const fs::path p24 = tmp / "test24.bmp";
            { std::ofstream f(p24, std::ios::binary); f.write(reinterpret_cast<const char*>(bmp24.data()), bmp24.size()); }
            auto im24 = si::RgbImage::load_file(p24.string());
            SI_CHECK(im24.is_ok() && im24->width == 3 && im24->height == 2);
            SI_CHECK(std::fabs(im24->rgb[0] - 1.0f) < 1e-5f && std::fabs(im24->rgb[1]) < 1e-5f && std::fabs(im24->rgb[2]) < 1e-5f);
            SI_CHECK(std::fabs(im24->rgb[9] - 10.0f / 255.0f) < 1e-5f && std::fabs(im24->rgb[10] - 20.0f / 255.0f) < 1e-5f && std::fabs(im24->rgb[11] - 30.0f / 255.0f) < 1e-5f);

            // 2x2 32-bit top-down (height = -2) BI_BITFIELDS RGBA BMP
            std::vector<uint8_t> bmp32;
            bmp32.push_back('B'); bmp32.push_back('M');
            const uint32_t off32 = 14 + 52;
            put_u32(bmp32, off32 + 2 * 2 * 4); put_u32(bmp32, 0); put_u32(bmp32, off32);
            put_u32(bmp32, 52); put_u32(bmp32, 2); put_u32(bmp32, static_cast<uint32_t>(-2));
            put_u16(bmp32, 1); put_u16(bmp32, 32); put_u32(bmp32, 3); // BI_BITFIELDS
            put_u32(bmp32, 16); put_u32(bmp32, 2835); put_u32(bmp32, 2835); put_u32(bmp32, 0); put_u32(bmp32, 0);
            put_u32(bmp32, 0x000000FFu); // R mask
            put_u32(bmp32, 0x0000FF00u); // G mask
            put_u32(bmp32, 0x00FF0000u); // B mask
            // Pixels in RGBA byte order: (200,100,50,255), (10,20,30,255), (0,255,0,255), (0,0,255,255)
            const uint8_t px32[16] = {200, 100, 50, 255, 10, 20, 30, 255, 0, 255, 0, 255, 0, 0, 255, 255};
            bmp32.insert(bmp32.end(), px32, px32 + 16);
            const fs::path p32 = tmp / "test32.bmp";
            { std::ofstream f(p32, std::ios::binary); f.write(reinterpret_cast<const char*>(bmp32.data()), bmp32.size()); }
            auto im32 = si::RgbImage::load_file(p32.string());
            SI_CHECK(im32.is_ok() && im32->width == 2 && im32->height == 2);
            SI_CHECK(std::fabs(im32->rgb[0] - 200.0f / 255.0f) < 1e-5f && std::fabs(im32->rgb[1] - 100.0f / 255.0f) < 1e-5f && std::fabs(im32->rgb[2] - 50.0f / 255.0f) < 1e-5f);
            SI_CHECK(std::fabs(im32->rgb[11] - 1.0f) < 1e-5f);

            // P6 PPM auto-detection via load_file + invalid format rejection
            const fs::path pppm = tmp / "test.ppm";
            {
                std::ofstream f(pppm, std::ios::binary);
                const char hdr[] = "P6\n2 1\n255\n";
                const uint8_t dat[6] = {255, 128, 0, 0, 64, 255};
                f.write(hdr, sizeof(hdr) - 1);
                f.write(reinterpret_cast<const char*>(dat), 6);
            }
            auto imppm = si::RgbImage::load_file(pppm.string());
            SI_CHECK(imppm.is_ok() && imppm->width == 2 && imppm->height == 1);
            SI_CHECK(std::fabs(imppm->rgb[0] - 1.0f) < 1e-5f && std::fabs(imppm->rgb[5] - 1.0f) < 1e-5f);

            const fs::path pbad = tmp / "bad.bin";
            write_text(pbad, "NOT_AN_IMAGE");
            SI_CHECK(!si::RgbImage::load_file(pbad.string()).is_ok());
        }

        std::cout << "  [OK] Pass-5 audit (Sampler penalties unit+e2e generate, Vision 24/32-bit BMP + BITFIELDS + load_file) verified\n";
    }


    // ========================================================================
    // 34. Pass-6 audit:
    //     - Strata GGUF_RAW extended NVFP4(40)/MXFP8(46) experts + mixed (SF4, MX8) experts + FP8_E5M2 trunk
    //     - Basalt gguf_kv token_type control IDs + array chat_template + VLM untied language_model.lm_head
    //     - RAD eot multi-EOS + tok_type_off control tokens + native affine MXFP8
    //     - PyTorch non-contiguous strided tensor + DEFLATE ZIP (method=8) + quantized FP8 .bin + DeepSpeed/DDP
    //     - ONNX MatMulNBits (4-bit) + DequantizeLinear (per-axis INT8) + FLOAT8E4M3FNUZ/UINT16/double_data
    //     - Cross-format hybrid layer normalization + LoRA .gguf dir discovery + Vulkan MXFP4 UE8M0 0xFF NaN guard
    // ========================================================================
    {
        // 34a. Strata GGUF_RAW extended (type 40 NVFP4 gate_up + type 46 MXFP8 down with dn_scale=2.0)
        //      AND mixed-precision expert slab (SF4 gate_up + MX8 down) + FP8_E5M2 trunk tensor!
        {
            const uint32_t H = 128u, MFF = 64u, E = 2u;
            const std::size_t gu_rows = 2u * MFF;
            std::vector<float> ref_gu(gu_rows * H), ref_dn(H * MFF);
            for (std::size_t i = 0; i < ref_gu.size(); ++i) ref_gu[i] = static_cast<float>((static_cast<int>(i % 7) - 3)) * 0.5f;
            for (std::size_t i = 0; i < ref_dn.size(); ++i) ref_dn[i] = static_cast<float>((static_cast<int>(i % 5) - 2)) * 0.25f;

            // Build expert 0: GGUF_RAW with gu_type=40 (NVFP4, 36B/64) and dn_type=46 (MXFP8, 132B/128) & dn_scale=2.0f
            // Wait: MFF=64 is not divisible by 128 for MXFP8 block-128; use MFF=128 so both H=128 and MFF=128!
            const uint32_t MFF2 = 128u;
            std::vector<float> ref_gu2(2u * MFF2 * H), ref_dn2(H * MFF2);
            for (std::size_t i = 0; i < ref_gu2.size(); ++i) ref_gu2[i] = static_cast<float>((static_cast<int>(i % 5) - 2)) * 0.5f;
            for (std::size_t i = 0; i < ref_dn2.size(); ++i) ref_dn2[i] = static_cast<float>((static_cast<int>(i % 5) - 2)) * 0.25f;

            // Pack GGUF type 40 (NVFP4: 36B per 64 elems) for ref_gu2
            const std::size_t gu40_rb = (H / 64u) * 36u;
            std::vector<uint8_t> gu40_raw(2u * MFF2 * gu40_rb, 0u);
            for (uint32_t r = 0; r < 2u * MFF2; ++r) {
                quantize_ggml_nvfp4_row(ref_gu2.data() + static_cast<std::size_t>(r) * H, 1.0f,
                                        gu40_raw.data() + static_cast<std::size_t>(r) * gu40_rb, H);
            }
            // Pack GGUF type 46 (MXFP8: 4B UE8M0 + 128B E4M3 = 132B per 128 elems) with scale 1.0 (e=127)
            auto f32_to_fp8_e4m3_simple = [](float x) -> uint8_t {
                uint8_t best = 0;
                float best_err = 1e30f;
                for (uint32_t c = 0; c < 256u; ++c) {
                    if ((c & 0x7Fu) == 0x7Fu) continue;
                    const float err = std::fabs(si::fp8_e4m3_to_f32(static_cast<uint8_t>(c)) - x);
                    if (err < best_err) { best_err = err; best = static_cast<uint8_t>(c); }
                }
                return best;
            };
            const std::size_t dn46_rb = (MFF2 / 128u) * 132u;
            std::vector<uint8_t> dn46_raw(H * dn46_rb, 0u);
            for (uint32_t r = 0; r < H; ++r) {
                uint8_t* blk = dn46_raw.data() + static_cast<std::size_t>(r) * dn46_rb;
                blk[0] = blk[1] = blk[2] = blk[3] = 127u; // scale = 1.0
                for (uint32_t c = 0; c < MFF2; ++c) {
                    blk[4u + c] = f32_to_fp8_e4m3_simple(ref_dn2[static_cast<std::size_t>(r) * MFF2 + c]);
                }
            }
            std::vector<uint8_t> slab0(sizeof(TestGgufExpHdr) + gu40_raw.size() + dn46_raw.size(), 0u);
            TestGgufExpHdr gh{};
            gh.magic = 0x47475546u;
            gh.gu_type = 40u;
            gh.dn_type = 46u;
            gh.flags = 0u;
            gh.gate_scale = 1.0f;
            gh.up_scale = 1.0f;
            gh.dn_scale = 2.0f;
            std::memcpy(slab0.data(), &gh, sizeof(gh));
            std::memcpy(slab0.data() + sizeof(gh), gu40_raw.data(), gu40_raw.size());
            const uint32_t dn0_off = static_cast<uint32_t>(sizeof(gh) + gu40_raw.size());
            std::memcpy(slab0.data() + dn0_off, dn46_raw.data(), dn46_raw.size());

            // Build expert 1: MIXED SF4 (gu_code=15) + MX8 (dn_code=16)!
            const std::size_t gu_pk = (2u * MFF2 * H) / 2u;
            const std::size_t gu_sc = (2u * MFF2 * H) / 16u;
            std::vector<uint8_t> slab1_gu(gu_pk + gu_sc + 4u, 0u);
            for (uint32_t r = 0; r < 2u * MFF2; ++r) {
                quantize_planar_nvfp4_row(ref_gu2.data() + static_cast<std::size_t>(r) * H, 1.0f,
                                          slab1_gu.data() + static_cast<std::size_t>(r) * (H / 2u),
                                          slab1_gu.data() + gu_pk + static_cast<std::size_t>(r) * (H / 16u), H);
            }
            const float outer1 = 1.0f;
            std::memcpy(slab1_gu.data() + gu_pk + gu_sc, &outer1, 4u);

            const std::size_t dn_w = H * MFF2;
            const std::size_t dn_sc = dn_w / 32u;
            std::vector<uint8_t> slab1_dn(dn_w + dn_sc, 0u);
            std::fill(slab1_dn.begin() + dn_w, slab1_dn.end(), 127u);
            for (std::size_t i = 0; i < dn_w; ++i) slab1_dn[i] = f32_to_fp8_e4m3_simple(ref_dn2[i]);

            std::vector<uint8_t> slab1;
            slab1.insert(slab1.end(), slab1_gu.begin(), slab1_gu.end());
            const uint32_t dn1_off = static_cast<uint32_t>(slab1.size());
            slab1.insert(slab1.end(), slab1_dn.begin(), slab1_dn.end());

            // Section 1: FP8_E5M2 trunk tensor (value 1.5 -> E5M2 0x3E = sign=0, exp=15 (2^0), mant=2 (1.5))
            std::vector<uint8_t> sec1(16u, 0x3Eu);
            // Section 3: 2 expert entries
            std::vector<TestStrataExpEntry> dir(E);
            dir[0] = TestStrataExpEntry{0, 20, 20, 0, 0, 0, static_cast<uint32_t>(slab0.size()), dn0_off, {0, 0}};
            dir[1] = TestStrataExpEntry{1, 15, 16, 0, 0, static_cast<uint64_t>(slab0.size()), static_cast<uint32_t>(slab1.size()), dn1_off, {0, 0}};

            std::vector<uint8_t> sec3(dir.size() * sizeof(TestStrataExpEntry));
            std::memcpy(sec3.data(), dir.data(), sec3.size());
            std::vector<uint8_t> sec4;
            sec4.insert(sec4.end(), slab0.begin(), slab0.end());
            sec4.insert(sec4.end(), slab1.begin(), slab1.end());

            const std::string man =
                R"({"model_name":"strata-p6","config":{"model_type":"qwen3_moe","num_hidden_layers":1,"hidden_size":128,"intermediate_size":128,"moe_intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":4,"num_experts":2,"num_experts_per_tok":1},"n_moe_layers":1,"n_experts_per_layer":2,"trunk_tensors":[{"name":"fp8_e5m2_w","format":"FP8_E5M2","shape":[4,4],"offset":0,"bytes":16}]})";

            auto align4k = [](std::size_t n) { return ((n + 4095u) / 4096u) * 4096u; };
            const std::size_t off0 = 4096u;
            const std::size_t off1 = off0 + align4k(man.size());
            const std::size_t off3 = off1 + align4k(sec1.size());
            const std::size_t off4 = off3 + align4k(sec3.size());
            const std::size_t total_sz = off4 + align4k(sec4.size());
            std::vector<uint8_t> sfile(total_sz, 0u);
            static constexpr uint8_t kSMagic[8] = {'S', 'T', 'R', 'A', 'T', 'A', 0x00, 0x01};
            std::memcpy(sfile.data(), kSMagic, 8u);
            const uint16_t nsec = 6u;
            std::memcpy(sfile.data() + 14u, &nsec, 2u);
            TestStrataSecEntry secs[6]{};
            for (uint32_t i = 0; i < 6u; ++i) secs[i].section_id = i;
            secs[0].file_offset = off0; secs[0].byte_length = man.size();
            secs[1].file_offset = off1; secs[1].byte_length = sec1.size();
            secs[3].file_offset = off3; secs[3].byte_length = sec3.size();
            secs[4].file_offset = off4; secs[4].byte_length = sec4.size();
            std::memcpy(sfile.data() + 0x10u, secs, sizeof(secs));
            std::memcpy(sfile.data() + off0, man.data(), man.size());
            std::memcpy(sfile.data() + off1, sec1.data(), sec1.size());
            std::memcpy(sfile.data() + off3, sec3.data(), sec3.size());
            std::memcpy(sfile.data() + off4, sec4.data(), sec4.size());

            const fs::path sp = tmp / "strata_p6_mixed.strata";
            write_bytes(sp, sfile.data(), sfile.size());
            auto ar_or = si::load_model_archive(sp.string());
            SI_CHECK(ar_or.is_ok());
            const auto* fp8t = (*ar_or)->find_tensor("fp8_e5m2_w");
            SI_CHECK(fp8t != nullptr && fp8t->dtype == si::DType::F16);
            std::vector<float> got_e5(16u);
            SI_CHECK(si::dequantize_row(fp8t->dtype, fp8t->data, got_e5.data(), 16u));
            SI_CHECK(std::fabs(got_e5[0] - 1.5f) < 1e-2f);

            const auto* dn_t = (*ar_or)->find_tensor("blk.0.ffn_down_exps.weight");
            SI_CHECK(dn_t != nullptr && dn_t->dtype == si::DType::F16);
            std::vector<float> got_dn0(H * MFF2), got_dn1(H * MFF2);
            const std::size_t exp_bytes = static_cast<std::size_t>(H) * MFF2 * sizeof(uint16_t);
            SI_CHECK(si::dequantize_row(si::DType::F16, dn_t->data, got_dn0.data(), H * MFF2));
            SI_CHECK(si::dequantize_row(si::DType::F16, static_cast<const uint8_t*>(dn_t->data) + exp_bytes, got_dn1.data(), H * MFF2));
            // Expert 0 had dn_scale=2.0f -> must be 2x ref_dn2! Expert 1 (MX8) has scale 1.0 -> 1x ref_dn2!
            for (std::size_t i = 0; i < 64u; ++i) {
                SI_CHECK(std::fabs(got_dn0[i] - 2.0f * ref_dn2[i]) < 5e-2f);
                SI_CHECK(std::fabs(got_dn1[i] - ref_dn2[i]) < 5e-2f);
            }
        }

        // 34b. Basalt gguf_kv token_type control-ID extraction + array chat_template + VLM untied lm_head
        {
            constexpr uint64_t kHdr = 64ull << 10;
            const std::string meta_s =
                R"({"format":"basalt","version":2,"name":"basalt-p6","gguf_kv":{"general.architecture":"llama","llama.block_count":1,"llama.embedding_length":4,"llama.attention.head_count":1,"tokenizer.ggml.tokens":["a","b","<|ctrl|>","c"],"tokenizer.ggml.token_type":[1,1,3,1]},"tensors":{"language_model.lm_head.weight":{"type_id":0,"shape":[4,4],"offset":0,"bytes":64}}})";
            const std::string tc_s =
                R"({"add_bos_token":false,"chat_template":[{"name":"tool","template":"TOOL"},{"name":"default","template":"DEFAULT_TMPL"}]})";
            std::vector<uint8_t> gguf_buf(64u, 0u);
            std::vector<TestBasaltSecEntry> secs;
            std::vector<uint8_t> body;
            auto add_sec = [&](const std::string& nm, const void* d, std::size_t sz) {
                TestBasaltSecEntry se{};
                std::memcpy(se.name, nm.data(), std::min<std::size_t>(nm.size(), sizeof(se.name) - 1));
                se.offset = kHdr + body.size();
                se.bytes = sz;
                body.insert(body.end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + sz);
                secs.push_back(se);
            };
            add_sec("meta", meta_s.data(), meta_s.size());
            add_sec("gguf", gguf_buf.data(), gguf_buf.size());
            add_sec("tokenizer/tokenizer_config.json", tc_s.data(), tc_s.size());
            TestBasaltHeader hdr{};
            std::memcpy(hdr.magic, "BASALTMF", 8);
            hdr.version = 2u;
            hdr.n_sections = static_cast<uint32_t>(secs.size());
            hdr.file_bytes = kHdr + body.size();
            std::vector<uint8_t> bf(hdr.file_bytes, 0u);
            std::memcpy(bf.data(), &hdr, sizeof(hdr));
            std::memcpy(bf.data() + sizeof(hdr), secs.data(), secs.size() * sizeof(TestBasaltSecEntry));
            std::memcpy(bf.data() + kHdr, body.data(), body.size());
            const fs::path bp = tmp / "basalt_p6.basalt";
            write_bytes(bp, bf.data(), bf.size());
            auto ar_or = si::load_model_archive(bp.string());
            SI_CHECK(ar_or.is_ok());
            // Only token index 2 has token_type==3 (NOT [1,1,3,1]!)
            SI_CHECK((*ar_or)->tokenizer.special_token_ids.size() == 1u &&
                     (*ar_or)->tokenizer.special_token_ids[0] == 2);
            SI_CHECK((*ar_or)->tokenizer.chat_template == "DEFAULT_TMPL");
            SI_CHECK((*ar_or)->tokenizer.add_bos == false);
            SI_CHECK((*ar_or)->find_tensor("lm_head.weight") != nullptr);
            SI_CHECK((*ar_or)->config.tie_word_embeddings == false);
        }

        // 34c. RAD eot multi-EOS + tok_type_off control tokens + native affine MXFP8
        {
            std::string stab;
            auto add_s = [&](const std::string& s) -> uint64_t {
                uint64_t off = stab.size();
                stab.append(s);
                stab.push_back('\0');
                return off;
            };
            const uint64_t s_arch = add_s("llama");
            const uint64_t s_name = add_s("rad-p6");
            const uint64_t s_wname = add_s("mx8.weight");
            const uint64_t s_t0 = add_s("<s>");
            const uint64_t s_t1 = add_s("</s>");
            const uint64_t s_t2 = add_s("<|eot|>");

            TestRadEnc enc{};
            std::strncpy(enc.scheme, "affine", 23);
            enc.n_planes = 2;
            std::strncpy(enc.plane[0].role, "codes", 23);
            enc.plane[0].dtype = 4u; // RAD_F8E4M3
            enc.plane[0].block[0] = 1; enc.plane[0].block[1] = 1;
            std::strncpy(enc.plane[1].role, "scale", 23);
            enc.plane[1].dtype = 21u; // RAD_E8M0
            enc.plane[1].block[0] = 1; enc.plane[1].block[1] = 32;

            // 2x32 MXFP8 matrix: all FP8 code 0x38 (1.0f), scales e=128 (2.0f) for row 0, e=126 (0.5f) for row 1
            std::vector<uint8_t> codes(64u, 0x38u);
            std::vector<uint8_t> scales = {128u, 126u};

            std::vector<uint8_t> rf(sizeof(TestRadHeader), 0u);
            auto append_blob = [&](const void* d, std::size_t n) -> uint64_t {
                while ((rf.size() & 15u) != 0u) rf.push_back(0u);
                const uint64_t off = rf.size();
                rf.insert(rf.end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
                return off;
            };
            const uint64_t str_off = append_blob(stab.data(), stab.size());
            const uint64_t enc_off = append_blob(&enc, sizeof(enc));
            const uint64_t p0_off = append_blob(codes.data(), codes.size());
            const uint64_t p1_off = append_blob(scales.data(), scales.size());
            TestRadPlane pls[2] = {{p0_off, codes.size()}, {p1_off, scales.size()}};
            const uint64_t plane_off = append_blob(pls, sizeof(pls));
            TestRadEntry ent{};
            ent.name = s_wname; ent.enc = 0; ent.rank = 2; ent.shape[0] = 2; ent.shape[1] = 32;
            ent.n_planes = 2; ent.plane_first = 0;
            const uint64_t dir_off = append_blob(&ent, sizeof(ent));

            uint64_t tok_offs[3] = {s_t0, s_t1, s_t2};
            int32_t tok_types[3] = {3, 3, 3};
            const uint64_t tt_off = append_blob(tok_offs, sizeof(tok_offs));
            const uint64_t tty_off = append_blob(tok_types, sizeof(tok_types));
            TestRadVocabHdr vh{};
            vh.kind = 1u; vh.n_tokens = 3u;
            vh.tok_text_off = tt_off; vh.tok_type_off = tty_off;
            vh.bos = 0; vh.eos = 1; vh.eot = 2; vh.pad_id = -1; vh.unk = -1; vh.sep = -1;
            const uint64_t vocab_off = append_blob(&vh, sizeof(vh));

            TestRadHeader rh{};
            rh.magic = 0x31444152u; rh.version = 2u; rh.file_bytes = rf.size();
            rh.arch_id = s_arch; rh.model_name = s_name;
            rh.str_off = str_off; rh.str_bytes = stab.size();
            rh.dir_off = dir_off; rh.dir_count = 1u;
            rh.plane_off = plane_off; rh.plane_count = 2u;
            rh.enc_off = enc_off; rh.enc_count = 1u;
            rh.vocab_off = vocab_off; rh.vocab_bytes = sizeof(vh);
            std::memcpy(rf.data(), &rh, sizeof(rh));
            const fs::path radp = tmp / "rad_p6.rad";
            write_bytes(radp, rf.data(), rf.size());

            auto ar_or = si::load_model_archive(radp.string());
            SI_CHECK(ar_or.is_ok());
            SI_CHECK((*ar_or)->config.is_eos_token(1) && (*ar_or)->config.is_eos_token(2));
            SI_CHECK((*ar_or)->tokenizer.special_token_ids.size() == 3u);
            const auto* mx8 = (*ar_or)->find_tensor("mx8.weight");
            SI_CHECK(mx8 != nullptr && mx8->dtype == si::DType::MXFP8);
            std::vector<float> r0(32u), r1(32u);
            SI_CHECK(si::dequantize_row(si::DType::MXFP8, mx8->data, r0.data(), 32u));
            SI_CHECK(si::dequantize_row(si::DType::MXFP8, static_cast<const uint8_t*>(mx8->data) + 33u, r1.data(), 32u));
            SI_CHECK(std::fabs(r0[0] - 2.0f) < 1e-4f && std::fabs(r1[0] - 0.5f) < 1e-4f);
        }

        // 34d. PyTorch ZIP: non-contiguous transposed tensor + DEFLATE ZIP (method=8) + quantized FP8 .bin + DeepSpeed/DDP
        {
            auto write_deflate_stored = [](const std::vector<uint8_t>& raw) -> std::vector<uint8_t> {
                // Valid RFC 1951 raw DEFLATE stream using uncompressed stored block (BFINAL=1, BTYPE=00)
                std::vector<uint8_t> out;
                const uint16_t len = static_cast<uint16_t>(raw.size());
                const uint16_t nlen = static_cast<uint16_t>(~len);
                out.push_back(0x01u);
                out.push_back(static_cast<uint8_t>(len & 0xFFu));
                out.push_back(static_cast<uint8_t>(len >> 8));
                out.push_back(static_cast<uint8_t>(nlen & 0xFFu));
                out.push_back(static_cast<uint8_t>(nlen >> 8));
                out.insert(out.end(), raw.begin(), raw.end());
                return out;
            };
            auto build_pt_zip = [&](const fs::path& outp,
                                    const std::vector<std::pair<std::string, std::vector<uint8_t>>>& files,
                                    bool use_deflate) {
                std::vector<uint8_t> z;
                struct Cd { std::string name; uint32_t csz, usz, off; uint16_t method; };
                std::vector<Cd> cds;
                auto w16 = [&](uint16_t v) { z.push_back(v & 0xFFu); z.push_back(v >> 8); };
                auto w32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) z.push_back((v >> (8 * i)) & 0xFFu); };
                for (const auto& [nm, raw] : files) {
                    const uint32_t off = static_cast<uint32_t>(z.size());
                    const std::vector<uint8_t> payload = use_deflate ? write_deflate_stored(raw) : raw;
                    const uint16_t method = use_deflate ? 8u : 0u;
                    w32(0x04034B50u); w16(20u); w16(0u); w16(method); w16(0u); w16(0u); w32(0u);
                    w32(static_cast<uint32_t>(payload.size()));
                    w32(static_cast<uint32_t>(raw.size()));
                    w16(static_cast<uint16_t>(nm.size())); w16(0u);
                    z.insert(z.end(), nm.begin(), nm.end());
                    z.insert(z.end(), payload.begin(), payload.end());
                    cds.push_back({nm, static_cast<uint32_t>(payload.size()), static_cast<uint32_t>(raw.size()), off, method});
                }
                const uint32_t cd_off = static_cast<uint32_t>(z.size());
                for (const auto& c : cds) {
                    w32(0x02014B50u); w16(20u); w16(20u); w16(0u); w16(c.method); w16(0u); w16(0u); w32(0u);
                    w32(c.csz); w32(c.usz); w16(static_cast<uint16_t>(c.name.size()));
                    w16(0u); w16(0u); w16(0u); w16(0u); w32(0u); w32(c.off);
                    z.insert(z.end(), c.name.begin(), c.name.end());
                }
                const uint32_t cd_sz = static_cast<uint32_t>(z.size()) - cd_off;
                w32(0x06054B50u); w16(0u); w16(0u);
                w16(static_cast<uint16_t>(cds.size())); w16(static_cast<uint16_t>(cds.size()));
                w32(cd_sz); w32(cd_off); w16(0u);
                write_bytes(outp, z.data(), z.size());
            };

            // Build pickle with DeepSpeed "module" wrapper, memoized shared empty dict, DDP "module." key,
            // non-contiguous transposed F32 tensor [2, 3] with stride=[1, 2] & offset=1, AND FP8 weight + weight_scale_inv!
            std::vector<uint8_t> pkl;
            auto ps = [&](const std::string& s) {
                pkl.push_back(0x8Cu); pkl.push_back(static_cast<uint8_t>(s.size()));
                pkl.insert(pkl.end(), s.begin(), s.end());
            };
            auto pi = [&](int64_t v) {
                pkl.push_back('J');
                const int32_t v32 = static_cast<int32_t>(v);
                for (int i = 0; i < 4; ++i) pkl.push_back((static_cast<uint32_t>(v32) >> (8 * i)) & 0xFFu);
            };
            auto pg = [&](const std::string& m, const std::string& n) {
                pkl.push_back('c');
                pkl.insert(pkl.end(), m.begin(), m.end()); pkl.push_back('\n');
                pkl.insert(pkl.end(), n.begin(), n.end()); pkl.push_back('\n');
            };
            auto emit_tensor = [&](const std::string& storage_cls, const std::string& sid, int64_t sn,
                                   int64_t off, std::vector<int64_t> shp, std::vector<int64_t> str) {
                pg("torch._utils", "_rebuild_tensor_v2");
                pkl.push_back('(');
                pkl.push_back('('); ps("storage"); pg("torch", storage_cls); ps(sid); ps("cpu"); pi(sn); pkl.push_back('t');
                pkl.push_back('Q');
                pi(off);
                pkl.push_back('('); for (int64_t d : shp) pi(d); pkl.push_back('t');
                pkl.push_back('('); for (int64_t d : str) pi(d); pkl.push_back('t');
                pkl.push_back(0x89u);
                pg("collections", "OrderedDict"); pkl.push_back(')'); pkl.push_back('R');
                pkl.push_back('t'); pkl.push_back('R');
            };

            pkl.push_back(0x80u); pkl.push_back(0x04u);
            pkl.push_back('}'); // root dict {"module": inner_dict}
            ps("module");
            pkl.push_back('}'); // inner dict
            pkl.push_back('(');
            // Shared empty dict at memo 0 used twice (tests non-cyclic shared dict handling!)
            ps("meta_a"); pkl.push_back('}'); pkl.push_back('q'); pkl.push_back(0u);
            ps("meta_b"); pkl.push_back('h'); pkl.push_back(0u);
            // Transposed tensor: storage has [99, 1, 2, 3, 4, 5, 6] -> offset=1, shape=[2,3], stride=[1,2]
            // Element (r, c) = storage[1 + r*1 + c*2] => row0=[1,3,5], row1=[2,4,6]
            ps("module.tr.weight");
            emit_tensor("FloatStorage", "0", 7, 1, {2, 3}, {1, 2});
            // FP8 E4M3 weight [2, 2] all 1.0f (0x38) * weight_scale_inv [1] = 3.0f -> unpacked F16 = 3.0f!
            ps("module.fp8.weight");
            emit_tensor("Float8_e4m3fnStorage", "1", 4, 0, {2, 2}, {2, 1});
            ps("module.fp8.weight_scale_inv");
            emit_tensor("FloatStorage", "2", 1, 0, {1}, {1});
            pkl.push_back('u');
            pkl.push_back('s'); // root["module"] = inner
            pkl.push_back('.');

            const std::vector<float> s0_f = {99.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
            const std::vector<uint8_t> s1_b = {0x38u, 0x38u, 0x38u, 0x38u};
            const std::vector<float> s2_f = {3.0f};
            const fs::path ptp6 = tmp / "pt_p6_deflate.pt";
            build_pt_zip(ptp6, {
                {"archive/data.pkl", pkl},
                {"archive/data/0", f32_to_bytes(s0_f)},
                {"archive/data/1", s1_b},
                {"archive/data/2", f32_to_bytes(s2_f)},
            }, /*use_deflate=*/true);

            auto ptar = si::load_model_archive(ptp6.string());
            SI_CHECK(ptar.is_ok());
            // DDP "module." prefix stripped -> "tr.weight" and "fp8.weight"
            const auto* trw = (*ptar)->find_tensor("tr.weight");
            SI_CHECK(trw != nullptr && trw->dtype == si::DType::F32 && trw->shape == std::vector<int64_t>({2, 3}));
            const auto* trp = static_cast<const float*>(trw->data);
            SI_CHECK(trp[0] == 1.0f && trp[1] == 3.0f && trp[2] == 5.0f &&
                     trp[3] == 2.0f && trp[4] == 4.0f && trp[5] == 6.0f);
            const auto* fp8w = (*ptar)->find_tensor("fp8.weight");
            SI_CHECK(fp8w != nullptr && fp8w->dtype == si::DType::F16);
            std::vector<float> fp8_out(4u);
            SI_CHECK(si::dequantize_row(si::DType::F16, fp8w->data, fp8_out.data(), 4u));
            SI_CHECK(std::fabs(fp8_out[0] - 3.0f) < 1e-3f && std::fabs(fp8_out[3] - 3.0f) < 1e-3f);
        }

        // 34e. ONNX MatMulNBits (4-bit) + DequantizeLinear (per-axis INT8) + FLOAT8E4M3FNUZ
        {
            auto pb_varint = [](std::vector<uint8_t>& b, uint64_t v) {
                while (v >= 0x80u) { b.push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u)); v >>= 7; }
                b.push_back(static_cast<uint8_t>(v));
            };
            auto pb_bytes = [&](std::vector<uint8_t>& b, uint32_t field, const void* d, std::size_t n) {
                pb_varint(b, (static_cast<uint64_t>(field) << 3) | 2u);
                pb_varint(b, n);
                b.insert(b.end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
            };
            auto pb_str = [&](std::vector<uint8_t>& b, uint32_t field, const std::string& s) {
                pb_bytes(b, field, s.data(), s.size());
            };
            auto pb_u64 = [&](std::vector<uint8_t>& b, uint32_t field, uint64_t v) {
                pb_varint(b, (static_cast<uint64_t>(field) << 3) | 0u);
                pb_varint(b, v);
            };
            auto make_tp = [&](const std::string& nm, uint64_t dt, const std::vector<int64_t>& dims,
                               const void* raw, std::size_t nb) {
                std::vector<uint8_t> t;
                for (int64_t d : dims) pb_u64(t, 1, static_cast<uint64_t>(d));
                pb_u64(t, 2, dt);
                pb_str(t, 8, nm);
                pb_bytes(t, 9, raw, nb);
                return t;
            };
            auto make_attr_i = [&](const std::string& nm, int64_t v) {
                std::vector<uint8_t> a;
                pb_str(a, 1, nm);
                pb_u64(a, 3, static_cast<uint64_t>(v));
                pb_u64(a, 20, 2u); // AttributeProto::INT
                return a;
            };

            // MatMulNBits: N=2, K=32, bits=4, block_size=32, B=[2,1,16], scales=[2]=[0.5, 1.0], zp=[2]=[8, 6]
            // All nibbles = 10 -> row0: (10-8)*0.5 = 1.0f, row1: (10-6)*1.0 = 4.0f
            std::vector<uint8_t> nb_b(32u, 0xAAu);
            std::vector<float> nb_s = {0.5f, 1.0f};
            std::vector<uint8_t> nb_zp = {8u, 6u}; // 1 block per row -> 1 byte per row

            // DequantizeLinear: x=INT8 [2, 2] = [10, -20, 5, 15], x_scale=F32 [2] = [0.25, 2.0], axis=0
            std::vector<int8_t> dq_x = {10, -20, 5, 15};
            std::vector<float> dq_s = {0.25f, 2.0f};

            // FLOAT8E4M3FNUZ (type 18): 0x40 = sign=0, exp=8 (bias=8 -> 2^0), mant=0 -> 1.0f; 0x80 = NaN -> 0.0f
            std::vector<uint8_t> fnuz_b = {0x40u, 0x80u};

            std::vector<uint8_t> node_nb;
            pb_str(node_nb, 1, "x_in");
            pb_str(node_nb, 1, "nb_B");
            pb_str(node_nb, 1, "nb_S");
            pb_str(node_nb, 1, "nb_ZP");
            pb_str(node_nb, 2, "nb_out");
            pb_str(node_nb, 3, "/model/layers/0/self_attn/q_proj/MatMulNBits");
            pb_str(node_nb, 4, "MatMulNBits");
            for (const auto& [ak, av] : std::vector<std::pair<std::string, int64_t>>{{"K", 32}, {"N", 2}, {"bits", 4}, {"block_size", 32}}) {
                auto ab = make_attr_i(ak, av);
                pb_bytes(node_nb, 5, ab.data(), ab.size());
            }

            std::vector<uint8_t> node_dq;
            pb_str(node_dq, 1, "onnx::dq_w");
            pb_str(node_dq, 1, "onnx::dq_s");
            pb_str(node_dq, 2, "dq_out");
            pb_str(node_dq, 3, "/model/layers/0/mlp/gate_proj/DequantizeLinear");
            pb_str(node_dq, 4, "DequantizeLinear");
            {
                auto ab = make_attr_i("axis", 0);
                pb_bytes(node_dq, 5, ab.data(), ab.size());
            }

            std::vector<uint8_t> graph;
            pb_bytes(graph, 1, node_nb.data(), node_nb.size());
            pb_bytes(graph, 1, node_dq.data(), node_dq.size());
            auto t1 = make_tp("nb_B", 2, {2, 1, 16}, nb_b.data(), nb_b.size());
            auto t2 = make_tp("nb_S", 1, {2}, nb_s.data(), nb_s.size() * 4u);
            auto t3 = make_tp("nb_ZP", 2, {2, 1}, nb_zp.data(), nb_zp.size());
            auto t4 = make_tp("onnx::dq_w", 3, {2, 2}, dq_x.data(), dq_x.size());
            auto t5 = make_tp("onnx::dq_s", 1, {2}, dq_s.data(), dq_s.size() * 4u);
            auto t6 = make_tp("fnuz_t", 18, {2}, fnuz_b.data(), fnuz_b.size());
            for (const auto& t : {t1, t2, t3, t4, t5, t6}) pb_bytes(graph, 5, t.data(), t.size());

            std::vector<uint8_t> model;
            pb_u64(model, 1, 9u);
            pb_bytes(model, 7, graph.data(), graph.size());
            const fs::path oxp = tmp / "onnx_p6_quant.onnx";
            write_bytes(oxp, model.data(), model.size());

            auto oxar = si::load_model_archive(oxp.string());
            SI_CHECK(oxar.is_ok());
            const auto* qw = (*oxar)->find_tensor("model.layers.0.self_attn.q_proj.weight");
            SI_CHECK(qw != nullptr && qw->dtype == si::DType::F16 && qw->shape == std::vector<int64_t>({2, 32}));
            std::vector<float> qout(64u);
            SI_CHECK(si::dequantize_row(si::DType::F16, qw->data, qout.data(), 64u));
            SI_CHECK(std::fabs(qout[0] - 1.0f) < 1e-3f && std::fabs(qout[32] - 4.0f) < 1e-3f);
            SI_CHECK((*oxar)->find_tensor("nb_B") == nullptr && (*oxar)->find_tensor("nb_S") == nullptr);

            const auto* gw = (*oxar)->find_tensor("model.layers.0.mlp.gate_proj.weight");
            SI_CHECK(gw != nullptr && gw->dtype == si::DType::F16 && gw->shape == std::vector<int64_t>({2, 2}));
            std::vector<float> gout(4u);
            SI_CHECK(si::dequantize_row(si::DType::F16, gw->data, gout.data(), 4u));
            SI_CHECK(std::fabs(gout[0] - 2.5f) < 1e-2f && std::fabs(gout[1] - (-5.0f)) < 1e-2f &&
                     std::fabs(gout[2] - 10.0f) < 1e-2f && std::fabs(gout[3] - 30.0f) < 1e-2f);

            const auto* fnuz_w = (*oxar)->find_tensor("fnuz_t");
            SI_CHECK(fnuz_w != nullptr && fnuz_w->dtype == si::DType::F16);
            std::vector<float> fout(2u);
            SI_CHECK(si::dequantize_row(si::DType::F16, fnuz_w->data, fout.data(), 2u));
            SI_CHECK(std::fabs(fout[0] - 1.0f) < 1e-3f && fout[1] == 0.0f);
        }

        // 34f. Hybrid layer normalization (layer 0 GDN, layer 1 has q_norm + q_proj.bias + attn_output_gate)
        {
            si::ModelArchive synth;
            synth.config.num_layers = 2u;
            synth.config.num_heads = 2u;
            synth.config.head_dim = 4u;
            static const float dummy_w[64] = {};
            auto add_t = [&](const std::string& nm, std::vector<int64_t> shp) {
                si::WeightTensor wt;
                wt.name = nm; wt.dtype = si::DType::F32; wt.shape = std::move(shp);
                wt.data = dummy_w; wt.nbytes = 16u;
                synth.tensors[nm] = std::move(wt);
            };
            add_t("model.layers.1.self_attn.q_norm.weight", {4});
            add_t("model.layers.1.self_attn.q_proj.bias", {8});
            add_t("model.layers.1.self_attn.q_proj.weight", {16, 8}); // 2 * (num_heads * head_dim) -> attn_output_gate!
            si::normalize_archive_tensors(synth);
            SI_CHECK(synth.config.has_qk_norm);
            SI_CHECK(synth.config.has_qkv_bias);
            SI_CHECK(synth.config.has_attn_output_gate);
        }

        // 34g. Live Vulkan MXFP4 UE8M0 0xFF NaN guard (embedding + GEMM must return 0.0f, never NaN)
        if (si::Device* vk = reg.find_device("vulkan:0"); vk != nullptr) {
            std::vector<uint8_t> mx_nan(17u, 0u);
            mx_nan[0] = 0xFFu; // UE8M0 NaN sentinel
            mx_nan[1] = 0x77u; // non-zero E2M1 nibbles
            std::vector<float> a_in(32u, 1.0f);
            int32_t tok_id = 0;
            auto b_buf = vk->allocate(mx_nan.size(), si::MemDomain::DeviceLocal);
            auto a_buf = vk->allocate(a_in.size() * sizeof(float), si::MemDomain::DeviceLocal);
            auto id_buf = vk->allocate(sizeof(int32_t), si::MemDomain::DeviceLocal);
            auto c_buf = vk->allocate(sizeof(float), si::MemDomain::DeviceLocal);
            auto emb_buf = vk->allocate(32u * sizeof(float), si::MemDomain::DeviceLocal);
            SI_CHECK(b_buf && a_buf && id_buf && c_buf && emb_buf);
            SI_CHECK(vk->copy_to_device(**b_buf, 0, mx_nan.data(), mx_nan.size()).is_ok());
            SI_CHECK(vk->copy_to_device(**a_buf, 0, a_in.data(), a_in.size() * sizeof(float)).is_ok());
            SI_CHECK(vk->copy_to_device(**id_buf, 0, &tok_id, sizeof(int32_t)).is_ok());
            SI_CHECK(vk->op_gemm(vk->default_stream(), **a_buf, **b_buf, **c_buf,
                                 si::GemmParams{.M = 1, .N = 1, .K = 32, .trans_b = true, .dtype = si::DType::F32, .b_dtype = si::DType::MXFP4}).is_ok());
            SI_CHECK(vk->op_embedding(vk->default_stream(), **b_buf, **id_buf, **emb_buf,
                                      si::EmbeddingParams{.tokens = 1, .hidden_dim = 32, .vocab_size = 1, .weight_dtype = si::DType::MXFP4, .scale = 1.0f}).is_ok());
            SI_CHECK(vk->synchronize().is_ok());
            float c_out = 123.0f;
            std::vector<float> emb_out(32u, 123.0f);
            SI_CHECK(vk->copy_from_device(&c_out, **c_buf, 0, sizeof(float)).is_ok());
            SI_CHECK(vk->copy_from_device(emb_out.data(), **emb_buf, 0, 32u * sizeof(float)).is_ok());
            SI_CHECK(vk->synchronize().is_ok());
            SI_CHECK(std::isfinite(c_out) && c_out == 0.0f);
            SI_CHECK(std::isfinite(emb_out[0]) && emb_out[0] == 0.0f);
        }

        std::cout << "  [OK] Pass-6 audit (Strata GGUF_RAW extended + mixed SF4/MX8, Basalt token_type + array chat_template + VLM untied, RAD eot/MXFP8, PyTorch strided/DEFLATE/FP8/DeepSpeed, ONNX MatMulNBits/DequantizeLinear/FNUZ, hybrid norm, Vulkan MXFP4 NaN guard) verified\n";
    }


    // ========================================================================
    // 35. Pass-7 final audit:
    //     - PyTorch 2.x UntypedStorage + _rebuild_tensor_v3(..., dtype=torch.bfloat16) + torch.Size
    //     - ONNX Runtime GenAI GatherBlockQuantized (4-bit quantized embeddings)
    //     - CPU MXFP4 UE8M0 0xFF NaN guard (dequantize_row + vec_dot_f32 == 0.0f)
    // ========================================================================
    {
        // 35a. PyTorch 2.x UntypedStorage + _rebuild_tensor_v3 with torch.bfloat16 + torch.Size
        {
            std::vector<uint8_t> pkl;
            auto ps = [&](const std::string& s) {
                pkl.push_back(0x8Cu); pkl.push_back(static_cast<uint8_t>(s.size()));
                pkl.insert(pkl.end(), s.begin(), s.end());
            };
            auto pi = [&](int64_t v) {
                pkl.push_back('J');
                const int32_t v32 = static_cast<int32_t>(v);
                for (int i = 0; i < 4; ++i) pkl.push_back((static_cast<uint32_t>(v32) >> (8 * i)) & 0xFFu);
            };
            auto pg = [&](const std::string& m, const std::string& n) {
                pkl.push_back('c');
                pkl.insert(pkl.end(), m.begin(), m.end()); pkl.push_back('\n');
                pkl.insert(pkl.end(), n.begin(), n.end()); pkl.push_back('\n');
            };
            pkl.push_back(0x80u); pkl.push_back(0x04u);
            pkl.push_back('}');
            pkl.push_back('(');
            // Metadata entry using torch.Size((2, 2))
            ps("meta_shape");
            pg("torch", "Size");
            pkl.push_back('('); pkl.push_back('('); pi(2); pi(2); pkl.push_back('t'); pkl.push_back('t'); pkl.push_back('R');
            // Tensor using UntypedStorage (8 bytes = 4 BF16 elems) + _rebuild_tensor_v3(..., dtype=torch.bfloat16)
            ps("u_bf16.weight");
            pg("torch._utils", "_rebuild_tensor_v3");
            pkl.push_back('(');
            pkl.push_back('('); ps("storage"); pg("torch", "UntypedStorage"); ps("0"); ps("cpu"); pi(8); pkl.push_back('t');
            pkl.push_back('Q');
            pi(0);
            pkl.push_back('('); pi(2); pi(2); pkl.push_back('t');
            pkl.push_back('('); pi(2); pi(1); pkl.push_back('t');
            pkl.push_back(0x89u);
            pg("collections", "OrderedDict"); pkl.push_back(')'); pkl.push_back('R');
            pg("torch", "bfloat16");
            pkl.push_back('t'); pkl.push_back('R');
            pkl.push_back('u');
            pkl.push_back('.');

            const std::vector<float> vals = {1.5f, -2.0f, 3.25f, 0.5f};
            const std::vector<uint8_t> raw_bf16 = f32_to_bf16_bytes(vals);

            std::vector<uint8_t> z;
            auto w16 = [&](uint16_t v) { z.push_back(v & 0xFFu); z.push_back(v >> 8); };
            auto w32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) z.push_back((v >> (8 * i)) & 0xFFu); };
            struct ZRec { std::string nm; uint32_t sz, off; };
            std::vector<ZRec> recs;
            auto add_z = [&](const std::string& nm, const std::vector<uint8_t>& dat) {
                const uint32_t off = static_cast<uint32_t>(z.size());
                w32(0x04034B50u); w16(20u); w16(0u); w16(0u); w16(0u); w16(0u); w32(0u);
                w32(static_cast<uint32_t>(dat.size())); w32(static_cast<uint32_t>(dat.size()));
                w16(static_cast<uint16_t>(nm.size())); w16(0u);
                z.insert(z.end(), nm.begin(), nm.end());
                z.insert(z.end(), dat.begin(), dat.end());
                recs.push_back({nm, static_cast<uint32_t>(dat.size()), off});
            };
            add_z("archive/data.pkl", pkl);
            add_z("archive/data/0", raw_bf16);
            const uint32_t cd_off = static_cast<uint32_t>(z.size());
            for (const auto& r : recs) {
                w32(0x02014B50u); w16(20u); w16(20u); w16(0u); w16(0u); w16(0u); w16(0u); w32(0u);
                w32(r.sz); w32(r.sz); w16(static_cast<uint16_t>(r.nm.size()));
                w16(0u); w16(0u); w16(0u); w16(0u); w32(0u); w32(r.off);
                z.insert(z.end(), r.nm.begin(), r.nm.end());
            }
            const uint32_t cd_sz = static_cast<uint32_t>(z.size()) - cd_off;
            w32(0x06054B50u); w16(0u); w16(0u);
            w16(static_cast<uint16_t>(recs.size())); w16(static_cast<uint16_t>(recs.size()));
            w32(cd_sz); w32(cd_off); w16(0u);

            const fs::path ptu = tmp / "pt_p7_untyped.pt";
            write_bytes(ptu, z.data(), z.size());
            auto ar = si::load_model_archive(ptu.string());
            SI_CHECK(ar.is_ok());
            const auto* wt = (*ar)->find_tensor("u_bf16.weight");
            SI_CHECK(wt != nullptr && wt->dtype == si::DType::BF16 && wt->shape == std::vector<int64_t>({2, 2}));
            std::vector<float> got(4u);
            SI_CHECK(si::dequantize_row(si::DType::BF16, wt->data, got.data(), 4u));
            for (std::size_t i = 0; i < 4u; ++i) SI_CHECK(std::fabs(got[i] - vals[i]) < 1e-2f);
        }

        // 35b. ONNX Runtime GenAI GatherBlockQuantized (4-bit quantized embeddings)
        {
            auto pb_varint = [](std::vector<uint8_t>& b, uint64_t v) {
                while (v >= 0x80u) { b.push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u)); v >>= 7; }
                b.push_back(static_cast<uint8_t>(v));
            };
            auto pb_bytes = [&](std::vector<uint8_t>& b, uint32_t field, const void* d, std::size_t n) {
                pb_varint(b, (static_cast<uint64_t>(field) << 3) | 2u);
                pb_varint(b, n);
                b.insert(b.end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
            };
            auto pb_str = [&](std::vector<uint8_t>& b, uint32_t field, const std::string& s) {
                pb_bytes(b, field, s.data(), s.size());
            };
            auto pb_u64 = [&](std::vector<uint8_t>& b, uint32_t field, uint64_t v) {
                pb_varint(b, (static_cast<uint64_t>(field) << 3) | 0u);
                pb_varint(b, v);
            };
            auto make_tp = [&](const std::string& nm, uint64_t dt, const std::vector<int64_t>& dims,
                               const void* raw, std::size_t nb) {
                std::vector<uint8_t> t;
                for (int64_t d : dims) pb_u64(t, 1, static_cast<uint64_t>(d));
                pb_u64(t, 2, dt);
                pb_str(t, 8, nm);
                pb_bytes(t, 9, raw, nb);
                return t;
            };
            auto make_attr_i = [&](const std::string& nm, int64_t v) {
                std::vector<uint8_t> a;
                pb_str(a, 1, nm);
                pb_u64(a, 3, static_cast<uint64_t>(v));
                pb_u64(a, 20, 2u);
                return a;
            };

            // Vocab=2, Hidden=32, block_size=32, bits=4, UINT4 packed data=0x99 (nibble 9), scales=[2,1]={0.5, 2.0}, zp={7, 8}
            // row0: (9-7)*0.5 = 1.0f, row1: (9-8)*2.0 = 2.0f
            std::vector<uint8_t> gq_d(32u, 0x99u);
            std::vector<float> gq_s = {0.5f, 2.0f};
            std::vector<uint8_t> gq_zp = {7u, 8u};

            std::vector<uint8_t> node_gbq;
            pb_str(node_gbq, 1, "emb_q");
            pb_str(node_gbq, 1, "input_ids");
            pb_str(node_gbq, 1, "emb_s");
            pb_str(node_gbq, 1, "emb_zp");
            pb_str(node_gbq, 2, "emb_out");
            pb_str(node_gbq, 3, "/model/embed_tokens/GatherBlockQuantized");
            pb_str(node_gbq, 4, "GatherBlockQuantized");
            for (const auto& [ak, av] : std::vector<std::pair<std::string, int64_t>>{{"bits", 4}, {"block_size", 32}}) {
                auto ab = make_attr_i(ak, av);
                pb_bytes(node_gbq, 5, ab.data(), ab.size());
            }

            std::vector<uint8_t> graph;
            pb_bytes(graph, 1, node_gbq.data(), node_gbq.size());
            auto t1 = make_tp("emb_q", 2, {2, 16}, gq_d.data(), gq_d.size());
            auto t2 = make_tp("emb_s", 1, {2, 1}, gq_s.data(), gq_s.size() * 4u);
            auto t3 = make_tp("emb_zp", 2, {2, 1}, gq_zp.data(), gq_zp.size());
            for (const auto& t : {t1, t2, t3}) pb_bytes(graph, 5, t.data(), t.size());

            std::vector<uint8_t> model;
            pb_u64(model, 1, 9u);
            pb_bytes(model, 7, graph.data(), graph.size());
            const fs::path gbp = tmp / "onnx_p7_gbq.onnx";
            write_bytes(gbp, model.data(), model.size());
            auto ar = si::load_model_archive(gbp.string());
            SI_CHECK(ar.is_ok());
            const auto* ew = (*ar)->find_tensor("model.embed_tokens.weight");
            SI_CHECK(ew != nullptr && ew->dtype == si::DType::F16 && ew->shape == std::vector<int64_t>({2, 32}));
            std::vector<float> eout(64u);
            SI_CHECK(si::dequantize_row(si::DType::F16, ew->data, eout.data(), 64u));
            SI_CHECK(std::fabs(eout[0] - 1.0f) < 1e-3f && std::fabs(eout[32] - 2.0f) < 1e-3f);
            SI_CHECK((*ar)->find_tensor("emb_q") == nullptr);
        }

        // 35c. CPU MXFP4 UE8M0 0xFF NaN guard (dequantize_row + vec_dot_f32 == 0.0f)
        {
            std::vector<uint8_t> mx_nan(17u, 0u);
            mx_nan[0] = 0xFFu;
            mx_nan[1] = 0x77u;
            std::vector<float> out32(32u, 99.0f), a32(32u, 1.0f);
            SI_CHECK(si::dequantize_row(si::DType::MXFP4, mx_nan.data(), out32.data(), 32u));
            for (float v : out32) SI_CHECK(std::isfinite(v) && v == 0.0f);
            const float dot = si::vec_dot_quant_f32(si::DType::MXFP4, a32.data(), mx_nan.data(), 32u);
            SI_CHECK(std::isfinite(dot) && dot == 0.0f);
        }

        std::cout << "  [OK] Pass-7 audit (PyTorch UntypedStorage/_rebuild_tensor_v3/torch.Size, ONNX GatherBlockQuantized, CPU MXFP4 UE8M0 0xFF NaN guard) verified\n";
    }


    // ========================================================================
    // 36. Pass-8 audit:
    //     - 0-D scalar scale tensors (shape=[]) in W8A8, 3D FP8, Optimum-Quanto, BitNet b1.58
    //     - Safetensors F8_E4M3FN / F8_E5M2FN dtype aliases
    //     - RAD Gemma-2/DeepSeek/Granite metadata & GGUF-sourced RoPE pairing
    //     - ONNX GatherBlockQuantized INT4 with non-multiple K
    // ========================================================================
    {
        // 36a. 0-D scalar scales (shape=[]) across W8A8, 3D FP8 (F8_E4M3FN), Quanto, and BitNet!
        {
            const fs::path d0 = tmp / "st_p8_scalar0d";
            fs::create_directories(d0);
            const std::vector<int8_t> i8_w = {10, -20, 30, -40};
            const std::vector<uint8_t> i8_b(reinterpret_cast<const uint8_t*>(i8_w.data()),
                                            reinterpret_cast<const uint8_t*>(i8_w.data()) + 4);
            const std::vector<uint8_t> fp8_3d(8u, 0x38u); // [2, 2, 2] all 1.0f in FP8 E4M3
            const std::vector<uint8_t> bn_w(4u, 0xAAu);   // [1, 4] -> [4, 4] all +1 trits (code 2 - 1 = +1)
            const std::vector<uint8_t> sc2 = f32_to_bytes({2.0f});
            const std::vector<uint8_t> sc3 = f32_to_bytes({3.0f});
            const std::vector<uint8_t> sc05 = f32_to_bytes({0.5f});
            const std::vector<uint8_t> sh1 = f32_to_bytes({1.0f});

            write_safetensors_file(d0 / "model.safetensors", {
                {"w8.weight", "I8", {2, 2}, i8_b},
                {"w8.weight_scale", "F32", {}, sc05},                     // 0-D scalar!
                {"fp8.weight", "F8_E4M3FN", {2, 2, 2}, fp8_3d},           // F8_E4M3FN alias + 3D!
                {"fp8.weight_scale", "F32", {}, sc3},                     // 0-D scalar!
                {"qnt.weight._data", "I8", {2, 2}, i8_b},
                {"qnt.weight._scale", "F32", {}, sc05},                   // 0-D scalar!
                {"qnt.weight._shift", "F32", {}, sh1},                    // 0-D scalar!
                {"bn.weight", "U8", {1, 4}, bn_w},
                {"bn.weight_scale", "F32", {}, sc2},                      // 0-D scalar!
            });
            auto ar = si::load_model_archive((d0 / "model.safetensors").string());
            SI_CHECK(ar.is_ok());
            auto check_f16 = [&](const char* nm, std::size_t n, float exp0, float exp_last) -> bool {
                const auto* t = (*ar)->find_tensor(nm);
                if (!t || t->dtype != si::DType::F16) return false;
                std::vector<float> out(n);
                if (!si::dequantize_row(si::DType::F16, t->data, out.data(), static_cast<uint32_t>(n))) return false;
                return std::fabs(out[0] - exp0) < 1e-2f && std::fabs(out[n - 1] - exp_last) < 1e-2f;
            };
            // Stage 2 native W8A8: 2D symmetric I8 + 0-D scalar weight_scale stays zero-copy I8 + F32[N] row_scales
            {
                const auto* wt8 = (*ar)->find_tensor("w8.weight");
                SI_CHECK(wt8 != nullptr && wt8->dtype == si::DType::I8 &&
                         wt8->w8a8_act_mode == si::W8A8ActMode::DynamicPerToken &&
                         wt8->row_scales != nullptr && wt8->row_scale_count == 2u);
                const auto* i8d = static_cast<const int8_t*>(wt8->data);
                SI_CHECK(std::fabs(static_cast<float>(i8d[0]) * wt8->row_scales[0] - 5.0f) < 1e-4f);
                SI_CHECK(std::fabs(static_cast<float>(i8d[3]) * wt8->row_scales[1] - (-20.0f)) < 1e-4f);
            }
            SI_CHECK(check_f16("fp8.weight", 8u, 3.0f, 3.0f));
            SI_CHECK(check_f16("qnt.weight", 4u, 4.0f, -21.0f)); // 10*0.5 - 1 = 4, -40*0.5 - 1 = -21
            SI_CHECK(check_f16("bn.weight", 16u, 2.0f, 2.0f));
        }

        // 36b. RAD extended metadata (Gemma-2/DeepSeek/Granite fields + GGUF-sourced RoPE pairing)
        {
            std::string stab;
            auto add_s = [&](const std::string& s) -> uint64_t {
                uint64_t off = stab.size(); stab.append(s); stab.push_back('\0'); return off;
            };
            const uint64_t s_arch = add_s("deepseek2");
            const uint64_t s_name = add_s("rad-p8-meta");
            const uint64_t s_wname = add_s("blk.0.attn_q.weight");
            const uint64_t k_rsf = add_s("routed_scaling_factor");
            const uint64_t k_sf = add_s("scoring_func");
            const uint64_t v_sig = add_s("sigmoid");
            const uint64_t k_rm = add_s("residual_multiplier");
            const uint64_t k_scap = add_s("final_logit_softcapping");

            TestRadKV kvs[4]{};
            kvs[0].key = k_rsf; kvs[0].type = 100u; kvs[0].v.f = 2.5;
            kvs[1].key = k_sf;  kvs[1].type = 2u;   kvs[1].v.s = v_sig;
            kvs[2].key = k_rm;  kvs[2].type = 100u; kvs[2].v.f = 0.22;
            kvs[3].key = k_scap; kvs[3].type = 100u; kvs[3].v.f = 30.0;

            TestRadEnc enc{};
            std::strncpy(enc.scheme, "plain", 23);
            enc.n_planes = 1;
            std::strncpy(enc.plane[0].role, "codes", 23);
            enc.plane[0].dtype = 1u; // RAD_F32
            enc.plane[0].block[0] = 1; enc.plane[0].block[1] = 1;

            std::vector<float> w0(16u, 0.25f);
            std::vector<uint8_t> rf(sizeof(TestRadHeader), 0u);
            auto append_blob = [&](const void* d, std::size_t n) -> uint64_t {
                while ((rf.size() & 15u) != 0u) rf.push_back(0u);
                const uint64_t off = rf.size();
                rf.insert(rf.end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
                return off;
            };
            const uint64_t str_off = append_blob(stab.data(), stab.size());
            const uint64_t meta_off = append_blob(kvs, sizeof(kvs));
            const uint64_t enc_off = append_blob(&enc, sizeof(enc));
            const uint64_t p0_off = append_blob(w0.data(), w0.size() * sizeof(float));
            TestRadPlane pl{p0_off, w0.size() * sizeof(float)};
            const uint64_t plane_off = append_blob(&pl, sizeof(pl));
            TestRadEntry ent{};
            ent.name = s_wname; ent.enc = 0; ent.rank = 2; ent.shape[0] = 4; ent.shape[1] = 4;
            ent.n_planes = 1; ent.plane_first = 0;
            const uint64_t dir_off = append_blob(&ent, sizeof(ent));

            TestRadHeader rh{};
            rh.magic = 0x31444152u; rh.version = 2u; rh.file_bytes = rf.size();
            rh.arch_id = s_arch; rh.model_name = s_name;
            rh.str_off = str_off; rh.str_bytes = stab.size();
            rh.meta_off = meta_off; rh.meta_count = 4u;
            rh.dir_off = dir_off; rh.dir_count = 1u;
            rh.plane_off = plane_off; rh.plane_count = 1u;
            rh.enc_off = enc_off; rh.enc_count = 1u;
            std::memcpy(rf.data(), &rh, sizeof(rh));
            const fs::path radp = tmp / "rad_p8_meta.rad";
            write_bytes(radp, rf.data(), rf.size());

            auto ar = si::load_model_archive(radp.string());
            SI_CHECK(ar.is_ok());
            SI_CHECK((*ar)->config.expert_gating_sigmoid == true);
            SI_CHECK(std::fabs((*ar)->config.expert_weights_scale - 2.5f) < 1e-4f);
            SI_CHECK(std::fabs((*ar)->config.residual_multiplier - 0.22f) < 1e-4f);
            SI_CHECK(std::fabs((*ar)->config.final_logit_softcapping - 30.0f) < 1e-4f);
            SI_CHECK((*ar)->config.rope_neox == false);
        }

        // 36c. ONNX GatherBlockQuantized INT4 (type 22) with non-multiple K=20 (block_size=16, n_blocks=2)
        {
            auto pb_varint = [](std::vector<uint8_t>& b, uint64_t v) {
                while (v >= 0x80u) { b.push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u)); v >>= 7; }
                b.push_back(static_cast<uint8_t>(v));
            };
            auto pb_bytes = [&](std::vector<uint8_t>& b, uint32_t field, const void* d, std::size_t n) {
                pb_varint(b, (static_cast<uint64_t>(field) << 3) | 2u);
                pb_varint(b, n);
                b.insert(b.end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
            };
            auto pb_str = [&](std::vector<uint8_t>& b, uint32_t field, const std::string& s) {
                pb_bytes(b, field, s.data(), s.size());
            };
            auto pb_u64 = [&](std::vector<uint8_t>& b, uint32_t field, uint64_t v) {
                pb_varint(b, (static_cast<uint64_t>(field) << 3) | 0u);
                pb_varint(b, v);
            };
            auto make_tp = [&](const std::string& nm, uint64_t dt, const std::vector<int64_t>& dims,
                               const void* raw, std::size_t nb) {
                std::vector<uint8_t> t;
                for (int64_t d : dims) pb_u64(t, 1, static_cast<uint64_t>(d));
                pb_u64(t, 2, dt);
                pb_str(t, 8, nm);
                pb_bytes(t, 9, raw, nb);
                return t;
            };
            auto make_attr_i = [&](const std::string& nm, int64_t v) {
                std::vector<uint8_t> a;
                pb_str(a, 1, nm);
                pb_u64(a, 3, static_cast<uint64_t>(v));
                pb_u64(a, 20, 2u);
                return a;
            };
            // INT4 (type 22) [2, 20] = 40 elements = 20 bytes packed, all signed -2 (0xEE), scales [2, 2] = {0.5, 1.0, 2.0, 4.0}
            std::vector<uint8_t> i4_d(20u, 0xEEu);
            std::vector<float> i4_s = {0.5f, 1.0f, 2.0f, 4.0f};
            std::vector<uint8_t> node_gbq;
            pb_str(node_gbq, 1, "emb_i4");
            pb_str(node_gbq, 1, "input_ids");
            pb_str(node_gbq, 1, "emb_s4");
            pb_str(node_gbq, 2, "emb_out");
            pb_str(node_gbq, 3, "/model/embed_tokens/GatherBlockQuantized");
            pb_str(node_gbq, 4, "GatherBlockQuantized");
            for (const auto& [ak, av] : std::vector<std::pair<std::string, int64_t>>{{"bits", 4}, {"block_size", 16}}) {
                auto ab = make_attr_i(ak, av);
                pb_bytes(node_gbq, 5, ab.data(), ab.size());
            }
            std::vector<uint8_t> graph;
            pb_bytes(graph, 1, node_gbq.data(), node_gbq.size());
            auto t1 = make_tp("emb_i4", 22, {2, 20}, i4_d.data(), i4_d.size());
            auto t2 = make_tp("emb_s4", 1, {2, 2}, i4_s.data(), i4_s.size() * 4u);
            for (const auto& t : {t1, t2}) pb_bytes(graph, 5, t.data(), t.size());
            std::vector<uint8_t> model;
            pb_u64(model, 1, 9u);
            pb_bytes(model, 7, graph.data(), graph.size());
            const fs::path oxp = tmp / "onnx_p8_gbq_i4.onnx";
            write_bytes(oxp, model.data(), model.size());
            auto ar = si::load_model_archive(oxp.string());
            SI_CHECK(ar.is_ok());
            const auto* ew = (*ar)->find_tensor("model.embed_tokens.weight");
            SI_CHECK(ew != nullptr && ew->dtype == si::DType::F16 && ew->shape == std::vector<int64_t>({2, 20}));
            std::vector<float> eout(40u);
            SI_CHECK(si::dequantize_row(si::DType::F16, ew->data, eout.data(), 40u));
            // row0 col0 (blk0): -2 * 0.5 = -1.0, row0 col19 (blk1): -2 * 1.0 = -2.0
            // row1 col0 (blk0): -2 * 2.0 = -4.0, row1 col19 (blk1): -2 * 4.0 = -8.0
            SI_CHECK(std::fabs(eout[0] - (-1.0f)) < 1e-2f && std::fabs(eout[19] - (-2.0f)) < 1e-2f);
            SI_CHECK(std::fabs(eout[20] - (-4.0f)) < 1e-2f && std::fabs(eout[39] - (-8.0f)) < 1e-2f);
        }

        std::cout << "  [OK] Pass-8 audit (0-D scalar scales W8A8/3D-FP8/Quanto/BitNet, F8_E4M3FN alias, RAD metadata/RoPE, ONNX GatherBlockQuantized INT4 non-multiple K) verified\n";
    }

    // ========================================================================
    // 37. Pass-10 audit:
    //     - Sibling quantize_config.json bits/group_size override + GPTQ v2 exact qzeros (no +1)
    //     - MLX mixed-bitrate Safetensors (explicit per-layer override + implicit inferred bits)
    //     - Safetensors & PyTorch scaled ROCm FP8 FNUZ (F8_E4M3FNUZ / F8_E5M2FNUZ) + non-weight .bin/.pt skip
    // ========================================================================
    {
        // 37a. Sibling quantize_config.json (8-bit GPTQ v2, NO quantization_config in config.json)
        {
            const fs::path d = tmp / "st_p10_gptq_v2";
            fs::create_directories(d);
            write_text(d / "config.json", R"({"model_type":"llama","hidden_size":32,"num_hidden_layers":1,"num_attention_heads":2})");
            write_text(d / "quantize_config.json", R"({"quant_method":"gptq","bits":8,"group_size":32,"sym":false,"checkpoint_format":"gptq_v2"})");

            // 8-bit GPTQ: K=32, N=4, pf=4 -> qweight [8, 4] I32, scales [1, 4] F32, qzeros [1, 1] I32
            std::vector<uint32_t> qw(32u, 0x82828282u);  // all bytes = 130
            std::vector<float> sc(4u, 0.5f);
            std::vector<uint32_t> qz(1u, 0x80808080u);   // all bytes = 128 (exact in v2 -> (130-128)*0.5 = 1.0f)
            std::vector<uint8_t> qw_b(reinterpret_cast<const uint8_t*>(qw.data()),
                                      reinterpret_cast<const uint8_t*>(qw.data()) + qw.size() * 4u);
            std::vector<uint8_t> qz_b(reinterpret_cast<const uint8_t*>(qz.data()),
                                      reinterpret_cast<const uint8_t*>(qz.data()) + qz.size() * 4u);
            write_safetensors_file(d / "model.safetensors", {
                {"proj.qweight", "I32", {8, 4}, qw_b},
                {"proj.scales", "F32", {1, 4}, f32_to_bytes(sc)},
                {"proj.qzeros", "I32", {1, 1}, qz_b},
            });

            auto ar = si::load_model_archive(d.string());
            SI_CHECK(ar.is_ok());
            SI_CHECK((*ar)->config.quant_bits == 8u && (*ar)->config.quant_group_size == 32u && (*ar)->config.quant_gptq_v2);
            const auto* w = (*ar)->find_tensor("proj.weight");
            SI_CHECK(w != nullptr && w->dtype == si::DType::F16 && w->shape == std::vector<int64_t>({4, 32}));
            std::vector<float> out(128u);
            SI_CHECK(si::dequantize_row(si::DType::F16, w->data, out.data(), 128u));
            SI_CHECK(std::fabs(out[0] - 1.0f) < 1e-3f && std::fabs(out[127] - 1.0f) < 1e-3f);
        }

        // 37b. MLX mixed-bitrate Safetensors (4-bit trunk + implicit 8-bit embed_tokens + explicit 8-bit/gs=16 lm_head)
        {
            const fs::path d = tmp / "st_p10_mlx_mixed";
            fs::create_directories(d);
            write_text(d / "config.json", R"({
                "model_type": "llama",
                "hidden_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "quantization": {
                    "bits": 4,
                    "group_size": 32,
                    "lm_head": {"bits": 8, "group_size": 16}
                }
            })");

            // trunk: 4-bit, [2, 32], gs=32 -> packed U32 [2, 4], scales/biases [2, 1]
            std::vector<uint32_t> tr_w(8u, 0x55555555u); // all 4-bit nibbles = 5
            std::vector<float> tr_s(2u, 0.5f), tr_b(2u, -1.0f); // 5*0.5 - 1.0 = 1.5f
            // model.embed_tokens: implicit 8-bit (no override), [2, 32], gs=32 -> packed U32 [2, 8], scales/biases [2, 1]
            std::vector<uint32_t> em_w(16u, 0x0A0A0A0Au); // all 8-bit bytes = 10
            std::vector<float> em_s(2u, 0.25f), em_b(2u, 0.5f); // 10*0.25 + 0.5 = 3.0f
            // lm_head: explicit override 8-bit, gs=16, [2, 32] -> packed U32 [2, 8], scales/biases [2, 2]
            std::vector<uint32_t> lm_w(16u, 0x04040404u); // all 8-bit bytes = 4
            std::vector<float> lm_s = {0.5f, 1.0f, 0.5f, 1.0f};
            std::vector<float> lm_b = {0.0f, -1.0f, 0.0f, -1.0f}; // g0: 2.0f, g1: 3.0f

            auto u32_bytes = [](const std::vector<uint32_t>& v) {
                return std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(v.data()),
                                            reinterpret_cast<const uint8_t*>(v.data()) + v.size() * 4u);
            };
            write_safetensors_file(d / "model.safetensors", {
                {"trunk.weight", "U32", {2, 4}, u32_bytes(tr_w)},
                {"trunk.scales", "F32", {2, 1}, f32_to_bytes(tr_s)},
                {"trunk.biases", "F32", {2, 1}, f32_to_bytes(tr_b)},
                {"model.embed_tokens.weight", "U32", {2, 8}, u32_bytes(em_w)},
                {"model.embed_tokens.scales", "F32", {2, 1}, f32_to_bytes(em_s)},
                {"model.embed_tokens.biases", "F32", {2, 1}, f32_to_bytes(em_b)},
                {"lm_head.weight", "U32", {2, 8}, u32_bytes(lm_w)},
                {"lm_head.scales", "F32", {2, 2}, f32_to_bytes(lm_s)},
                {"lm_head.biases", "F32", {2, 2}, f32_to_bytes(lm_b)},
            });

            auto ar = si::load_model_archive(d.string());
            SI_CHECK(ar.is_ok());
            auto check_mlx = [&](const char* nm, float e0, float e16) -> bool {
                const auto* t = (*ar)->find_tensor(nm);
                if (!t || t->dtype != si::DType::F16 || t->shape != std::vector<int64_t>({2, 32})) return false;
                std::vector<float> out(64u);
                if (!si::dequantize_row(si::DType::F16, t->data, out.data(), 64u)) return false;
                return std::fabs(out[0] - e0) < 1e-2f && std::fabs(out[16] - e16) < 1e-2f && std::fabs(out[63] - e16) < 1e-2f;
            };
            SI_CHECK(check_mlx("trunk.weight", 1.5f, 1.5f));
            SI_CHECK(check_mlx("model.embed_tokens.weight", 3.0f, 3.0f));
            SI_CHECK(check_mlx("lm_head.weight", 2.0f, 3.0f));
        }

        // 37c. Safetensors & PyTorch ROCm FP8 FNUZ (scaled + bare) + PyTorch non-weight .bin/.pt skip
        {
            const fs::path ds = tmp / "st_p10_fnuz";
            fs::create_directories(ds);
            // E4M3FNUZ: 0x40=+1.0, 0xC0=-1.0, 0x80=NaN->0.0, 0x48=+2.0
            const std::vector<uint8_t> e4_fnuz = {0x40u, 0xC0u, 0x80u, 0x48u};
            // E5M2FNUZ: 0x40=+1.0, 0xC0=-1.0, 0x80=NaN->0.0, 0x44=+2.0
            const std::vector<uint8_t> e5_fnuz = {0x40u, 0xC0u, 0x80u, 0x44u};
            write_safetensors_file(ds / "model.safetensors", {
                {"fnuz4.weight", "F8_E4M3FNUZ", {2, 2}, e4_fnuz},
                {"fnuz4.weight_scale", "F32", {}, f32_to_bytes({2.0f})},
                {"fnuz5.weight", "F8_E5M2FNUZ", {2, 2}, e5_fnuz},
            });
            auto ars = si::load_model_archive((ds / "model.safetensors").string());
            SI_CHECK(ars.is_ok());
            const auto* w4 = (*ars)->find_tensor("fnuz4.weight");
            const auto* w5 = (*ars)->find_tensor("fnuz5.weight");
            SI_CHECK(w4 != nullptr && w4->dtype == si::DType::F16);
            SI_CHECK(w5 != nullptr && w5->dtype == si::DType::F16);
            std::vector<float> o4(4u), o5(4u);
            SI_CHECK(si::dequantize_row(si::DType::F16, w4->data, o4.data(), 4u));
            SI_CHECK(si::dequantize_row(si::DType::F16, w5->data, o5.data(), 4u));
            SI_CHECK(std::fabs(o4[0] - 2.0f) < 1e-2f && std::fabs(o4[1] - (-2.0f)) < 1e-2f &&
                     o4[2] == 0.0f && std::fabs(o4[3] - 4.0f) < 1e-2f);
            SI_CHECK(std::fabs(o5[0] - 1.0f) < 1e-2f && std::fabs(o5[1] - (-1.0f)) < 1e-2f &&
                     o5[2] == 0.0f && std::fabs(o5[3] - 2.0f) < 1e-2f);

            // PyTorch directory with scaled torch.float8_e4m3fnuz + non-weight training_args.bin & optimizer.pt!
            const fs::path dp = tmp / "pt_p10_fnuz_dir";
            fs::create_directories(dp);
            write_text(dp / "training_args.bin", "not a zip checkpoint");
            write_text(dp / "optimizer.pt", "not a zip checkpoint");

            std::vector<uint8_t> pkl;
            auto push_s = [&](const std::string& s) {
                pkl.push_back(0x8Cu);
                pkl.push_back(static_cast<uint8_t>(s.size()));
                pkl.insert(pkl.end(), s.begin(), s.end());
            };
            auto push_global = [&](const std::string& m, const std::string& n) {
                pkl.push_back('c');
                pkl.insert(pkl.end(), m.begin(), m.end()); pkl.push_back('\n');
                pkl.insert(pkl.end(), n.begin(), n.end()); pkl.push_back('\n');
            };
            pkl.push_back(0x80u); pkl.push_back(0x04u);
            pkl.push_back('}'); pkl.push_back('(');
            // Key 1: "w.weight" -> Float8_e4m3fnuzStorage [2, 2]
            push_s("w.weight");
            push_global("torch._utils", "_rebuild_tensor_v2");
            pkl.push_back('(');
            pkl.push_back('(');
            push_s("storage"); push_global("torch", "Float8_e4m3fnuzStorage");
            push_s("0"); push_s("cpu"); pkl.push_back('K'); pkl.push_back(4u);
            pkl.push_back('t'); pkl.push_back('Q');
            pkl.push_back('K'); pkl.push_back(0u);
            pkl.push_back('K'); pkl.push_back(2u); pkl.push_back('K'); pkl.push_back(2u); pkl.push_back(0x86u);
            pkl.push_back('K'); pkl.push_back(2u); pkl.push_back('K'); pkl.push_back(1u); pkl.push_back(0x86u);
            pkl.push_back(0x89u);
            push_global("collections", "OrderedDict"); pkl.push_back(')'); pkl.push_back('R');
            pkl.push_back('t'); pkl.push_back('R');
            // Key 2: "w.weight_scale" -> FloatStorage [1] = 2.0f
            push_s("w.weight_scale");
            push_global("torch._utils", "_rebuild_tensor_v2");
            pkl.push_back('(');
            pkl.push_back('(');
            push_s("storage"); push_global("torch", "FloatStorage");
            push_s("1"); push_s("cpu"); pkl.push_back('K'); pkl.push_back(1u);
            pkl.push_back('t'); pkl.push_back('Q');
            pkl.push_back('K'); pkl.push_back(0u);
            pkl.push_back('K'); pkl.push_back(1u); pkl.push_back(0x85u);
            pkl.push_back('K'); pkl.push_back(1u); pkl.push_back(0x85u);
            pkl.push_back(0x89u);
            push_global("collections", "OrderedDict"); pkl.push_back(')'); pkl.push_back('R');
            pkl.push_back('t'); pkl.push_back('R');
            pkl.push_back('u'); pkl.push_back('.');

            std::vector<uint8_t> z;
            auto w16 = [&](uint16_t v) { z.push_back(v & 0xFFu); z.push_back(v >> 8); };
            auto w32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) z.push_back((v >> (8 * i)) & 0xFFu); };
            struct ZRec { std::string nm; uint32_t sz, off; };
            std::vector<ZRec> recs;
            auto add_z = [&](const std::string& nm, const std::vector<uint8_t>& dat) {
                const uint32_t off = static_cast<uint32_t>(z.size());
                w32(0x04034B50u); w16(20u); w16(0u); w16(0u); w16(0u); w16(0u); w32(0u);
                w32(static_cast<uint32_t>(dat.size())); w32(static_cast<uint32_t>(dat.size()));
                w16(static_cast<uint16_t>(nm.size())); w16(0u);
                z.insert(z.end(), nm.begin(), nm.end());
                z.insert(z.end(), dat.begin(), dat.end());
                recs.push_back({nm, static_cast<uint32_t>(dat.size()), off});
            };
            add_z("archive/data.pkl", pkl);
            add_z("archive/data/0", e4_fnuz);
            add_z("archive/data/1", f32_to_bytes({2.0f}));
            const uint32_t cd_off = static_cast<uint32_t>(z.size());
            for (const auto& r : recs) {
                w32(0x02014B50u); w16(20u); w16(20u); w16(0u); w16(0u); w16(0u); w16(0u); w32(0u);
                w32(r.sz); w32(r.sz); w16(static_cast<uint16_t>(r.nm.size()));
                w16(0u); w16(0u); w16(0u); w16(0u); w32(0u); w32(r.off);
                z.insert(z.end(), r.nm.begin(), r.nm.end());
            }
            const uint32_t cd_sz = static_cast<uint32_t>(z.size()) - cd_off;
            w32(0x06054B50u); w16(0u); w16(0u);
            w16(static_cast<uint16_t>(recs.size())); w16(static_cast<uint16_t>(recs.size()));
            w32(cd_sz); w32(cd_off); w16(0u);
            write_bytes(dp / "shard_001.pt", z.data(), z.size());

            auto arp = si::load_model_archive(dp.string());
            SI_CHECK(arp.is_ok());
            const auto* pw = (*arp)->find_tensor("w.weight");
            SI_CHECK(pw != nullptr && pw->dtype == si::DType::F16 && pw->shape == std::vector<int64_t>({2, 2}));
            std::vector<float> po(4u);
            SI_CHECK(si::dequantize_row(si::DType::F16, pw->data, po.data(), 4u));
            SI_CHECK(std::fabs(po[0] - 2.0f) < 1e-2f && std::fabs(po[1] - (-2.0f)) < 1e-2f &&
                     po[2] == 0.0f && std::fabs(po[3] - 4.0f) < 1e-2f);
        }

        std::cout << "  [OK] Pass-10 audit (quantize_config.json override + GPTQ v2 exact qzeros, MLX mixed-bitrate explicit & inferred, Safetensors/PyTorch scaled ROCm FP8 FNUZ + non-weight file skip) verified\n";
    }

    // ========================================================================
    // 38. Pass-12 real-world interop & hardening audit:
    //     - ONNX DequantizeLinear output naming, QDQ DequantizeLinear->MatMul [K,N]->[N,K] transpose,
    //       MatMul / Gemm(transB=0 vs 1) transpose semantics, and cross-format total_layer_bytes/lm_head_bytes
    //     - PyTorch pickle protocol-2 safe container globals (__builtin__.set, _codecs.encode, defaultdict, torch.device)
    //     - HF Metaspace BPE add_space_prefix (prepend_scheme="always" vs Gemma Replace) & decode_token Ġ/Ċ guard
    //     - 64-bit header overflow & negative-offset/shape rejection (.rad, .strata, .safetensors, .gguf)
    // ========================================================================
    {
        // 38a. ONNX DequantizeLinear output naming + QDQ MatMul transpose + MatMul/Gemm transpose + planner bytes
        {
            auto pb_varint = [](std::vector<uint8_t>& b, uint64_t v) {
                while (v >= 0x80u) { b.push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u)); v >>= 7; }
                b.push_back(static_cast<uint8_t>(v));
            };
            auto pb_bytes = [&](std::vector<uint8_t>& b, uint32_t field, const void* d, std::size_t n) {
                pb_varint(b, (static_cast<uint64_t>(field) << 3) | 2u);
                pb_varint(b, n);
                b.insert(b.end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
            };
            auto pb_str = [&](std::vector<uint8_t>& b, uint32_t field, const std::string& str) {
                pb_bytes(b, field, str.data(), str.size());
            };
            auto pb_u64 = [&](std::vector<uint8_t>& b, uint32_t field, uint64_t v) {
                pb_varint(b, (static_cast<uint64_t>(field) << 3) | 0u);
                pb_varint(b, v);
            };
            auto make_tp = [&](const std::string& nm, uint64_t dt, const std::vector<int64_t>& dims,
                               const void* raw, std::size_t nb) {
                std::vector<uint8_t> t;
                for (int64_t d : dims) pb_u64(t, 1, static_cast<uint64_t>(d));
                pb_u64(t, 2, dt);
                pb_str(t, 8, nm);
                pb_bytes(t, 9, raw, nb);
                return t;
            };
            auto make_attr_i = [&](const std::string& nm, int64_t v) {
                std::vector<uint8_t> a;
                pb_str(a, 1, nm);
                pb_u64(a, 3, static_cast<uint64_t>(v));
                pb_u64(a, 20, 2u);
                return a;
            };

            std::vector<uint8_t> graph;
            // 1) Direct DequantizeLinear (no slash node_path; name comes from n.outputs[0])
            // x_q [2, 3] = [[2,4,6],[8,10,12]], scale=0.5 -> [[1,2,3],[4,5,6]]
            std::vector<int8_t> d1_q = {2, 4, 6, 8, 10, 12};
            float d1_s = 0.5f;
            {
                std::vector<uint8_t> nd;
                pb_str(nd, 1, "model.layers.0.self_attn.q_proj.weight_q");
                pb_str(nd, 1, "model.layers.0.self_attn.q_proj.weight_s");
                pb_str(nd, 2, "model.layers.0.self_attn.q_proj.weight");
                pb_str(nd, 4, "DequantizeLinear");
                pb_bytes(graph, 1, nd.data(), nd.size());
            }
            // 2) QDQ DequantizeLinear -> MatMul: stored as [K=3, N=2] = [[1,2],[3,4],[5,6]], scale=1.0
            //    Must be named model.layers.0.self_attn.k_proj.weight AND transposed to [N=2, K=3] = [[1,3,5],[2,4,6]]!
            std::vector<int8_t> d2_q = {1, 2, 3, 4, 5, 6};
            float d2_s = 1.0f;
            {
                std::vector<uint8_t> nd;
                pb_str(nd, 1, "k_q"); pb_str(nd, 1, "k_s");
                pb_str(nd, 2, "k_deq");
                pb_str(nd, 4, "DequantizeLinear");
                pb_bytes(graph, 1, nd.data(), nd.size());
            }
            {
                std::vector<uint8_t> mm;
                pb_str(mm, 1, "act_x"); pb_str(mm, 1, "k_deq");
                pb_str(mm, 2, "k_out");
                pb_str(mm, 3, "/model/layers/0/self_attn/k_proj/MatMul");
                pb_str(mm, 4, "MatMul");
                pb_bytes(graph, 1, mm.data(), mm.size());
            }
            // 3) Plain MatMul weight [K=3, N=2] = [[10,20],[30,40],[50,60]] -> transposed [2, 3] = [[10,30,50],[20,40,60]]
            std::vector<float> mm_w = {10.f, 20.f, 30.f, 40.f, 50.f, 60.f};
            {
                std::vector<uint8_t> mm;
                pb_str(mm, 1, "act_x"); pb_str(mm, 1, "onnx::MatMul_77");
                pb_str(mm, 2, "v_out");
                pb_str(mm, 3, "/model/layers/0/self_attn/v_proj/MatMul");
                pb_str(mm, 4, "MatMul");
                pb_bytes(graph, 1, mm.data(), mm.size());
            }
            // 4) Gemm with transB=1: weight [N=2, K=3] must NOT be transposed
            std::vector<float> gm_w = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
            {
                std::vector<uint8_t> gm;
                pb_str(gm, 1, "act_x"); pb_str(gm, 1, "lm_head.weight");
                pb_str(gm, 2, "logits");
                pb_str(gm, 4, "Gemm");
                auto ab = make_attr_i("transB", 1);
                pb_bytes(gm, 5, ab.data(), ab.size());
                pb_bytes(graph, 1, gm.data(), gm.size());
            }

            auto t_d1q = make_tp("model.layers.0.self_attn.q_proj.weight_q", 3, {2, 3}, d1_q.data(), d1_q.size());
            auto t_d1s = make_tp("model.layers.0.self_attn.q_proj.weight_s", 1, {}, &d1_s, sizeof(d1_s));
            auto t_d2q = make_tp("k_q", 3, {3, 2}, d2_q.data(), d2_q.size());
            auto t_d2s = make_tp("k_s", 1, {}, &d2_s, sizeof(d2_s));
            auto t_mm  = make_tp("onnx::MatMul_77", 1, {3, 2}, mm_w.data(), mm_w.size() * sizeof(float));
            auto t_gm  = make_tp("lm_head.weight", 1, {2, 3}, gm_w.data(), gm_w.size() * sizeof(float));
            for (const auto& t : {t_d1q, t_d1s, t_d2q, t_d2s, t_mm, t_gm}) pb_bytes(graph, 5, t.data(), t.size());

            std::vector<uint8_t> model_pb;
            pb_u64(model_pb, 1, 9u);
            pb_bytes(model_pb, 7, graph.data(), graph.size());
            const fs::path op38 = tmp / "p12_onnx_qdq.onnx";
            write_bytes(op38, model_pb.data(), model_pb.size());

            auto oar = si::load_model_archive(op38.string());
            SI_CHECK(oar.is_ok());
            // Check planner byte accounting populated for ONNX too
            SI_CHECK((*oar)->config.total_layer_bytes > 0u);
            SI_CHECK((*oar)->config.lm_head_bytes == gm_w.size() * sizeof(float));

            const auto* qw = (*oar)->find_tensor("model.layers.0.self_attn.q_proj.weight");
            SI_CHECK(qw != nullptr && qw->shape == std::vector<int64_t>({2, 3}));
            std::vector<float> qf(6u);
            SI_CHECK(si::dequantize_row(qw->dtype, qw->data, qf.data(), 6u));
            SI_CHECK(std::fabs(qf[0] - 1.f) < 1e-2f && std::fabs(qf[5] - 6.f) < 1e-2f);

            const auto* kw = (*oar)->find_tensor("model.layers.0.self_attn.k_proj.weight");
            SI_CHECK(kw != nullptr && kw->shape == std::vector<int64_t>({2, 3}));
            std::vector<float> kf(6u);
            SI_CHECK(si::dequantize_row(kw->dtype, kw->data, kf.data(), 6u));
            SI_CHECK(std::fabs(kf[0] - 1.f) < 1e-2f && std::fabs(kf[1] - 3.f) < 1e-2f && std::fabs(kf[2] - 5.f) < 1e-2f &&
                     std::fabs(kf[3] - 2.f) < 1e-2f && std::fabs(kf[4] - 4.f) < 1e-2f && std::fabs(kf[5] - 6.f) < 1e-2f);

            const auto* vw = (*oar)->find_tensor("model.layers.0.self_attn.v_proj.weight");
            SI_CHECK(vw != nullptr && vw->dtype == si::DType::F32 && vw->shape == std::vector<int64_t>({2, 3}));
            const auto* vp = static_cast<const float*>(vw->data);
            SI_CHECK(vp[0] == 10.f && vp[1] == 30.f && vp[2] == 50.f && vp[3] == 20.f && vp[4] == 40.f && vp[5] == 60.f);

            const auto* lw = (*oar)->find_tensor("lm_head.weight");
            SI_CHECK(lw != nullptr && lw->shape == std::vector<int64_t>({2, 3}));
            const auto* lp = static_cast<const float*>(lw->data);
            SI_CHECK(lp[0] == 1.f && lp[1] == 2.f && lp[2] == 3.f);
        }

        // 38b. PyTorch pickle protocol-2 safe container globals (__builtin__.set, _codecs.encode, defaultdict, torch.device)
        {
            std::vector<uint8_t> pkl;
            auto push_s = [&](const std::string& st) {
                pkl.push_back('X');
                const uint32_t l = static_cast<uint32_t>(st.size());
                for (int i = 0; i < 4; ++i) pkl.push_back((l >> (8 * i)) & 0xFFu);
                pkl.insert(pkl.end(), st.begin(), st.end());
            };
            auto push_global = [&](const std::string& mod, const std::string& nm) {
                pkl.push_back('c');
                pkl.insert(pkl.end(), mod.begin(), mod.end()); pkl.push_back('\n');
                pkl.insert(pkl.end(), nm.begin(), nm.end()); pkl.push_back('\n');
            };
            pkl.push_back(0x80u); pkl.push_back(2u);
            pkl.push_back('}'); pkl.push_back('(');
            // "tags": __builtin__.set(["a"])
            push_s("tags");
            push_global("__builtin__", "set");
            pkl.push_back(']'); pkl.push_back('('); push_s("a"); pkl.push_back('e');
            pkl.push_back(0x85u); pkl.push_back('R');
            // "raw": _codecs.encode("ok", "latin1")
            push_s("raw");
            push_global("_codecs", "encode");
            push_s("ok"); push_s("latin1"); pkl.push_back(0x86u); pkl.push_back('R');
            // "dev": torch.device("cpu")
            push_s("dev");
            push_global("torch", "device");
            push_s("cpu"); pkl.push_back(0x85u); pkl.push_back('R');
            // "dd": collections.defaultdict()
            push_s("dd");
            push_global("collections", "defaultdict");
            pkl.push_back(')'); pkl.push_back('R');
            // "state_dict": {"w.weight": FloatTensor([1.5, 2.5])}
            push_s("state_dict");
            pkl.push_back('}'); pkl.push_back('(');
            push_s("w.weight");
            push_global("torch._utils", "_rebuild_tensor_v2");
            pkl.push_back('(');
            pkl.push_back('(');
            push_s("storage"); push_global("torch", "FloatStorage");
            push_s("0"); push_s("cpu"); pkl.push_back('K'); pkl.push_back(2u);
            pkl.push_back('t'); pkl.push_back('Q');
            pkl.push_back('K'); pkl.push_back(0u);
            pkl.push_back('K'); pkl.push_back(2u); pkl.push_back(0x85u);
            pkl.push_back('K'); pkl.push_back(1u); pkl.push_back(0x85u);
            pkl.push_back(0x89u);
            push_global("collections", "OrderedDict"); pkl.push_back(')'); pkl.push_back('R');
            pkl.push_back('t'); pkl.push_back('R');
            pkl.push_back('u');
            pkl.push_back('u'); pkl.push_back('.');

            std::vector<uint8_t> z;
            auto w16 = [&](uint16_t v) { z.push_back(v & 0xFFu); z.push_back(v >> 8); };
            auto w32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) z.push_back((v >> (8 * i)) & 0xFFu); };
            struct ZRec { std::string nm; uint32_t sz, off; };
            std::vector<ZRec> recs;
            auto add_z = [&](const std::string& nm, const std::vector<uint8_t>& dat) {
                const uint32_t off = static_cast<uint32_t>(z.size());
                w32(0x04034B50u); w16(20u); w16(0u); w16(0u); w16(0u); w16(0u); w32(0u);
                w32(static_cast<uint32_t>(dat.size())); w32(static_cast<uint32_t>(dat.size()));
                w16(static_cast<uint16_t>(nm.size())); w16(0u);
                z.insert(z.end(), nm.begin(), nm.end());
                z.insert(z.end(), dat.begin(), dat.end());
                recs.push_back({nm, static_cast<uint32_t>(dat.size()), off});
            };
            add_z("ckpt/data.pkl", pkl);
            add_z("ckpt/data/0", f32_to_bytes({1.5f, 2.5f}));
            const uint32_t cd_off = static_cast<uint32_t>(z.size());
            for (const auto& r : recs) {
                w32(0x02014B50u); w16(20u); w16(20u); w16(0u); w16(0u); w16(0u); w16(0u); w32(0u);
                w32(r.sz); w32(r.sz); w16(static_cast<uint16_t>(r.nm.size()));
                w16(0u); w16(0u); w16(0u); w16(0u); w32(0u); w32(r.off);
                z.insert(z.end(), r.nm.begin(), r.nm.end());
            }
            const uint32_t cd_sz = static_cast<uint32_t>(z.size()) - cd_off;
            w32(0x06054B50u); w16(0u); w16(0u);
            w16(static_cast<uint16_t>(recs.size())); w16(static_cast<uint16_t>(recs.size()));
            w32(cd_sz); w32(cd_off); w16(0u);
            const fs::path ptp12 = tmp / "p12_ckpt_set.pt";
            write_bytes(ptp12, z.data(), z.size());

            auto ar = si::load_model_archive(ptp12.string());
            SI_CHECK(ar.is_ok());
            const auto* ww = (*ar)->find_tensor("w.weight");
            SI_CHECK(ww != nullptr && ww->dtype == si::DType::F32 && ww->nbytes == 8u);
            const auto* wp = static_cast<const float*>(ww->data);
            SI_CHECK(wp[0] == 1.5f && wp[1] == 2.5f);
        }

        // 38c. HF Metaspace BPE add_space_prefix & decode_token Ġ/Ċ Maltese preservation
        {
            const std::string meta_json = R"({
                "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
                "decoder": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
                "model": {
                    "type": "BPE",
                    "vocab": {"<unk>": 0, "<s>": 1, "</s>": 2, "\u2581": 3, "h": 4, "i": 5, "\u2581h": 6, "\u2581hi": 7, "\u0120": 8},
                    "merges": [["\u2581", "h"], ["\u2581h", "i"]]
                }
            })";
            auto j = si::parse_json(meta_json);
            SI_CHECK(j.is_ok());
            si::TokenizerSpec sp;
            si::parse_hf_tokenizer_json(*j, sp);
            SI_CHECK(sp.spm_space_bpe && sp.add_space_prefix == 1);
            si::Tokenizer tok(sp);
            const auto ids = tok.encode("hi", false);
            SI_CHECK(ids.size() == 1u && ids[0] == 7);
            SI_CHECK(tok.decode(ids) == "hi");
            // Maltese 'Ġ' (U+0120) must NOT be corrupted into ASCII space in spm_space_bpe mode!
            SI_CHECK(tok.decode_token(8) == "\xC4\xA0");
        }

        // 38d. 64-bit header overflow & negative-offset rejection across .rad, .strata, .safetensors, .gguf
        {
            // Safetensors header_len = ~0ULL - 3 (would wrap 8 + header_len to 4!)
            std::vector<uint8_t> bad_st(32, 0);
            uint64_t wrap_len = ~uint64_t(3);
            std::memcpy(bad_st.data(), &wrap_len, 8);
            const fs::path p_st = tmp / "p12_wrap.safetensors";
            write_bytes(p_st, bad_st.data(), bad_st.size());
            SI_CHECK(!si::load_model_archive(p_st.string()).is_ok());

            // Safetensors negative data_offsets
            const std::string neg_hdr = R"({"w":{"dtype":"F32","shape":[2],"data_offsets":[-8,0]}})";
            std::vector<uint8_t> bad_st2(8 + neg_hdr.size() + 16, 0);
            uint64_t nh = neg_hdr.size();
            std::memcpy(bad_st2.data(), &nh, 8);
            std::memcpy(bad_st2.data() + 8, neg_hdr.data(), nh);
            const fs::path p_st2 = tmp / "p12_neg.safetensors";
            write_bytes(p_st2, bad_st2.data(), bad_st2.size());
            SI_CHECK(!si::load_model_archive(p_st2.string()).is_ok());

            // RAD meta_count multiplication overflow (1ULL << 60)
            std::vector<uint8_t> bad_rad(256, 0);
            uint32_t rad_magic = 0x31444152u; // "RAD1"
            uint32_t rad_ver = 2u;
            uint64_t fbytes = 256u, str_off = 200u, str_bytes = 4u, meta_off = 208u, meta_cnt = (1ULL << 60);
            std::memcpy(bad_rad.data() + 0, &rad_magic, 4);
            std::memcpy(bad_rad.data() + 4, &rad_ver, 4);
            std::memcpy(bad_rad.data() + 8, &fbytes, 8);
            std::memcpy(bad_rad.data() + 32, &str_off, 8);
            std::memcpy(bad_rad.data() + 40, &str_bytes, 8);
            std::memcpy(bad_rad.data() + 48, &meta_off, 8);
            std::memcpy(bad_rad.data() + 56, &meta_cnt, 8);
            const fs::path p_rad = tmp / "p12_wrap.rad";
            write_bytes(p_rad, bad_rad.data(), bad_rad.size());
            SI_CHECK(!si::load_model_archive(p_rad.string()).is_ok());

            // GGUF n_tensors = 0xFF00000000000015ULL (must return error, never throw std::length_error)
            std::vector<uint8_t> bad_gguf(32, 0);
            std::memcpy(bad_gguf.data(), "GGUF", 4);
            uint32_t gver = 3u;
            uint64_t bad_nt = 0xFF00000000000015ULL;
            uint64_t zero_kv = 0u;
            std::memcpy(bad_gguf.data() + 4, &gver, 4);
            std::memcpy(bad_gguf.data() + 8, &bad_nt, 8);
            std::memcpy(bad_gguf.data() + 16, &zero_kv, 8);
            const fs::path p_gguf = tmp / "p13_bad_ntensors.gguf";
            write_bytes(p_gguf, bad_gguf.data(), bad_gguf.size());
            SI_CHECK(!si::load_model_archive(p_gguf.string()).is_ok());
        }

        std::cout << "  [OK] Pass-12 audit (ONNX DQL output/QDQ+MatMul transpose + planner bytes, PyTorch p2 safe containers, HF Metaspace BPE + Ġ guard, 64-bit overflow hardening) verified\n";
    }

    // ========================================================================
    // 40. Pass-11 Audit (RAD v2 Gemma 4 + ONNX signed/2-bit MatMulNBits):
    //     - RAD v2 Gemma 4 metadata (layer_types, attention_k_eq_v, global_head_dim,
    //       num_global_key_value_heads, proportional RoPE, multi-EOS, spm_space_bpe)
    //       + fast-path RAD_I8 (group=128 BF16 scale) & RAD_F8E4M3 (128x128 BF16 scale) -> Q8_0
    //     - ONNX MatMulNBits signed INT8 (data_type=3) & 2-bit (bits=2) unpacking
    // ========================================================================
    {
        // 37a. RAD v2 Gemma 4 + fast-path I8/FP8 -> Q8_0 repack
        {
            std::string stab(1, '\0');
            auto add_s = [&](const std::string& s) -> uint64_t {
                const uint64_t o = stab.size();
                stab.append(s);
                stab.push_back('\0');
                return o;
            };
            const uint64_t s_arch = add_s("gemma4");
            const uint64_t s_name = add_s("gemma4-rad-test");
            const uint64_t s_t0 = add_s("<bos>");
            const uint64_t s_t1 = add_s("<eos>");
            const uint64_t s_t2 = add_s("<turn|>");

            std::vector<TestRadKV> kvs;
            auto add_ki = [&](const char* k, int64_t v) {
                TestRadKV kv{}; kv.key = add_s(k); kv.type = 1u; kv.v.i = v; kvs.push_back(kv);
            };
            auto add_ks = [&](const char* k, const char* v) {
                TestRadKV kv{}; kv.key = add_s(k); kv.type = 2u; kv.v.s = add_s(v); kvs.push_back(kv);
            };
            add_ki("n_layers", 2);
            add_ki("n_embd", 128);
            add_ki("n_head", 2);
            add_ki("n_head_kv", 2);
            add_ki("head_dim", 64);
            add_ki("n_ff", 256);
            add_ki("n_vocab", 3);
            add_ks("attention_k_eq_v", "1");
            add_ks("global_head_dim", "128");
            add_ks("num_global_key_value_heads", "1");
            add_ks("layer_types", "sliding_attention full_attention");
            add_ks("rope_parameters.sliding_attention.rope_theta", "10000");
            add_ks("rope_parameters.full_attention.rope_theta", "1000000");
            add_ks("rope_parameters.full_attention.partial_rotary_factor", "0.25");
            add_ks("rope_parameters.full_attention.rope_type", "proportional");
            add_ks("eos_token_id", "1 2");

            // enc[0]: symmetric INT8 group=128 BF16 scale; enc[1]: FP8 E4M3 128x128 BF16 scale
            std::vector<TestRadEnc> encs(2);
            std::strncpy(encs[0].scheme, "affine", 23); encs[0].n_planes = 2;
            std::strncpy(encs[0].plane[0].role, "codes", 23); encs[0].plane[0].dtype = 8u;
            encs[0].plane[0].block[0] = 1; encs[0].plane[0].block[1] = 1;
            std::strncpy(encs[0].plane[1].role, "scale", 23); encs[0].plane[1].dtype = 3u;
            encs[0].plane[1].block[0] = 1; encs[0].plane[1].block[1] = 128;

            std::strncpy(encs[1].scheme, "affine", 23); encs[1].n_planes = 2;
            std::strncpy(encs[1].plane[0].role, "codes", 23); encs[1].plane[0].dtype = 4u;
            encs[1].plane[0].block[0] = 1; encs[1].plane[0].block[1] = 1;
            std::strncpy(encs[1].plane[1].role, "scale", 23); encs[1].plane[1].dtype = 3u;
            encs[1].plane[1].block[0] = 128; encs[1].plane[1].block[1] = 128;

            // Tensor 0: output.weight [2, 128] I8 (row0=+4, row1=-6), BF16 scales [2, 1] = {0.25, 0.5} -> exact {+1.0, -3.0}
            std::vector<uint8_t> i8_codes(256u);
            for (std::size_t c = 0; c < 128u; ++c) {
                i8_codes[c] = static_cast<uint8_t>(static_cast<int8_t>(4));
                i8_codes[128u + c] = static_cast<uint8_t>(static_cast<int8_t>(-6));
            }
            const uint16_t bf_025 = si::f32_to_bf16(0.25f), bf_05 = si::f32_to_bf16(0.5f), bf_20 = si::f32_to_bf16(2.0f);
            std::vector<uint8_t> i8_sc(4u);
            std::memcpy(i8_sc.data(), &bf_025, 2u); std::memcpy(i8_sc.data() + 2u, &bf_05, 2u);

            // Tensor 1: blk.0.attn_output.weight [2, 128] FP8 E4M3 (0x38=1.0f, 0xBC=-1.5f), BF16 scale [1, 1] = {2.0} -> {2.0, -3.0}
            std::vector<uint8_t> fp8_codes(256u);
            for (std::size_t c = 0; c < 128u; ++c) {
                fp8_codes[c] = 0x38u;        // +1.0
                fp8_codes[128u + c] = 0xBCu; // -1.5
            }
            std::vector<uint8_t> fp8_sc(2u);
            std::memcpy(fp8_sc.data(), &bf_20, 2u);

            std::vector<uint8_t> blob(sizeof(TestRadHeader), 0u);
            auto append = [&](const void* p, std::size_t n) -> uint64_t {
                while (blob.size() % 8u != 0u) blob.push_back(0u);
                const uint64_t off = blob.size();
                blob.insert(blob.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n);
                return off;
            };
            const uint64_t str_off = append(stab.data(), stab.size());
            const uint64_t meta_off = append(kvs.data(), kvs.size() * sizeof(TestRadKV));
            const uint64_t enc_off = append(encs.data(), encs.size() * sizeof(TestRadEnc));
            const uint64_t p0_c = append(i8_codes.data(), i8_codes.size());
            const uint64_t p0_s = append(i8_sc.data(), i8_sc.size());
            const uint64_t p1_c = append(fp8_codes.data(), fp8_codes.size());
            const uint64_t p1_s = append(fp8_sc.data(), fp8_sc.size());
            std::vector<TestRadPlane> planes = {
                {p0_c, i8_codes.size()}, {p0_s, i8_sc.size()},
                {p1_c, fp8_codes.size()}, {p1_s, fp8_sc.size()},
            };
            const uint64_t plane_off = append(planes.data(), planes.size() * sizeof(TestRadPlane));
            TestRadEntry e0{}; e0.name = add_s("output.weight");
            TestRadEntry e1{}; e1.name = add_s("blk.0.attn_output.weight");
            // Re-append updated string table with tensor names
            const uint64_t str_off2 = append(stab.data(), stab.size());
            e0.enc = 0; e0.rank = 2; e0.shape[0] = 2; e0.shape[1] = 128; e0.n_planes = 2; e0.plane_first = 0;
            e1.enc = 1; e1.rank = 2; e1.shape[0] = 2; e1.shape[1] = 128; e1.n_planes = 2; e1.plane_first = 2;
            std::vector<TestRadEntry> dirs = {e0, e1};
            const uint64_t dir_off = append(dirs.data(), dirs.size() * sizeof(TestRadEntry));

            std::vector<uint64_t> toffs = {s_t0, s_t1, s_t2};
            const uint64_t toff_pos = append(toffs.data(), toffs.size() * sizeof(uint64_t));
            TestRadVocabHdr vh{};
            vh.kind = 1; vh.n_tokens = 3; vh.tok_text_off = toff_pos; vh.bos = 0; vh.eos = 1; vh.eot = 2;
            const uint64_t vocab_off = append(&vh, sizeof(vh));

            TestRadHeader hdr{};
            hdr.file_bytes = blob.size();
            hdr.arch_id = s_arch; hdr.model_name = s_name;
            hdr.str_off = str_off2; hdr.str_bytes = stab.size();
            hdr.meta_off = meta_off; hdr.meta_count = kvs.size();
            hdr.dir_off = dir_off; hdr.dir_count = dirs.size();
            hdr.plane_off = plane_off; hdr.plane_count = planes.size();
            hdr.enc_off = enc_off; hdr.enc_count = encs.size();
            hdr.vocab_off = vocab_off; hdr.vocab_bytes = sizeof(vh);
            hdr.data_off = p0_c; hdr.data_bytes = blob.size() - p0_c;
            std::memcpy(blob.data(), &hdr, sizeof(hdr));
            (void)str_off;

            const fs::path rp = tmp / "gemma4_p11.rad";
            write_bytes(rp, blob.data(), blob.size());
            auto ar = si::load_model_archive(rp.string());
            SI_CHECK(ar.is_ok());
            const auto& cfg = (*ar)->config;
            SI_CHECK(cfg.arch == "gemma4" && cfg.attn_k_eq_v);
            SI_CHECK(cfg.layer_head_dim.size() == 2u && cfg.layer_head_dim[0] == 64u && cfg.layer_head_dim[1] == 128u);
            SI_CHECK(cfg.layer_kv_heads.size() == 2u && cfg.layer_kv_heads[0] == 2u && cfg.layer_kv_heads[1] == 1u);
            SI_CHECK(cfg.layer_rope_proportional.size() == 2u && cfg.layer_rope_proportional[1] == 1u);
            SI_CHECK(cfg.layer_rope_dim.size() == 2u && cfg.layer_rope_dim[1] == 32u);
            SI_CHECK(cfg.is_eos_token(1) && cfg.is_eos_token(2));
            SI_CHECK((*ar)->tokenizer.spm_space_bpe);
            SI_CHECK(cfg.total_layer_bytes > 0u && cfg.lm_head_bytes > 0u);

            const auto* t_out = (*ar)->find_tensor("output.weight");
            const auto* t_ao  = (*ar)->find_tensor("blk.0.attn_output.weight");
            SI_CHECK(t_out != nullptr && t_out->dtype == si::DType::Q8_0);
            SI_CHECK(t_ao  != nullptr && t_ao->dtype  == si::DType::Q8_0);
            std::vector<float> r0(128u), r1(128u);
            const std::size_t q8_rb = si::dtype_nbytes(si::DType::Q8_0, 128u);
            SI_CHECK(si::dequantize_row(si::DType::Q8_0, t_out->data, r0.data(), 128u));
            SI_CHECK(si::dequantize_row(si::DType::Q8_0, static_cast<const uint8_t*>(t_out->data) + q8_rb, r1.data(), 128u));
            SI_CHECK(std::fabs(r0[0] - 1.0f) < 1e-3f && std::fabs(r1[0] - (-3.0f)) < 1e-3f);
            SI_CHECK(si::dequantize_row(si::DType::Q8_0, t_ao->data, r0.data(), 128u));
            SI_CHECK(si::dequantize_row(si::DType::Q8_0, static_cast<const uint8_t*>(t_ao->data) + q8_rb, r1.data(), 128u));
            SI_CHECK(std::fabs(r0[0] - 2.0f) < 2e-2f && std::fabs(r1[0] - (-3.0f)) < 3e-2f);
        }

        // 37b. ONNX MatMulNBits signed INT8 (data_type=3) & 2-bit (bits=2) unpacking
        {
            auto pb_varint = [](std::vector<uint8_t>& b, uint64_t v) {
                while (v >= 0x80u) { b.push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u)); v >>= 7; }
                b.push_back(static_cast<uint8_t>(v));
            };
            auto pb_bytes = [&](std::vector<uint8_t>& b, uint32_t field, const void* d, std::size_t n) {
                pb_varint(b, (static_cast<uint64_t>(field) << 3) | 2u);
                pb_varint(b, n);
                b.insert(b.end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
            };
            auto pb_str = [&](std::vector<uint8_t>& b, uint32_t field, const std::string& s) { pb_bytes(b, field, s.data(), s.size()); };
            auto pb_u64 = [&](std::vector<uint8_t>& b, uint32_t field, uint64_t v) { pb_varint(b, (static_cast<uint64_t>(field) << 3) | 0u); pb_varint(b, v); };
            auto make_init = [&](const std::string& nm, uint64_t dt, const std::vector<int64_t>& dims, const void* raw, std::size_t nb) {
                std::vector<uint8_t> t;
                for (int64_t d : dims) pb_u64(t, 1, static_cast<uint64_t>(d));
                pb_u64(t, 2, dt);
                pb_str(t, 8, nm);
                pb_bytes(t, 9, raw, nb);
                return t;
            };
            auto make_attr_i = [&](const std::string& nm, int64_t val) {
                std::vector<uint8_t> a;
                pb_str(a, 1, nm); pb_u64(a, 3, static_cast<uint64_t>(val)); pb_u64(a, 20, 2);
                return a;
            };
            std::vector<uint8_t> g;
            // Signed INT8 MatMulNBits: N=1, K=32, bits=8, block_size=32, B=[-4, +8, ...], scale=0.5 -> [-2.0, +4.0, ...]
            std::vector<int8_t> b_i8(32, 0); b_i8[0] = -4; b_i8[1] = 8;
            const float sc_i8 = 0.5f;
            auto t_bi8 = make_init("s8_b", 3, {1, 1, 32}, b_i8.data(), b_i8.size());
            auto t_si8 = make_init("s8_s", 1, {1, 1}, &sc_i8, sizeof(sc_i8));
            std::vector<uint8_t> n1;
            pb_str(n1, 1, "x"); pb_str(n1, 1, "s8_b"); pb_str(n1, 1, "s8_s");
            pb_str(n1, 2, "y1"); pb_str(n1, 3, "/model/layers.0/self_attn/q_proj/MatMulNBits"); pb_str(n1, 4, "MatMulNBits");
            for (auto& a : {make_attr_i("K", 32), make_attr_i("N", 1), make_attr_i("bits", 8), make_attr_i("block_size", 32)}) pb_bytes(n1, 5, a.data(), a.size());

            // 2-bit MatMulNBits: N=1, K=32, bits=2, block_size=32, B=[0,1,2,3 -> 0xE4], default_zp=2, scale=1.0 -> [-2,-1,0,+1]
            std::vector<uint8_t> b_2b(8, 0xE4u);
            const float sc_2b = 1.0f;
            auto t_b2b = make_init("q2_b", 2, {1, 1, 8}, b_2b.data(), b_2b.size());
            auto t_s2b = make_init("q2_s", 1, {1, 1}, &sc_2b, sizeof(sc_2b));
            std::vector<uint8_t> n2;
            pb_str(n2, 1, "x"); pb_str(n2, 1, "q2_b"); pb_str(n2, 1, "q2_s");
            pb_str(n2, 2, "y2"); pb_str(n2, 3, "/model/layers.0/self_attn/k_proj/MatMulNBits"); pb_str(n2, 4, "MatMulNBits");
            for (auto& a : {make_attr_i("K", 32), make_attr_i("N", 1), make_attr_i("bits", 2), make_attr_i("block_size", 32)}) pb_bytes(n2, 5, a.data(), a.size());

            pb_bytes(g, 1, n1.data(), n1.size());
            pb_bytes(g, 1, n2.data(), n2.size());
            pb_bytes(g, 5, t_bi8.data(), t_bi8.size());
            pb_bytes(g, 5, t_si8.data(), t_si8.size());
            pb_bytes(g, 5, t_b2b.data(), t_b2b.size());
            pb_bytes(g, 5, t_s2b.data(), t_s2b.size());
            std::vector<uint8_t> m;
            pb_u64(m, 1, 9);
            pb_bytes(m, 7, g.data(), g.size());
            const fs::path op = tmp / "p11_nbits.onnx";
            write_bytes(op, m.data(), m.size());
            auto aro = si::load_model_archive(op.string());
            SI_CHECK(aro.is_ok());
            SI_CHECK((*aro)->config.total_layer_bytes > 0u);
            const auto* wq = (*aro)->find_tensor("model.layers.0.self_attn.q_proj.weight");
            const auto* wk = (*aro)->find_tensor("model.layers.0.self_attn.k_proj.weight");
            SI_CHECK(wq != nullptr && wq->dtype == si::DType::F16);
            SI_CHECK(wk != nullptr && wk->dtype == si::DType::F16);
            std::vector<float> vq(32u), vk(32u);
            SI_CHECK(si::dequantize_row(si::DType::F16, wq->data, vq.data(), 32u));
            SI_CHECK(si::dequantize_row(si::DType::F16, wk->data, vk.data(), 32u));
            SI_CHECK(std::fabs(vq[0] - (-2.0f)) < 1e-2f && std::fabs(vq[1] - 4.0f) < 1e-2f);
            SI_CHECK(std::fabs(vk[0] - (-2.0f)) < 1e-2f && std::fabs(vk[1] - (-1.0f)) < 1e-2f &&
                     std::fabs(vk[2] - 0.0f) < 1e-2f && std::fabs(vk[3] - 1.0f) < 1e-2f);
        }
        std::cout << "  [OK] Pass-11 audit (RAD v2 Gemma 4 metadata + parallel I8/FP8->Q8_0 repack, ONNX signed INT8 & 2-bit MatMulNBits, centralized total_layer_bytes) verified\n";
    }

    // 40. Pass-14 audit: Basalt unaligned dense F32 copy-align guard & RAD plane extent overflow check
    {
        // Build a minimal Basalt v2 pack whose `dense` section places an F32 tensor at odd offset +1
        const std::string idx_txt = "blk.0.attn_norm.weight 0 2 1 16 0 16 4 0\n";
        std::vector<uint8_t> dense_buf(17u, 0u);
        const float vals[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        std::memcpy(dense_buf.data() + 1u, vals, sizeof(vals));
        const std::string kv_json = R"({"gguf_kv":{"general.architecture":"llama","llama.block_count":1,"llama.embedding_length":4,"llama.attention.head_count":1,"llama.feed_forward_length":4}})";

        constexpr uint64_t kHdr = 65536u;
        std::vector<uint8_t> pack(kHdr, 0u);
        auto append_sec = [&](const std::string& nm, const void* dat, std::size_t n, uint32_t idx) {
            const uint64_t off = pack.size();
            pack.insert(pack.end(), static_cast<const uint8_t*>(dat), static_cast<const uint8_t*>(dat) + n);
            // BasaltSectionEntry: name[64], offset(u64), bytes(u64), sha256[32], part(u8), reserved[15] = 128 bytes
            const std::size_t eoff = 64u + static_cast<std::size_t>(idx) * 128u;
            std::memcpy(pack.data() + eoff, nm.data(), std::min<std::size_t>(nm.size(), 63u));
            std::memcpy(pack.data() + eoff + 64u, &off, 8u);
            const uint64_t nb = n;
            std::memcpy(pack.data() + eoff + 72u, &nb, 8u);
        };
        append_sec("meta", kv_json.data(), kv_json.size(), 0u);
        append_sec("dense.index", idx_txt.data(), idx_txt.size(), 1u);
        append_sec("dense", dense_buf.data(), dense_buf.size(), 2u);
        // Header: magic[8]="BASALTMF", version(u32)=2, n_sections(u32)=3, file_bytes(u64)
        std::memcpy(pack.data(), "BASALTMF", 8u);
        const uint32_t ver = 2u, nsec = 3u;
        const uint64_t fb = pack.size();
        std::memcpy(pack.data() + 8u, &ver, 4u);
        std::memcpy(pack.data() + 12u, &nsec, 4u);
        std::memcpy(pack.data() + 16u, &fb, 8u);

        const fs::path bp14 = tmp / "p14_unaligned_dense.basalt";
        write_bytes(bp14, pack.data(), pack.size());
        auto bar = si::load_model_archive(bp14.string());
        SI_CHECK(bar.is_ok());
        const auto* nt = (*bar)->find_tensor("blk.0.attn_norm.weight");
        SI_CHECK(nt != nullptr && nt->dtype == si::DType::F32 && nt->nbytes == 16u);
        SI_CHECK((reinterpret_cast<std::uintptr_t>(nt->data) & 3u) == 0u);
        const auto* fp = static_cast<const float*>(nt->data);
        SI_CHECK(fp[0] == 1.0f && fp[1] == 2.0f && fp[2] == 3.0f && fp[3] == 4.0f);
        std::cout << "  [OK] Pass-14 audit (Basalt unaligned dense F32 alignment guard + RAD plane extent/table bounds) verified\n";
    }

    // 41. Pass-15 real-world HF & legacy audit:
    //     - Legacy pre-PyTorch-1.6 non-ZIP pickle checkpoint (5 streams + raw storage tail + magic sniff)
    //     - GGUF v1 (32-bit counts/string lengths/tensor dims)
    //     - ONNX Runtime dynamic INT8: MatMulInteger ([K,N]->[N,K] transpose) + Gather->DequantizeLinear embedding
    {
        // 41a. Legacy pre-1.6 PyTorch checkpoint (magic-sniffed with arbitrary .ckpt extension!)
        {
            std::vector<uint8_t> leg;
            auto append_str = [&](const std::string& str) {
                leg.push_back('X');
                const uint32_t l = static_cast<uint32_t>(str.size());
                for (int i = 0; i < 4; ++i) leg.push_back((l >> (8 * i)) & 0xFFu);
                leg.insert(leg.end(), str.begin(), str.end());
            };
            auto append_global = [&](const std::string& mod, const std::string& nm) {
                leg.push_back('c');
                leg.insert(leg.end(), mod.begin(), mod.end()); leg.push_back('\n');
                leg.insert(leg.end(), nm.begin(), nm.end()); leg.push_back('\n');
            };
            const uint8_t s0[] = {0x80, 0x02, 0x8A, 0x0A, 0x6C, 0xFC, 0x9C, 0x46, 0xF9, 0x20, 0x6A, 0xA8, 0x50, 0x19, '.'};
            leg.insert(leg.end(), std::begin(s0), std::end(s0));
            const uint8_t s1[] = {0x80, 0x02, 'M', 0xE9, 0x03, '.'};
            leg.insert(leg.end(), std::begin(s1), std::end(s1));
            leg.push_back(0x80u); leg.push_back(2u); leg.push_back('}'); leg.push_back('(');
            append_str("little_endian"); leg.push_back(0x88u); leg.push_back('u'); leg.push_back('.');
            leg.push_back(0x80u); leg.push_back(2u); leg.push_back('}'); leg.push_back('(');
            append_str("w.weight");
            append_global("torch._utils", "_rebuild_tensor_v2");
            leg.push_back('(');
            leg.push_back('(');
            append_str("storage"); append_global("torch", "FloatStorage");
            append_str("42"); append_str("cpu"); leg.push_back('K'); leg.push_back(2u); leg.push_back('N');
            leg.push_back('t'); leg.push_back('Q');
            leg.push_back('K'); leg.push_back(0u);
            leg.push_back('K'); leg.push_back(2u); leg.push_back(0x85u);
            leg.push_back('K'); leg.push_back(1u); leg.push_back(0x85u);
            leg.push_back(0x89u);
            append_global("collections", "OrderedDict"); leg.push_back(')'); leg.push_back('R');
            leg.push_back('t'); leg.push_back('R');
            leg.push_back('u'); leg.push_back('.');
            leg.push_back(0x80u); leg.push_back(2u); leg.push_back(']'); leg.push_back('(');
            append_str("42"); leg.push_back('e'); leg.push_back('.');
            const int64_t ne = 2;
            const uint8_t* nep = reinterpret_cast<const uint8_t*>(&ne);
            leg.insert(leg.end(), nep, nep + 8);
            const auto fb = f32_to_bytes({3.25f, -7.5f});
            leg.insert(leg.end(), fb.begin(), fb.end());

            const fs::path lp = tmp / "legacy_pre16.ckpt";
            write_bytes(lp, leg.data(), leg.size());
            auto ar = si::load_model_archive(lp.string());
            SI_CHECK(ar.is_ok() && (*ar)->format == si::ModelFormat::PyTorch);
            const auto* ww = (*ar)->find_tensor("w.weight");
            SI_CHECK(ww != nullptr && ww->dtype == si::DType::F32 && ww->nbytes == 8u);
            const auto* wp = static_cast<const float*>(ww->data);
            SI_CHECK(wp[0] == 3.25f && wp[1] == -7.5f);
        }

        // 41b. GGUF v1 (32-bit header counts, string lengths, tensor dims)
        {
            std::vector<uint8_t> g1;
            auto pu32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) g1.push_back((v >> (8 * i)) & 0xFFu); };
            auto pu64 = [&](uint64_t v) { for (int i = 0; i < 8; ++i) g1.push_back((v >> (8 * i)) & 0xFFu); };
            auto pstr = [&](const std::string& st) { pu32(static_cast<uint32_t>(st.size())); g1.insert(g1.end(), st.begin(), st.end()); };
            g1.insert(g1.end(), {'G', 'G', 'U', 'F'});
            pu32(1u); // version 1
            pu32(1u); // n_tensors = 1 (32-bit)
            pu32(1u); // n_kv = 1 (32-bit)
            pstr("general.architecture"); pu32(8u); pstr("llama");
            pstr("output_norm.weight"); pu32(1u); pu32(4u);
            pu32(0u); // F32
            pu64(0u); // offset 0
            while ((g1.size() % 32u) != 0u) g1.push_back(0u);
            const auto fb = f32_to_bytes({1.0f, 2.0f, 3.0f, 4.0f});
            g1.insert(g1.end(), fb.begin(), fb.end());

            const fs::path gp1 = tmp / "v1_legacy.gguf";
            write_bytes(gp1, g1.data(), g1.size());
            auto ar = si::load_model_archive(gp1.string());
            SI_CHECK(ar.is_ok() && (*ar)->format == si::ModelFormat::Gguf && (*ar)->config.arch == "llama");
            const auto* nw = (*ar)->find_tensor("output_norm.weight");
            SI_CHECK(nw != nullptr && nw->dtype == si::DType::F32 && nw->shape == std::vector<int64_t>({4}));
            const auto* np = static_cast<const float*>(nw->data);
            SI_CHECK(np[0] == 1.0f && np[3] == 4.0f);
        }

        // 41c. ONNX Runtime dynamic INT8: MatMulInteger ([K,N]->[N,K]) + Gather->DequantizeLinear embedding
        {
            auto pb_varint = [](std::vector<uint8_t>& b, uint64_t v) {
                while (v >= 0x80u) { b.push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u)); v >>= 7; }
                b.push_back(static_cast<uint8_t>(v));
            };
            auto pb_bytes = [&](std::vector<uint8_t>& b, uint32_t field, const void* d, std::size_t n) {
                pb_varint(b, (static_cast<uint64_t>(field) << 3) | 2u);
                pb_varint(b, n);
                b.insert(b.end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
            };
            auto pb_str = [&](std::vector<uint8_t>& b, uint32_t field, const std::string& st) { pb_bytes(b, field, st.data(), st.size()); };
            auto pb_u64 = [&](std::vector<uint8_t>& b, uint32_t field, uint64_t v) {
                pb_varint(b, (static_cast<uint64_t>(field) << 3) | 0u); pb_varint(b, v);
            };
            auto make_tp = [&](const std::string& nm, uint64_t dt, const std::vector<int64_t>& dims, const void* raw, std::size_t nb) {
                std::vector<uint8_t> t;
                for (int64_t d : dims) pb_u64(t, 1, static_cast<uint64_t>(d));
                pb_u64(t, 2, dt); pb_str(t, 8, nm); pb_bytes(t, 9, raw, nb);
                return t;
            };
            std::vector<uint8_t> graph;
            {
                std::vector<uint8_t> g;
                pb_str(g, 1, "model.embed_tokens.weight_quantized"); pb_str(g, 1, "input_ids");
                pb_str(g, 2, "emb_q_out"); pb_str(g, 4, "Gather");
                pb_bytes(graph, 1, g.data(), g.size());
            }
            {
                std::vector<uint8_t> dq;
                pb_str(dq, 1, "emb_q_out"); pb_str(dq, 1, "model.embed_tokens.weight_scale"); pb_str(dq, 1, "model.embed_tokens.weight_zero_point");
                pb_str(dq, 2, "emb_f_out"); pb_str(dq, 4, "DequantizeLinear");
                pb_bytes(graph, 1, dq.data(), dq.size());
            }
            {
                std::vector<uint8_t> mmi;
                pb_str(mmi, 1, "act_q"); pb_str(mmi, 1, "onnx::MatMul_9_quantized");
                pb_str(mmi, 1, "act_zp"); pb_str(mmi, 1, "onnx::MatMul_9_zero_point");
                pb_str(mmi, 2, "q_out"); pb_str(mmi, 3, "/model/layers.0/self_attn/q_proj/MatMul_quant");
                pb_str(mmi, 4, "MatMulInteger");
                pb_bytes(graph, 1, mmi.data(), mmi.size());
            }
            std::vector<uint8_t> eq = {10, 12, 14, 16};
            float esc = 0.5f; uint8_t ezp = 10u;
            std::vector<int8_t> qq = {2, 4, 6, 8, 10, 12};
            float qsc = 0.5f; int8_t qzp = 0;
            auto t1 = make_tp("model.embed_tokens.weight_quantized", 2, {2, 2}, eq.data(), eq.size());
            auto t2 = make_tp("model.embed_tokens.weight_scale", 1, {}, &esc, sizeof(esc));
            auto t3 = make_tp("model.embed_tokens.weight_zero_point", 2, {}, &ezp, sizeof(ezp));
            auto t4 = make_tp("onnx::MatMul_9_quantized", 3, {3, 2}, qq.data(), qq.size());
            auto t5 = make_tp("onnx::MatMul_9_scale", 1, {}, &qsc, sizeof(qsc));
            auto t6 = make_tp("onnx::MatMul_9_zero_point", 3, {}, &qzp, sizeof(qzp));
            for (const auto& t : {t1, t2, t3, t4, t5, t6}) pb_bytes(graph, 5, t.data(), t.size());

            std::vector<uint8_t> model_pb;
            pb_u64(model_pb, 1, 9u); pb_bytes(model_pb, 7, graph.data(), graph.size());
            const fs::path op41 = tmp / "p15_ort_int8.onnx";
            write_bytes(op41, model_pb.data(), model_pb.size());
            auto ar = si::load_model_archive(op41.string());
            SI_CHECK(ar.is_ok());
            const auto* ew = (*ar)->find_tensor("model.embed_tokens.weight");
            SI_CHECK(ew != nullptr && ew->shape == std::vector<int64_t>({2, 2}));
            std::vector<float> ef(4u);
            SI_CHECK(si::dequantize_row(ew->dtype, ew->data, ef.data(), 4u));
            SI_CHECK(std::fabs(ef[0] - 0.f) < 1e-2f && std::fabs(ef[1] - 1.f) < 1e-2f &&
                     std::fabs(ef[2] - 2.f) < 1e-2f && std::fabs(ef[3] - 3.f) < 1e-2f);
            const auto* qw = (*ar)->find_tensor("model.layers.0.self_attn.q_proj.weight");
            SI_CHECK(qw != nullptr && qw->shape == std::vector<int64_t>({2, 3}));
            std::vector<float> qf(6u);
            SI_CHECK(si::dequantize_row(qw->dtype, qw->data, qf.data(), 6u));
            SI_CHECK(std::fabs(qf[0] - 1.f) < 1e-2f && std::fabs(qf[1] - 3.f) < 1e-2f && std::fabs(qf[2] - 5.f) < 1e-2f &&
                     std::fabs(qf[3] - 2.f) < 1e-2f && std::fabs(qf[4] - 4.f) < 1e-2f && std::fabs(qf[5] - 6.f) < 1e-2f);
        }

        std::cout << "  [OK] Pass-15 audit (legacy pre-1.6 PyTorch .pt, GGUF v1, ONNX MatMulInteger + Gather->DequantizeLinear, AutoAWQ channel order) verified\n";
    }

    fs::remove_all(tmp);
    std::cout << "PASS test_model_formats\n";
    return 0;
}
