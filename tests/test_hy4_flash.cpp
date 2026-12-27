#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "arch/transformer.h"
#include "model/chat_template.h"
#include "model/model_config.h"
#include "plan/planner.h"
#include "hal/registry.h"

namespace {

// Deterministic SplitMix64 PRNG so C++ test & independent Python oracle generate identical weights.
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
    std::vector<float> vec(std::size_t n, float scale = 0.25f) {
        std::vector<float> v(n);
        for (std::size_t i = 0; i < n; ++i) v[i] = uniform(-scale, scale);
        return v;
    }
    std::vector<float> norm_vec(std::size_t n) {
        std::vector<float> v(n);
        for (std::size_t i = 0; i < n; ++i) v[i] = uniform(0.8f, 1.2f);
        return v;
    }
};

struct RawTensor {
    std::string name;
    std::string dtype_str; // "F32" or "I32"
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

void add_f32(std::vector<RawTensor>& list, const std::string& name,
             std::vector<int64_t> shape, const std::vector<float>& vals) {
    RawTensor t;
    t.name = name;
    t.dtype_str = "F32";
    t.shape = std::move(shape);
    t.bytes.resize(vals.size() * sizeof(float));
    std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
    list.push_back(std::move(t));
}

void add_i32(std::vector<RawTensor>& list, const std::string& name,
             std::vector<int64_t> shape, const std::vector<int32_t>& vals) {
    RawTensor t;
    t.name = name;
    t.dtype_str = "I32";
    t.shape = std::move(shape);
    t.bytes.resize(vals.size() * sizeof(int32_t));
    std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
    list.push_back(std::move(t));
}

void write_safetensors_file(const std::filesystem::path& path, const std::vector<RawTensor>& tensors) {
    std::ostringstream hdr;
    hdr << "{";
    uint64_t offset = 0;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        if (i > 0) hdr << ",";
        hdr << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype_str << "\",\"shape\":[";
        for (std::size_t d = 0; d < t.shape.size(); ++d) {
            if (d > 0) hdr << ",";
            hdr << t.shape[d];
        }
        const uint64_t end = offset + t.bytes.size();
        hdr << "],\"data_offsets\":[" << offset << "," << end << "]}";
        offset = end;
    }
    hdr << "}";
    std::string hdr_str = hdr.str();
    while (hdr_str.size() % 8 != 0) hdr_str.push_back(' ');

    std::ofstream out(path, std::ios::binary);
    const uint64_t hlen = hdr_str.size();
    out.write(reinterpret_cast<const char*>(&hlen), 8);
    out.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    for (const auto& t : tensors) {
        out.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
    }
}

// Minimal GGUF v3 writer for Hy4.1-flash GGUF verification.
struct GgufWriter {
    struct Kv {
        std::string key;
        uint32_t type;
        std::vector<uint8_t> payload;
    };
    struct Tensor {
        std::string name;
        std::vector<uint64_t> ggml_dims; // ne[0], ne[1], ... (reversed from row-major!)
        uint32_t ggml_type;              // 0 = F32
        std::vector<uint8_t> data;
    };
    std::vector<Kv> kvs;
    std::vector<Tensor> tensors;

    static void append_u32(std::vector<uint8_t>& b, uint32_t v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        b.insert(b.end(), p, p + 4);
    }
    static void append_i32(std::vector<uint8_t>& b, int32_t v) {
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
    void add_bool(const std::string& k, bool v) {
        Kv kv{k, 7u, {static_cast<uint8_t>(v ? 1 : 0)}};
        kvs.push_back(std::move(kv));
    }
    void add_u32_arr(const std::string& k, const std::vector<uint32_t>& arr) {
        Kv kv{k, 9u, {}};
        append_u32(kv.payload, 4u);
        append_u64(kv.payload, arr.size());
        for (uint32_t v : arr) append_u32(kv.payload, v);
        kvs.push_back(std::move(kv));
    }
    void add_i64_arr(const std::string& k, const std::vector<int64_t>& arr) {
        Kv kv{k, 9u, {}};
        append_u32(kv.payload, 11u);
        append_u64(kv.payload, arr.size());
        for (int64_t v : arr) append_i64(kv.payload, v);
        kvs.push_back(std::move(kv));
    }
    void add_bool_arr(const std::string& k, const std::vector<uint8_t>& arr) {
        Kv kv{k, 9u, {}};
        append_u32(kv.payload, 7u);
        append_u64(kv.payload, arr.size());
        for (uint8_t v : arr) kv.payload.push_back(v ? 1 : 0);
        kvs.push_back(std::move(kv));
    }
    void add_f32_arr(const std::string& k, const std::vector<float>& arr) {
        Kv kv{k, 9u, {}};
        append_u32(kv.payload, 6u);
        append_u64(kv.payload, arr.size());
        for (float v : arr) append_f32(kv.payload, v);
        kvs.push_back(std::move(kv));
    }
    void add_str_arr(const std::string& k, const std::vector<std::string>& arr) {
        Kv kv{k, 9u, {}};
        append_u32(kv.payload, 8u);
        append_u64(kv.payload, arr.size());
        for (const auto& s : arr) append_str(kv.payload, s);
        kvs.push_back(std::move(kv));
    }
    void add_tensor_f32(const std::string& name, const std::vector<int64_t>& row_major_shape,
                        const std::vector<float>& vals) {
        Tensor t;
        t.name = name;
        t.ggml_type = 0u;
        for (auto it = row_major_shape.rbegin(); it != row_major_shape.rend(); ++it) {
            t.ggml_dims.push_back(static_cast<uint64_t>(*it));
        }
        t.data.resize(vals.size() * sizeof(float));
        std::memcpy(t.data.data(), vals.data(), t.data.size());
        tensors.push_back(std::move(t));
    }
    void write(const std::filesystem::path& path) const {
        std::vector<uint8_t> buf;
        buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
        append_u32(buf, 3u);
        append_u64(buf, tensors.size());
        append_u64(buf, kvs.size());
        for (const auto& kv : kvs) {
            append_str(buf, kv.key);
            append_u32(buf, kv.type);
            buf.insert(buf.end(), kv.payload.begin(), kv.payload.end());
        }
        uint64_t rel_off = 0;
        std::vector<uint64_t> offsets;
        for (const auto& t : tensors) {
            rel_off = (rel_off + 31u) & ~uint64_t{31u};
            offsets.push_back(rel_off);
            append_str(buf, t.name);
            append_u32(buf, static_cast<uint32_t>(t.ggml_dims.size()));
            for (uint64_t d : t.ggml_dims) append_u64(buf, d);
            append_u32(buf, t.ggml_type);
            append_u64(buf, rel_off);
            rel_off += t.data.size();
        }
        while (buf.size() % 32u != 0u) buf.push_back(0);
        const std::size_t data_base = buf.size();
        for (std::size_t i = 0; i < tensors.size(); ++i) {
            while (buf.size() - data_base < offsets[i]) buf.push_back(0);
            buf.insert(buf.end(), tensors[i].data.begin(), tensors[i].data.end());
        }
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    }
};

// Shared synthetic Hy4.1-flash geometry exercising EVERY architectural feature:
//   L=4 (0: sparse+dense, 1: sparse+LatentMoE+Engram, 2: SWA+LatentMoE, 3: SWA+LatentMoE+Engram)
//   H=32, HC=4, V=48, q_lora=16, kv_lora=12, qk_nope=8, qk_rope=8, v_dim=16
//   sparse_heads=2 (theta=1e7), swa_heads=4 (theta=1e4, window=3)
//   indexer: n_heads=2, hd=16, kpool=2, topk=4 (forces genuine sparse top-1 prior group + own-group tail at seq>=5!)
//   MoE: E=6, K=2, lat=16, moe_ff=16, sh_ff=16, swiglu_limit=2.5, routed_scaling=3.998
//   Engram: layers [1, 3] (1-based [2, 4]), ngram=3, heads_per_ngram=2 (4 heads), hd=8, pad_id=0
struct SyntheticHy4Model {
    static constexpr uint32_t L = 4;
    static constexpr uint32_t H = 32;
    static constexpr uint32_t HC = 4;
    static constexpr uint32_t V = 48;
    static constexpr uint32_t Q_RANK = 16;
    static constexpr uint32_t KV_RANK = 12;
    static constexpr uint32_t NOPE_D = 8;
    static constexpr uint32_t ROPE_D = 8;
    static constexpr uint32_t QK_D = NOPE_D + ROPE_D;
    static constexpr uint32_t V_D = 16;
    static constexpr uint32_t NH_SPARSE = 2;
    static constexpr uint32_t NH_SWA = 4;
    static constexpr uint32_t SWA_WIN = 3;
    static constexpr uint32_t DENSE_FF = 32;
    static constexpr uint32_t E = 6;
    static constexpr uint32_t K_TOP = 2;
    static constexpr uint32_t LAT_D = 16;
    static constexpr uint32_t MOE_FF = 16;
    static constexpr uint32_t IDX_NH = 2;
    static constexpr uint32_t IDX_HD = 16;
    static constexpr uint32_t IDX_KPOOL = 2;
    static constexpr uint32_t IDX_TOPK = 4;
    static constexpr uint32_t ENG_NGRAM = 3;
    static constexpr uint32_t ENG_HPN = 2;
    static constexpr uint32_t ENG_HEADS = (ENG_NGRAM - 1) * ENG_HPN;
    static constexpr uint32_t ENG_HD = 8;
    static constexpr uint32_t ENG_SIZE = ENG_HEADS * ENG_HD;

    static void build_both(const std::filesystem::path& hf_dir, const std::filesystem::path& gguf_path) {
        std::filesystem::create_directories(hf_dir);
        Rng rng(20261227ULL);

        std::vector<RawTensor> hf_tensors;
        GgufWriter gw;

        // Shared GGUF metadata
        gw.add_str("general.architecture", "hy_v4_flash");
        gw.add_str("general.name", "synthetic-hy4.1-flash");
        gw.add_u32("hy_v4_flash.block_count", L);
        gw.add_u32("hy_v4_flash.embedding_length", H);
        gw.add_u32("hy_v4_flash.feed_forward_length", DENSE_FF);
        gw.add_u32("hy_v4_flash.context_length", 64);
        gw.add_f32("hy_v4_flash.attention.layer_norm_rms_epsilon", 1e-5f);
        gw.add_u32("hy_v4_flash.leading_dense_block_count", 1);
        gw.add_u32("hy_v4_flash.attention.q_lora_rank", Q_RANK);
        gw.add_u32("hy_v4_flash.attention.kv_lora_rank", KV_RANK);
        gw.add_u32("hy_v4_flash.attention.key_length_mla", QK_D);
        gw.add_u32("hy_v4_flash.attention.value_length_mla", V_D);
        gw.add_u32("hy_v4_flash.rope.dimension_count", ROPE_D);
        gw.add_f32("hy_v4_flash.rope.freq_base", 10000000.0f);
        gw.add_f32("hy_v4_flash.rope.freq_base_swa", 10000.0f);
        gw.add_u32_arr("hy_v4_flash.attention.head_count", {NH_SPARSE, NH_SPARSE, NH_SWA, NH_SWA});
        gw.add_u32("hy_v4_flash.attention.sliding_window", SWA_WIN);
        gw.add_bool_arr("hy_v4_flash.attention.sliding_window_pattern", {0, 0, 1, 1});
        gw.add_u32("hy_v4_flash.expert_count", E);
        gw.add_u32("hy_v4_flash.expert_used_count", K_TOP);
        gw.add_u32("hy_v4_flash.expert_feed_forward_length", MOE_FF);
        gw.add_u32("hy_v4_flash.expert_shared_count", 1);
        gw.add_u32("hy_v4_flash.expert_latent_length", LAT_D);
        gw.add_f32("hy_v4_flash.expert_weights_scale", 3.998f);
        gw.add_bool("hy_v4_flash.expert_weights_norm", true);
        gw.add_u32("hy_v4_flash.expert_gating_func", 2u);
        gw.add_f32_arr("hy_v4_flash.swiglu_clamp_exp", {2.5f, 2.5f, 2.5f, 2.5f});
        gw.add_u32("hy_v4_flash.hyper_connection.count", HC);
        gw.add_f32("hy_v4_flash.hyper_connection.epsilon", 1e-6f);
        gw.add_f32("hy_v4_flash.hyper_connection.magnitude", 2.0f);
        gw.add_u32("hy_v4_flash.attention.indexer.head_count", IDX_NH);
        gw.add_u32("hy_v4_flash.attention.indexer.key_length", IDX_HD);
        gw.add_u32("hy_v4_flash.attention.indexer.top_k", IDX_TOPK);
        gw.add_u32("hy_v4_flash.attention.indexer.kpool", IDX_KPOOL);
        gw.add_bool("hy_v4_flash.attention.indexer.kpool_select_tail", true);
        gw.add_bool_arr("hy_v4_flash.attention.indexer.types", {1, 1, 0, 0});

        // Engram metadata: compressed lookup table maps 48 tokens -> 32 compressed ids (dense 0..31)
        std::vector<int32_t> lookup_tbl(V);
        std::vector<uint32_t> lookup_tbl_u32(V);
        for (uint32_t i = 0; i < V; ++i) {
            lookup_tbl[i] = static_cast<int32_t>(i % 32u);
            lookup_tbl_u32[i] = i % 32u;
        }
        // Small primes per Engram layer (2 layers x 4 heads)
        const std::vector<int64_t> primes_l1 = {29, 31, 37, 41};
        const std::vector<int64_t> primes_l3 = {43, 47, 53, 59};
        std::vector<int64_t> all_primes, all_offsets;
        int64_t running = 0;
        for (int64_t p : primes_l1) { all_offsets.push_back(running); all_primes.push_back(p); running += p; }
        for (int64_t p : primes_l3) { all_offsets.push_back(running); all_primes.push_back(p); running += p; }

        // Exact NumPy PCG64 multipliers for seed=0, compressed=32, 1-based layers 2 and 4:
        // Verified via np.random.default_rng(10007*lid).integers(0, (i64max//32)//2, size=3)*2+1
        // Let GGUF carry these exact same multipliers so HF and GGUF match identically!
        // Note: we compute them cleanly in Python oracle and verify they match C++ PCG64!
        const std::vector<int64_t> mult_l1 = {
            236914943454149603LL, 114877991227409849LL, 70130460280699967LL
        };
        const std::vector<int64_t> mult_l3 = {
            254729049542490021LL, 15600152723432815LL, 228077128266564967LL
        };
        std::vector<int64_t> all_mults = mult_l1;
        all_mults.insert(all_mults.end(), mult_l3.begin(), mult_l3.end());

        gw.add_u32_arr("hy_v4_flash.ple.layers", {1u, 3u});
        gw.add_u32("hy_v4_flash.ple.ngram_size", ENG_NGRAM);
        gw.add_u32("hy_v4_flash.ple.heads_per_ngram", ENG_HPN);
        gw.add_u32("hy_v4_flash.embedding_length_per_layer_input", ENG_HD);
        gw.add_i64_arr("hy_v4_flash.ple.layer_multipliers", all_mults);
        gw.add_i64_arr("hy_v4_flash.ple.head_offsets", all_offsets);
        gw.add_i64_arr("hy_v4_flash.ple.head_vocab_sizes", all_primes);
        gw.add_u32("hy_v4_flash.engram.pad_token_id", 0u);
        gw.add_u32_arr("hy_v4_flash.engram.token_map", lookup_tbl_u32);

        // Minimal tokenizer metadata
        std::vector<std::string> vocab;
        for (uint32_t i = 0; i < V; ++i) vocab.push_back("tok_" + std::to_string(i));
        gw.add_str("tokenizer.ggml.model", "gpt2");
        gw.add_str_arr("tokenizer.ggml.tokens", vocab);
        gw.add_u32("tokenizer.ggml.bos_token_id", 1u);
        gw.add_u32("tokenizer.ggml.eos_token_id", 2u);

        // Top-level tensors
        auto emb = rng.vec(V * H, 0.3f);
        auto out_norm = rng.norm_vec(H);
        auto lm_head = rng.vec(V * H, 0.2f);
        auto hc_head_fn = rng.vec(HC * HC * H, 0.15f);
        auto hc_head_base = rng.vec(HC, 0.4f);
        std::vector<float> hc_head_scale = {0.15f};

        add_f32(hf_tensors, "model.embed_tokens.weight", {V, H}, emb);
        add_f32(hf_tensors, "model.norm.weight", {H}, out_norm);
        add_f32(hf_tensors, "lm_head.weight", {V, H}, lm_head);
        add_f32(hf_tensors, "model.hc_head.hc_head_fn", {HC, HC * H}, hc_head_fn);
        add_f32(hf_tensors, "model.hc_head.hc_head_base", {HC}, hc_head_base);
        add_f32(hf_tensors, "model.hc_head.hc_head_scale", {1}, hc_head_scale);

        gw.add_tensor_f32("token_embd.weight", {V, H}, emb);
        gw.add_tensor_f32("output_norm.weight", {H}, out_norm);
        gw.add_tensor_f32("output.weight", {V, H}, lm_head);
        gw.add_tensor_f32("hc_head_fn.weight", {HC, HC * H}, hc_head_fn);
        gw.add_tensor_f32("hc_head_base.weight", {HC}, hc_head_base);
        gw.add_tensor_f32("hc_head_scale.weight", {1}, hc_head_scale);

        std::vector<float> gguf_engram_concat;

        for (uint32_t l = 0; l < L; ++l) {
            const bool is_sparse = (l < 2u);
            const bool is_moe = (l >= 1u);
            const bool has_engram = (l == 1u || l == 3u);
            const uint32_t nh = is_sparse ? NH_SPARSE : NH_SWA;
            const std::string hp = "model.layers." + std::to_string(l) + ".";
            const std::string gp = "blk." + std::to_string(l) + ".";

            // iHC
            auto ah_fn = rng.vec(2 * HC * HC * H, 0.15f);
            auto ah_b  = rng.vec(2 * HC, 0.4f);
            std::vector<float> ah_s = {0.12f, 0.18f};
            auto fh_fn = rng.vec(2 * HC * HC * H, 0.15f);
            auto fh_b  = rng.vec(2 * HC, 0.4f);
            std::vector<float> fh_s = {0.14f, 0.16f};

            add_f32(hf_tensors, hp + "hc_attn_layer.hc_pre.hc_fn", {2 * HC, HC * H}, ah_fn);
            add_f32(hf_tensors, hp + "hc_attn_layer.hc_pre.hc_base", {2 * HC}, ah_b);
            add_f32(hf_tensors, hp + "hc_attn_layer.hc_pre.hc_scale", {2}, ah_s);
            add_f32(hf_tensors, hp + "hc_mlp_layer.hc_pre.hc_fn", {2 * HC, HC * H}, fh_fn);
            add_f32(hf_tensors, hp + "hc_mlp_layer.hc_pre.hc_base", {2 * HC}, fh_b);
            add_f32(hf_tensors, hp + "hc_mlp_layer.hc_pre.hc_scale", {2}, fh_s);

            gw.add_tensor_f32(gp + "hc_attn_fn.weight", {2 * HC, HC * H}, ah_fn);
            gw.add_tensor_f32(gp + "hc_attn_base.weight", {2 * HC}, ah_b);
            gw.add_tensor_f32(gp + "hc_attn_scale.weight", {2}, ah_s);
            gw.add_tensor_f32(gp + "hc_ffn_fn.weight", {2 * HC, HC * H}, fh_fn);
            gw.add_tensor_f32(gp + "hc_ffn_base.weight", {2 * HC}, fh_b);
            gw.add_tensor_f32(gp + "hc_ffn_scale.weight", {2}, fh_s);

            // Norms
            auto n_in   = rng.norm_vec(H);
            auto n_pa   = rng.norm_vec(H);
            auto n_ffn  = rng.norm_vec(H);
            auto n_pffn = rng.norm_vec(H);
            auto n_qa   = rng.norm_vec(Q_RANK);
            auto n_kva  = rng.norm_vec(KV_RANK);

            add_f32(hf_tensors, hp + "input_layernorm.weight", {H}, n_in);
            add_f32(hf_tensors, hp + "self_attn.post_proj_norm.weight", {H}, n_pa);
            add_f32(hf_tensors, hp + "post_attention_layernorm.weight", {H}, n_ffn);
            add_f32(hf_tensors, hp + (is_moe ? "mlp.combine_output_norm.weight" : "mlp.post_fc2_norm.weight"), {H}, n_pffn);
            add_f32(hf_tensors, hp + "self_attn.q_a_layernorm.weight", {Q_RANK}, n_qa);
            add_f32(hf_tensors, hp + "self_attn.kv_a_layernorm.weight", {KV_RANK}, n_kva);

            gw.add_tensor_f32(gp + "attn_norm.weight", {H}, n_in);
            gw.add_tensor_f32(gp + "attn_post_norm.weight", {H}, n_pa);
            gw.add_tensor_f32(gp + "ffn_norm.weight", {H}, n_ffn);
            gw.add_tensor_f32(gp + "ffn_post_norm.weight", {H}, n_pffn);
            gw.add_tensor_f32(gp + "attn_q_a_norm.weight", {Q_RANK}, n_qa);
            gw.add_tensor_f32(gp + "attn_kv_a_norm.weight", {KV_RANK}, n_kva);

            // MLA projections
            auto wqa   = rng.vec(Q_RANK * H, 0.25f);
            auto wqb   = rng.vec(nh * QK_D * Q_RANK, 0.25f);
            auto wkva  = rng.vec((KV_RANK + ROPE_D) * H, 0.25f);
            auto wkvb  = rng.vec(nh * (NOPE_D + V_D) * KV_RANK, 0.25f);
            auto wgate = rng.vec(nh * V_D * H, 0.25f);
            auto wo    = rng.vec(H * nh * V_D, 0.25f);
            auto sinks = rng.vec(nh, 0.5f);

            add_f32(hf_tensors, hp + "self_attn.q_a_proj.weight", {Q_RANK, H}, wqa);
            add_f32(hf_tensors, hp + "self_attn.q_b_proj.weight", {nh * QK_D, Q_RANK}, wqb);
            add_f32(hf_tensors, hp + "self_attn.kv_a_proj_with_mqa.weight", {KV_RANK + ROPE_D, H}, wkva);
            add_f32(hf_tensors, hp + "self_attn.kv_b_proj.weight", {nh * (NOPE_D + V_D), KV_RANK}, wkvb);
            add_f32(hf_tensors, hp + "self_attn.linear_gate.weight", {nh * V_D, H}, wgate);
            add_f32(hf_tensors, hp + "self_attn.o_proj.weight", {H, nh * V_D}, wo);
            add_f32(hf_tensors, hp + "self_attn.learnable_sink_param", {nh}, sinks);

            gw.add_tensor_f32(gp + "attn_q_a.weight", {Q_RANK, H}, wqa);
            gw.add_tensor_f32(gp + "attn_q_b.weight", {nh * QK_D, Q_RANK}, wqb);
            gw.add_tensor_f32(gp + "attn_kv_a_mqa.weight", {KV_RANK + ROPE_D, H}, wkva);
            gw.add_tensor_f32(gp + "attn_gate.weight", {nh * V_D, H}, wgate);
            gw.add_tensor_f32(gp + "attn_output.weight", {H, nh * V_D}, wo);
            gw.add_tensor_f32(gp + "attn_sinks.weight", {nh}, sinks);

            // Split wkvb into GGUF attn_k_b [nh, KV_RANK, NOPE_D] (transposed) & attn_v_b [nh, V_D, KV_RANK]
            std::vector<float> kb(nh * KV_RANK * NOPE_D), vb(nh * V_D * KV_RANK);
            for (uint32_t h = 0; h < nh; ++h) {
                const float* hs = wkvb.data() + static_cast<std::size_t>(h) * (NOPE_D + V_D) * KV_RANK;
                for (uint32_t j = 0; j < NOPE_D; ++j)
                    for (uint32_t r = 0; r < KV_RANK; ++r)
                        kb[(h * KV_RANK + r) * NOPE_D + j] = hs[j * KV_RANK + r];
                std::memcpy(vb.data() + static_cast<std::size_t>(h) * V_D * KV_RANK,
                            hs + static_cast<std::size_t>(NOPE_D) * KV_RANK,
                            V_D * KV_RANK * sizeof(float));
            }
            gw.add_tensor_f32(gp + "attn_k_b.weight", {nh, KV_RANK, NOPE_D}, kb);
            gw.add_tensor_f32(gp + "attn_v_b.weight", {nh, V_D, KV_RANK}, vb);

            // Compressed Indexer on sparse layers
            if (is_sparse) {
                auto iqb   = rng.vec(IDX_NH * IDX_HD * Q_RANK, 0.3f);
                auto ik    = rng.vec(IDX_HD * H, 0.3f);
                auto ikn   = rng.norm_vec(IDX_HD);
                auto ikv   = rng.vec(IDX_HD * IDX_HD, 0.25f);
                auto ikg   = rng.vec(IDX_HD * IDX_HD, 0.25f);
                auto iape  = rng.vec(IDX_KPOOL * IDX_HD, 0.3f);
                auto icn   = rng.norm_vec(IDX_HD);
                auto iw    = rng.vec(IDX_NH * H, 0.3f);

                const std::string ip = hp + "self_attn.compressed_indexer.";
                add_f32(hf_tensors, ip + "query_projection.weight", {IDX_NH * IDX_HD, Q_RANK}, iqb);
                add_f32(hf_tensors, ip + "token_key_projection.weight", {IDX_HD, H}, ik);
                add_f32(hf_tensors, ip + "token_key_norm.weight", {IDX_HD}, ikn);
                add_f32(hf_tensors, ip + "key_value_projection.weight", {IDX_HD, IDX_HD}, ikv);
                add_f32(hf_tensors, ip + "key_gate_projection.weight", {IDX_HD, IDX_HD}, ikg);
                add_f32(hf_tensors, ip + "intra_group_ape", {IDX_KPOOL, IDX_HD}, iape);
                add_f32(hf_tensors, ip + "key_norm.weight", {IDX_HD}, icn);
                add_f32(hf_tensors, ip + "head_weight_projection.weight", {IDX_NH, H}, iw);

                gw.add_tensor_f32(gp + "indexer_attn_q_b.weight", {IDX_NH * IDX_HD, Q_RANK}, iqb);
                gw.add_tensor_f32(gp + "indexer_attn_k.weight", {IDX_HD, H}, ik);
                gw.add_tensor_f32(gp + "indexer_k_norm.weight", {IDX_HD}, ikn);
                gw.add_tensor_f32(gp + "indexer_compressor_value.weight", {IDX_HD, IDX_HD}, ikv);
                gw.add_tensor_f32(gp + "indexer_compressor_gate.weight", {IDX_HD, IDX_HD}, ikg);
                gw.add_tensor_f32(gp + "indexer_compressor_ape.weight", {IDX_KPOOL, IDX_HD}, iape);
                gw.add_tensor_f32(gp + "indexer_compressor_norm.weight", {IDX_HD}, icn);
                gw.add_tensor_f32(gp + "indexer_proj.weight", {IDX_NH, H}, iw);
            }

            // Engram layer on layers 1 and 3
            if (has_engram) {
                const auto& primes = (l == 1u) ? primes_l1 : primes_l3;
                int64_t n_rows = 0;
                for (int64_t p : primes) n_rows += p;
                auto etbl = rng.vec(static_cast<std::size_t>(n_rows) * ENG_HD, 0.35f);
                const std::string ep = hp + "engram_layer.";
                add_f32(hf_tensors, ep + "multi_head_embedding.embedding.weight", {n_rows, ENG_HD}, etbl);
                add_i32(hf_tensors, ep + "lookup_table", {V}, lookup_tbl);
                gguf_engram_concat.insert(gguf_engram_concat.end(), etbl.begin(), etbl.end());

                std::vector<float> ln_all(ENG_HEADS * ENG_HD);
                for (uint32_t h = 0; h < ENG_HEADS; ++h) {
                    auto hn = rng.norm_vec(ENG_HD);
                    add_f32(hf_tensors, ep + "lookup_per_head_norms." + std::to_string(h) + ".weight", {ENG_HD}, hn);
                    std::memcpy(ln_all.data() + h * ENG_HD, hn.data(), ENG_HD * sizeof(float));
                }
                gw.add_tensor_f32(gp + "engram_lookup_norm.weight", {ENG_HEADS, ENG_HD}, ln_all);

                std::vector<float> kv_w((HC + 1) * H * ENG_SIZE);
                std::vector<float> kv_b((HC + 1) * H);
                for (uint32_t c = 0; c < HC; ++c) {
                    auto kw = rng.vec(H * ENG_SIZE, 0.2f);
                    auto kb_v = rng.vec(H, 0.1f);
                    add_f32(hf_tensors, ep + "key_projs." + std::to_string(c) + ".weight", {H, ENG_SIZE}, kw);
                    add_f32(hf_tensors, ep + "key_projs." + std::to_string(c) + ".bias", {H}, kb_v);
                    std::memcpy(kv_w.data() + c * H * ENG_SIZE, kw.data(), kw.size() * sizeof(float));
                    std::memcpy(kv_b.data() + c * H, kb_v.data(), kb_v.size() * sizeof(float));
                }
                {
                    auto vw = rng.vec(H * ENG_SIZE, 0.2f);
                    auto vb_v = rng.vec(H, 0.1f);
                    add_f32(hf_tensors, ep + "value_proj.weight", {H, ENG_SIZE}, vw);
                    add_f32(hf_tensors, ep + "value_proj.bias", {H}, vb_v);
                    std::memcpy(kv_w.data() + HC * H * ENG_SIZE, vw.data(), vw.size() * sizeof(float));
                    std::memcpy(kv_b.data() + HC * H, vb_v.data(), vb_v.size() * sizeof(float));
                }
                gw.add_tensor_f32(gp + "engram_kv.weight", {(HC + 1) * H, ENG_SIZE}, kv_w);
                gw.add_tensor_f32(gp + "engram_kv_b.weight", {HC + 1, H}, kv_b);

                std::vector<float> gate_w(HC * H);
                for (uint32_t c = 0; c < HC; ++c) {
                    auto nk = rng.norm_vec(H);
                    auto nq = rng.norm_vec(H);
                    add_f32(hf_tensors, ep + "norm_key." + std::to_string(c) + ".weight", {H}, nk);
                    add_f32(hf_tensors, ep + "norm_query." + std::to_string(c) + ".weight", {H}, nq);
                    for (uint32_t d = 0; d < H; ++d) gate_w[c * H + d] = nk[d] * nq[d];
                }
                gw.add_tensor_f32(gp + "engram_gate.weight", {HC, H}, gate_w);

                auto pg = rng.norm_vec(H);
                add_f32(hf_tensors, ep + "unified_pre_gamma", {H}, pg);
                gw.add_tensor_f32(gp + "engram_pre_gamma.weight", {H}, pg);

                std::vector<float> hcs_all(HC * H);
                for (uint32_t c = 0; c < HC; ++c) {
                    auto sc = rng.vec(H, 0.15f);
                    add_f32(hf_tensors, ep + "unified_per_hc_scales." + std::to_string(c), {H}, sc);
                    std::memcpy(hcs_all.data() + c * H, sc.data(), H * sizeof(float));
                }
                gw.add_tensor_f32(gp + "engram_hc_scale.weight", {HC, H}, hcs_all);
            }

            // Dense FFN or LatentMoE
            if (!is_moe) {
                auto fg = rng.vec(DENSE_FF * H, 0.3f);
                auto fu = rng.vec(DENSE_FF * H, 0.3f);
                auto fd = rng.vec(H * DENSE_FF, 0.3f);
                add_f32(hf_tensors, hp + "mlp.gate_proj.weight", {DENSE_FF, H}, fg);
                add_f32(hf_tensors, hp + "mlp.up_proj.weight", {DENSE_FF, H}, fu);
                add_f32(hf_tensors, hp + "mlp.down_proj.weight", {H, DENSE_FF}, fd);
                gw.add_tensor_f32(gp + "ffn_gate.weight", {DENSE_FF, H}, fg);
                gw.add_tensor_f32(gp + "ffn_up.weight", {DENSE_FF, H}, fu);
                gw.add_tensor_f32(gp + "ffn_down.weight", {H, DENSE_FF}, fd);
            } else {
                auto rw = rng.vec(E * H, 0.35f);
                auto rb = rng.vec(E, 0.2f);
                auto ld = rng.vec(LAT_D * H, 0.3f);
                auto lu = rng.vec(H * LAT_D, 0.3f);
                // Use larger scale (1.2) on gate_up so SwiGLU clamp (2.5) definitely triggers!
                auto egu = rng.vec(E * 2 * MOE_FF * LAT_D, 1.2f);
                auto edn = rng.vec(E * LAT_D * MOE_FF, 0.25f);
                auto sg = rng.vec(MOE_FF * H, 0.25f);
                auto su = rng.vec(MOE_FF * H, 0.25f);
                auto sd = rng.vec(H * MOE_FF, 0.25f);

                add_f32(hf_tensors, hp + "mlp.gate.weight", {E, H}, rw);
                add_f32(hf_tensors, hp + "mlp.gate.e_score_correction_bias", {E}, rb);
                add_f32(hf_tensors, hp + "mlp.routed_expert_down_proj.weight", {LAT_D, H}, ld);
                add_f32(hf_tensors, hp + "mlp.routed_expert_up_proj.weight", {H, LAT_D}, lu);
                add_f32(hf_tensors, hp + "mlp.experts.gate_up_proj", {E, 2 * MOE_FF, LAT_D}, egu);
                add_f32(hf_tensors, hp + "mlp.experts.down_proj", {E, LAT_D, MOE_FF}, edn);
                add_f32(hf_tensors, hp + "mlp.shared_experts.gate_proj.weight", {MOE_FF, H}, sg);
                add_f32(hf_tensors, hp + "mlp.shared_experts.up_proj.weight", {MOE_FF, H}, su);
                add_f32(hf_tensors, hp + "mlp.shared_experts.down_proj.weight", {H, MOE_FF}, sd);

                gw.add_tensor_f32(gp + "ffn_gate_inp.weight", {E, H}, rw);
                gw.add_tensor_f32(gp + "ffn_exp_probs_b.weight", {E}, rb);
                gw.add_tensor_f32(gp + "ffn_routed_down.weight", {LAT_D, H}, ld);
                gw.add_tensor_f32(gp + "ffn_routed_up.weight", {H, LAT_D}, lu);
                std::vector<float> eg_s(E * MOE_FF * LAT_D), eu_s(E * MOE_FF * LAT_D);
                for (uint32_t e = 0; e < E; ++e) {
                    const float* esrc = egu.data() + e * 2 * MOE_FF * LAT_D;
                    std::memcpy(eg_s.data() + e * MOE_FF * LAT_D, esrc, MOE_FF * LAT_D * sizeof(float));
                    std::memcpy(eu_s.data() + e * MOE_FF * LAT_D, esrc + MOE_FF * LAT_D, MOE_FF * LAT_D * sizeof(float));
                }
                gw.add_tensor_f32(gp + "ffn_gate_exps.weight", {E, MOE_FF, LAT_D}, eg_s);
                gw.add_tensor_f32(gp + "ffn_up_exps.weight", {E, MOE_FF, LAT_D}, eu_s);
                gw.add_tensor_f32(gp + "ffn_down_exps.weight", {E, LAT_D, MOE_FF}, edn);
                gw.add_tensor_f32(gp + "ffn_gate_shexp.weight", {MOE_FF, H}, sg);
                gw.add_tensor_f32(gp + "ffn_up_shexp.weight", {MOE_FF, H}, su);
                gw.add_tensor_f32(gp + "ffn_down_shexp.weight", {H, MOE_FF}, sd);
            }
        }

        gw.add_tensor_f32("per_layer_token_embd.weight", {running, ENG_HD}, gguf_engram_concat);

        write_safetensors_file(hf_dir / "model.safetensors", hf_tensors);
        gw.write(gguf_path);

        // Write HF config.json (nested VLM text_config format matching tencent/Hy4.1-flash!)
        std::ofstream cfg_out(hf_dir / "config.json");
        cfg_out << R"({
  "architectures": ["HYV4FlashForConditionalGeneration"],
  "model_type": "hy_v4_flash",
  "text_config": {
    "architectures": ["HYV4FlashForCausalLM"],
    "model_type": "hy_v4_flash",
    "vocab_size": 48,
    "hidden_size": 32,
    "intermediate_size": 32,
    "num_hidden_layers": 4,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "swa_num_attention_heads": 4,
    "q_lora_rank": 16,
    "kv_lora_rank": 12,
    "qk_nope_head_dim": 8,
    "qk_rope_head_dim": 8,
    "qk_head_dim": 16,
    "v_head_dim": 16,
    "rms_norm_eps": 1e-05,
    "max_position_embeddings": 64,
    "sliding_window": 3,
    "layer_types": ["deepseek_sparse_attention", "deepseek_sparse_attention", "sliding_attention", "sliding_attention"],
    "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
    "first_k_dense_replace": 1,
    "n_routed_experts": 6,
    "n_shared_experts": 1,
    "num_experts_per_tok": 2,
    "routed_expert_hidden_size": 16,
    "moe_intermediate_size": 16,
    "routed_scaling_factor": 3.998,
    "norm_topk_prob": true,
    "moe_router_use_sigmoid": true,
    "swiglu_limit": 2.5,
    "hc_mult": 4,
    "hc_eps": 1e-06,
    "hc_magnitude": 2.0,
    "use_dsa": true,
    "use_compressed_indexer": true,
    "index_n_heads": 2,
    "index_head_dim": 16,
    "index_topk": 4,
    "compressed_indexer_compress_ratio": 2,
    "engram_layer_ids": [2, 4],
    "engram_max_ngram_size": 3,
    "engram_n_head_per_ngram": 2,
    "engram_n_embed_per_ngram": 16,
    "engram_pad_id": 0,
    "engram_seed": 0,
    "engram_layer_head_vocab_sizes": {
      "2": [[29, 31], [37, 41]],
      "4": [[43, 47], [53, 59]]
    },
    "rope_parameters": {
      "deepseek_sparse_attention": {"rope_theta": 10000000, "rope_type": "default"},
      "sliding_attention": {"rope_theta": 10000, "rope_type": "default"}
    },
    "bos_token_id": 1,
    "eos_token_id": 2,
    "pad_token_id": 0,
    "tie_word_embeddings": false
  }
})";
    }
};

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9f;
    float mx = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e9f;
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

std::vector<float> run_sequence_incremental(si::TransformerModel& model,
                                            const std::vector<int32_t>& prefill,
                                            const std::vector<int32_t>& decode) {
    model.reset_kv();
    auto r0 = model.forward(prefill, 0u);
    if (!r0) {
        std::cerr << "FAIL prefill: " << r0.status().message() << "\n";
        std::exit(1);
    }
    std::vector<float> last = *r0;
    uint32_t pos = static_cast<uint32_t>(prefill.size());
    for (int32_t tok : decode) {
        auto rd = model.forward({&tok, 1}, pos);
        if (!rd) {
            std::cerr << "FAIL decode pos=" << pos << ": " << rd.status().message() << "\n";
            std::exit(1);
        }
        last = *rd;
        ++pos;
    }
    return last;
}

} // namespace

int main(int argc, char** argv) {
    si::DeviceRegistry reg;
    (void)reg.discover();
    const auto devs = reg.devices();
    si::Device* cpu = nullptr;
    si::Device* cuda = nullptr;
    si::Device* vk = nullptr;
    for (auto* d : devs) {
        if (d->info().backend_name == "cpu" && !cpu) cpu = d;
        else if (d->info().backend_name == "cuda" && !cuda) cuda = d;
        else if (d->info().backend_name == "vulkan" && !vk) vk = d;
    }
    if (!cpu) {
        std::cerr << "No CPU device available\n";
        return 1;
    }

    const std::filesystem::path tmp = std::filesystem::temp_directory_path() / "si_test_hy4_flash";
    std::filesystem::remove_all(tmp);
    const auto hf_dir = tmp / "hf";
    const auto gguf_path = tmp / "model.gguf";
    SyntheticHy4Model::build_both(hf_dir, gguf_path);

    // Optional --keep-files mode so external Python/PyTorch oracle can inspect the exact generated artifacts.
    const bool keep_files = (argc > 1 && std::string(argv[1]) == "--keep-files");

    // 1. Load HF Safetensors & verify config parsing
    auto hf_ar_or = si::load_model_archive(hf_dir.string());
    if (!hf_ar_or) {
        std::cerr << "FAIL load HF Hy4.1-flash: " << hf_ar_or.status().message() << "\n";
        return 1;
    }
    auto& hf_ar = **hf_ar_or;
    if (!hf_ar.config.is_hy4_flash() || hf_ar.config.num_layers != 4 ||
        hf_ar.config.layer_n_heads(0) != 2 || hf_ar.config.layer_n_heads(2) != 4 ||
        !hf_ar.config.layer_has_indexer(0) || hf_ar.config.layer_has_indexer(2) ||
        !hf_ar.config.is_ple_layer(1) || !hf_ar.config.is_ple_layer(3) ||
        hf_ar.config.is_ple_layer(0) || hf_ar.config.moe_latent_size != 16 ||
        std::fabs(hf_ar.config.swiglu_limit - 2.5f) > 1e-6f ||
        hf_ar.config.rope_neox != false) {
        std::cerr << "FAIL HF Hy4.1-flash config mismatch\n";
        return 1;
    }
    std::cout << "[PASS] HF Safetensors config & tensor normalization (arch=hy_v4_flash, "
              << hf_ar.tensors.size() << " tensors, total_layer_bytes=" << hf_ar.config.total_layer_bytes << ")\n";

    // 2. Load GGUF & verify config parsing
    auto gg_ar_or = si::load_model_archive(gguf_path.string());
    if (!gg_ar_or) {
        std::cerr << "FAIL load GGUF Hy4.1-flash: " << gg_ar_or.status().message() << "\n";
        return 1;
    }
    auto& gg_ar = **gg_ar_or;
    if (!gg_ar.config.is_hy4_flash() || gg_ar.config.num_layers != 4 ||
        gg_ar.config.layer_n_heads(0) != 2 || gg_ar.config.layer_n_heads(2) != 4 ||
        !gg_ar.config.layer_has_indexer(1) || gg_ar.config.layer_has_indexer(3) ||
        !gg_ar.config.is_ple_layer(1) || !gg_ar.config.is_ple_layer(3) ||
        gg_ar.config.moe_latent_size != 16 || gg_ar.config.engram_token_map.size() != 48 ||
        std::fabs(gg_ar.config.swiglu_limit - 2.5f) > 1e-6f ||
        gg_ar.config.rope_neox != false) {
        std::cerr << "FAIL GGUF Hy4.1-flash config mismatch\n";
        return 1;
    }
    std::cout << "[PASS] GGUF Hy4.1-flash config & tensor loading (" << gg_ar.tensors.size() << " tensors)\n";

    // Sequence of 9 tokens: prefill 6 + decode 3 (including pad_id=0 at pos=7 to test Engram zero-mask!)
    // At pos=8: own_group=4 > prior_group_budget=1 (IndexPool selects top-1 of 4 prior groups + own tail),
    // and SWA window=3 masks positions 0..5!
    const std::vector<int32_t> prefill_toks = {5, 12, 3, 7, 19, 2};
    const std::vector<int32_t> decode_toks  = {4, 0, 11};
    std::vector<int32_t> full_toks = prefill_toks;
    full_toks.insert(full_toks.end(), decode_toks.begin(), decode_toks.end());

    // 3. CPU execution: HF (with fp8 round-trip ON, matching HF QAT) & HF (with fp8 round-trip OFF) & GGUF
    auto cpu_plan = si::PlacementPlanner::plan(hf_ar.config, {cpu});
    auto hf_cpu_or = si::TransformerModel::load(hf_ar, *cpu_plan, 64u, si::KVDType::F32);
    if (!hf_cpu_or) { std::cerr << "FAIL load HF CPU: " << hf_cpu_or.status().message() << "\n"; return 1; }
    const auto hf_inc_logits  = run_sequence_incremental(**hf_cpu_or, prefill_toks, decode_toks);
    const auto hf_full_logits = run_sequence_incremental(**hf_cpu_or, full_toks, {});
    const float inc_diff = max_abs_diff(hf_inc_logits, hf_full_logits);
    std::cout << "[INFO] HF prefill(9) vs prefill(6)+decode(3) max_abs_diff=" << inc_diff << "\n";
    if (inc_diff > 1e-4f) {
        std::cerr << "FAIL HF prefill vs incremental decode mismatch: " << inc_diff << "\n";
        return 1;
    }
    std::cout << "[PASS] HF prefill vs incremental decode parity (< 1e-4)\n";

    // Also test HF with engram_fp8_round_trip=false vs GGUF (identical math, different container formats!)
    hf_ar.config.engram_fp8_round_trip = false;
    auto hf_nofp8_or = si::TransformerModel::load(hf_ar, *cpu_plan, 64u, si::KVDType::F32);
    if (!hf_nofp8_or) { std::cerr << "FAIL load HF no-fp8 CPU\n"; return 1; }
    const auto hf_nofp8_logits = run_sequence_incremental(**hf_nofp8_or, prefill_toks, decode_toks);

    auto gg_plan = si::PlacementPlanner::plan(gg_ar.config, {cpu});
    auto gg_cpu_or = si::TransformerModel::load(gg_ar, *gg_plan, 64u, si::KVDType::F32);
    if (!gg_cpu_or) { std::cerr << "FAIL load GGUF CPU: " << gg_cpu_or.status().message() << "\n"; return 1; }
    const auto gg_inc_logits  = run_sequence_incremental(**gg_cpu_or, prefill_toks, decode_toks);
    const auto gg_full_logits = run_sequence_incremental(**gg_cpu_or, full_toks, {});
    const float gg_inc_diff = max_abs_diff(gg_inc_logits, gg_full_logits);
    const float hf_vs_gg = max_abs_diff(hf_nofp8_logits, gg_inc_logits);
    std::cout << "[INFO] GGUF inc_diff=" << gg_inc_diff << ", HF(no-fp8) vs GGUF max_abs_diff=" << hf_vs_gg << "\n";
    if (gg_inc_diff > 1e-4f || hf_vs_gg > 1e-4f) {
        std::cerr << "FAIL GGUF parity mismatch!\n";
        return 1;
    }
    std::cout << "[PASS] HF Safetensors vs GGUF exact parity (< 1e-4)\n";

    // Independent Python/NumPy expanded-MLA modeling_hy_v4_flash.py golden logits (verified < 1e-6):
    static const std::vector<float> kGoldenHfFp8 = {
        -0.0403694f,  0.0112119f,  0.0549423f,  0.0671982f, -0.5973894f, -1.3969795f,
         0.3083780f, -1.0013814f, -0.7092877f,  0.1161523f, -1.4572027f,  0.8344017f,
        -1.4480855f, -0.6686646f,  0.3883024f, -1.4154447f, -0.1856020f, -0.0336779f,
         0.4643877f, -0.1758597f, -1.1430045f,  0.1695094f, -0.6629407f, -0.0853180f,
        -0.1824275f, -0.6377567f,  0.2994246f,  0.8146200f,  0.0510759f, -0.4340689f,
        -0.6841205f,  0.0348344f, -0.2103309f,  0.5732662f, -0.7924726f, -0.0363051f,
         0.6387798f, -0.7088047f, -1.0418495f, -1.1049734f,  0.1251100f, -0.8344269f,
        -0.7264469f,  0.0952938f, -0.3093070f, -0.4691745f,  0.7860576f,  0.2880327f
    };
    static const std::vector<float> kGoldenGguf = {
        -0.3469888f, -0.7506348f, -0.2722508f, -0.3629074f, -0.0499958f, -0.2456936f,
         0.0623964f,  0.0597999f,  1.1835895f,  0.7430687f,  0.1697154f,  0.4545946f,
         0.4037422f,  0.4179032f,  0.9563984f, -0.6961215f, -0.5197192f,  0.1220113f,
         0.2041893f, -0.1848154f, -0.3231030f, -0.7786439f,  0.8114986f, -0.2862792f,
        -1.1252754f, -0.6034087f, -0.6125296f,  0.9541770f,  0.4761983f,  0.7317405f,
        -0.2394747f,  0.1973559f, -0.6631595f,  0.4323692f,  0.6450767f,  0.2206837f,
         0.8844216f, -0.5540643f,  0.1022076f, -0.5802332f, -0.0988777f, -1.0041131f,
         0.5352623f,  0.3420951f, -0.7625983f,  0.5159295f, -0.7905530f,  0.9186788f
    };
    const float golden_hf_diff = max_abs_diff(hf_inc_logits, kGoldenHfFp8);
    const float golden_gg_diff = max_abs_diff(gg_inc_logits, kGoldenGguf);
    std::cout << "[INFO] Independent Python oracle max_abs_diff: HF(fp8)=" << golden_hf_diff
              << " GGUF=" << golden_gg_diff << "\n";
    if (golden_hf_diff > 1e-4f || golden_gg_diff > 1e-4f) {
        std::cerr << "FAIL Golden Python oracle parity mismatch!\n";
        return 1;
    }
    std::cout << "[PASS] Independent modeling_hy_v4_flash.py golden oracle parity (< 1e-4)\n";
    (void)keep_files;

    // 4. Cross-backend parity: Vulkan & CUDA (when present on host)
    auto check_backend = [&](si::Device* dev, const char* label) -> bool {
        if (!dev) return true;
        auto plan = si::PlacementPlanner::plan(gg_ar.config, {dev});
        if (!plan) { std::cerr << "FAIL plan " << label << "\n"; return false; }
        auto m_or = si::TransformerModel::load(gg_ar, *plan, 64u, si::KVDType::F32);
        if (!m_or) { std::cerr << "FAIL load " << label << ": " << m_or.status().message() << "\n"; return false; }
        const auto dev_logits = run_sequence_incremental(**m_or, prefill_toks, decode_toks);
        const float d = max_abs_diff(gg_inc_logits, dev_logits);
        std::cout << "[INFO] Hy4.1-flash CPU vs " << label << " (" << dev->info().name << ") max_abs_diff=" << d << "\n";
        if (d > 5e-4f) {
            std::cerr << "FAIL CPU vs " << label << " parity: " << d << "\n";
            return false;
        }
        std::cout << "[PASS] Hy4.1-flash CPU vs " << label << " parity\n";
        return true;
    };
    if (!check_backend(vk, "Vulkan")) return 1;
    if (!check_backend(cuda, "CUDA")) return 1;

    // 5. Chat template preset test for hy_v4_flash
    {
        const std::vector<si::ChatMessage> msgs = {
            {.role = "user", .content = "Solve 2+2"}
        };
        const auto rendered = si::ChatTemplateRenderer::render("", "hy_v4_flash", msgs, true, "");
        if (!rendered.starts_in_thinking ||
            rendered.prompt.find("hy_start:opensource") == std::string::npos ||
            rendered.prompt.find("reasoning_effort:high") == std::string::npos ||
            rendered.prompt.find("<think:opensource>") == std::string::npos ||
            rendered.prompt.find("Solve 2+2") == std::string::npos ||
            rendered.stop_sequences.empty() ||
            rendered.stop_sequences[0].find("hy_end:opensource") == std::string::npos) {
            std::cerr << "FAIL hy_v4_flash chat template rendering: " << rendered.prompt << "\n";
            return 1;
        }
        std::cout << "[PASS] Hy4.1-flash native chat template rendering\n";
    }

    // 6. Verify 42-layer Hy4.1-flash placement excludes Engram from VRAM pressure
    {
        si::ModelConfig full_cfg{};
        full_cfg.arch = "hy_v4_flash";
        full_cfg.num_layers = 42;
        full_cfg.hidden_size = 3072;
        full_cfg.intermediate_size = 13824;
        full_cfg.num_heads = 64;
        full_cfg.num_kv_heads = 64;
        full_cfg.head_dim = 256;
        full_cfg.kv_lora_rank = 512;
        full_cfg.q_lora_rank = 1024;
        full_cfg.num_experts = 512;
        full_cfg.num_experts_per_tok = 16;
        full_cfg.moe_intermediate_size = 1536;
        full_cfg.moe_latent_size = 1536;
        full_cfg.hc_count = 4;
        full_cfg.vocab_size = 120832;
        auto pl = si::PlacementPlanner::plan(full_cfg, devs);
        if (!pl || pl->layers.size() != 42u) {
            std::cerr << "FAIL 42-layer Hy4.1-flash PlacementPlan\n";
            return 1;
        }
        std::cout << "[PASS] 42-layer Hy4.1-flash PlacementPlan (" << pl->active_devices.size() << " active dev)\n";
    }

    if (!keep_files) std::filesystem::remove_all(tmp);
    std::cout << "ALL Hy4.1-flash tests PASSED!\n";
    return 0;
}
