#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "arch/transformer.h"
#include "model/chat_template.h"
#include "runtime/sampler.h"
#include "core/thread_pool.h"
#include <atomic>
#include "model/model_config.h"
#include "plan/planner.h"
#include "runtime/gdn.h"
#include "smoothinfer/hal.h"
#include "smoothinfer/quant.h"
#include "hal/registry.h"

namespace {

int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        ++g_failures; \
    } \
} while (0)

// Minimal GGUF v3 writer for synthetic NemoChonk end-to-end validation.
class MiniGgufWriter {
public:
    void add_str(const std::string& k, const std::string& v) {
        Entry e; e.k = k; e.t = 8; e.s = v; kvs_.push_back(std::move(e));
    }
    void add_u32(const std::string& k, uint32_t v) {
        Entry e; e.k = k; e.t = 4; e.u32 = v; kvs_.push_back(std::move(e));
    }
    void add_f32(const std::string& k, float v) {
        Entry e; e.k = k; e.t = 6; e.f32 = v; kvs_.push_back(std::move(e));
    }
    void add_bool(const std::string& k, bool v) {
        Entry e; e.k = k; e.t = 7; e.b = v; kvs_.push_back(std::move(e));
    }
    void add_i32_arr(const std::string& k, const std::vector<int32_t>& arr) {
        Entry e; e.k = k; e.t = 9; e.arr_t = 5; e.i32_arr = arr; kvs_.push_back(std::move(e));
    }
    void add_str_arr(const std::string& k, const std::vector<std::string>& arr) {
        Entry e; e.k = k; e.t = 9; e.arr_t = 8; e.str_arr = arr; kvs_.push_back(std::move(e));
    }
    void add_tensor(const std::string& name, const std::vector<uint64_t>& ggml_dims,
                    uint32_t ggml_type, const void* data, std::size_t nbytes) {
        Tensor t;
        t.name = name;
        t.dims = ggml_dims;
        t.type = ggml_type;
        t.bytes.resize(nbytes);
        std::memcpy(t.bytes.data(), data, nbytes);
        tensors_.push_back(std::move(t));
    }

    bool write(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        auto w_u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
        auto w_u64 = [&](uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); };
        auto w_i32 = [&](int32_t v)  { f.write(reinterpret_cast<const char*>(&v), 4); };
        auto w_f32 = [&](float v)    { f.write(reinterpret_cast<const char*>(&v), 4); };
        auto w_str = [&](const std::string& s) { w_u64(s.size()); f.write(s.data(), static_cast<std::streamsize>(s.size())); };

        f.write("GGUF", 4);
        w_u32(3);
        w_u64(tensors_.size());
        w_u64(kvs_.size());
        for (const auto& e : kvs_) {
            w_str(e.k);
            w_u32(e.t);
            if (e.t == 8) w_str(e.s);
            else if (e.t == 4) w_u32(e.u32);
            else if (e.t == 6) w_f32(e.f32);
            else if (e.t == 7) { uint8_t b = e.b ? 1 : 0; f.write(reinterpret_cast<const char*>(&b), 1); }
            else if (e.t == 9) {
                w_u32(e.arr_t);
                if (e.arr_t == 5) {
                    w_u64(e.i32_arr.size());
                    for (int32_t v : e.i32_arr) w_i32(v);
                } else {
                    w_u64(e.str_arr.size());
                    for (const auto& s : e.str_arr) w_str(s);
                }
            }
        }
        uint64_t cur_off = 0;
        for (const auto& t : tensors_) {
            w_str(t.name);
            w_u32(static_cast<uint32_t>(t.dims.size()));
            for (uint64_t d : t.dims) w_u64(d);
            w_u32(t.type);
            w_u64(cur_off);
            cur_off += ((t.bytes.size() + 31u) / 32u) * 32u;
        }
        auto pos = static_cast<std::size_t>(f.tellp());
        const std::size_t pad = ((pos + 31u) / 32u) * 32u - pos;
        std::vector<char> zeros(32, 0);
        if (pad > 0) f.write(zeros.data(), static_cast<std::streamsize>(pad));
        for (const auto& t : tensors_) {
            f.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
            const std::size_t tpad = ((t.bytes.size() + 31u) / 32u) * 32u - t.bytes.size();
            if (tpad > 0) f.write(zeros.data(), static_cast<std::streamsize>(tpad));
        }
        return static_cast<bool>(f);
    }

private:
    struct Entry {
        std::string k;
        uint32_t t = 0;
        uint32_t arr_t = 0;
        uint32_t u32 = 0;
        float f32 = 0.0f;
        bool b = false;
        std::string s;
        std::vector<int32_t> i32_arr;
        std::vector<std::string> str_arr;
    };
    struct Tensor {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t type = 0;
        std::vector<uint8_t> bytes;
    };
    std::vector<Entry> kvs_;
    std::vector<Tensor> tensors_;
};

void test_ggml_mxfp4_layout_and_simd() {
    // 1. Verify bit-exact GGML block_mxfp4 layout:
    //    low nibbles -> indices 0..15, high nibbles -> indices 16..31, scale = ggml_e8m0_to_fp32_half(e) * kvalues_mxfp4
    si::BlockMXFP4 blk{};
    blk.e = 128;  // d_half = 2^(128 - 128) = 1.0f -> values = kvalues_mxfp4 = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12}
    for (int j = 0; j < 16; ++j) {
        const uint8_t lo = static_cast<uint8_t>(j & 0x0F);
        const uint8_t hi = static_cast<uint8_t>((15 - j) & 0x0F);
        blk.qs[j] = static_cast<uint8_t>(lo | (hi << 4));
    }
    constexpr float kExpected[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    float out[32]{};
    CHECK(si::dequantize_row(si::DType::MXFP4, &blk, out, 32), "dequantize_row MXFP4 succeeded");
    for (int j = 0; j < 16; ++j) {
        CHECK(std::fabs(out[j] - kExpected[j]) < 1e-6f, "MXFP4 low nibble matches GGML out[j]");
        CHECK(std::fabs(out[j + 16] - kExpected[15 - j]) < 1e-6f, "MXFP4 high nibble matches GGML out[j+16]");
    }

    // 2. Verify e == 0 subnormal handling matches ggml_e8m0_to_fp32_half(0) = 2^-128
    si::BlockMXFP4 blk0{};
    blk0.e = 0;
    blk0.qs[0] = 0x22;  // nib=2 -> kvalues_mxfp4[2] = 2 -> 2 * 2^-128 = 2^-127
    si::dequantize_row(si::DType::MXFP4, &blk0, out, 32);
    CHECK(out[0] > 0.0f && std::fabs(out[0] - std::ldexp(1.0f, -127)) < 1e-44f, "MXFP4 e==0 subnormal exact");

    // 3. Verify vec_dot_quant_f32(MXFP4) and vec_dot_mxfp4_q8_1 SIMD parity against exact F32 dequant dot!
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const uint32_t K = 768;
    std::vector<float> a(K), w_src(K), w_deq(K);
    for (uint32_t i = 0; i < K; ++i) { a[i] = dist(rng); w_src[i] = dist(rng); }
    std::vector<uint8_t> w_mx(si::dtype_nbytes(si::DType::MXFP4, K));
    si::quantize_row_mxfp4(w_src.data(), w_mx.data(), K);
    si::dequantize_row(si::DType::MXFP4, w_mx.data(), w_deq.data(), K);

    float ref_dot = 0.0f;
    for (uint32_t i = 0; i < K; ++i) ref_dot += a[i] * w_deq[i];
    const float simd_f32_dot = si::vec_dot_quant_f32(si::DType::MXFP4, a.data(), w_mx.data(), K);
    CHECK(std::fabs(simd_f32_dot - ref_dot) < 1e-3f, "vec_dot_quant_f32 MXFP4 matches F32 reference");

    std::vector<si::BlockQ8_1> a_q8(K / 32);
    si::quantize_row_q8_1(a.data(), a_q8.data(), K);
    const float simd_q8_dot = si::vec_dot_mxfp4_q8_1(a_q8.data(), w_mx.data(), K);
    const float rel_err = std::fabs(simd_q8_dot - ref_dot) / std::max(1.0f, std::fabs(ref_dot));
    CHECK(rel_err < 0.02f, "vec_dot_mxfp4_q8_1 SIMD matches reference within Q8_1 quantization tolerance");

    // 4. Verify 4-row dense & sparse SIMD micro-kernels match single-row vec_dot_mxfp4_q8_1 to < 1e-4!
    std::vector<uint8_t> rows_mx[4];
    for (int r = 0; r < 4; ++r) {
        std::vector<float> wr(K);
        for (uint32_t i = 0; i < K; ++i) wr[i] = dist(rng);
        rows_mx[r].resize(si::dtype_nbytes(si::DType::MXFP4, K));
        si::quantize_row_mxfp4(wr.data(), rows_mx[r].data(), K);
    }
    float out_x4[4]{};
    si::vec_dot_mxfp4_q8_1_x4(a_q8.data(), rows_mx[0].data(), rows_mx[1].data(),
                              rows_mx[2].data(), rows_mx[3].data(), K, out_x4);
    for (int r = 0; r < 4; ++r) {
        const float ref_r = si::vec_dot_mxfp4_q8_1(a_q8.data(), rows_mx[r].data(), K);
        CHECK(std::fabs(out_x4[r] - ref_r) < 1e-4f, "vec_dot_mxfp4_q8_1_x4 matches single-row kernel");
    }

    // Sparse activation (75% zero blocks, mimicking ReLU^2 sparsity in NemoChonk)
    std::vector<float> a_sparse(K, 0.0f);
    std::vector<uint16_t> active_blks;
    for (uint32_t b = 0; b < K / 32; ++b) {
        if (b % 4 == 1) {
            for (uint32_t j = 0; j < 32; ++j) a_sparse[b * 32 + j] = std::max(0.0f, dist(rng));
            active_blks.push_back(static_cast<uint16_t>(b));
        }
    }
    std::vector<si::BlockQ8_1> a_sp_q8(K / 32);
    si::quantize_row_q8_1(a_sparse.data(), a_sp_q8.data(), K);
    float out_sp4[4]{};
    si::vec_dot_mxfp4_q8_1_sparse_x4(a_sp_q8.data(), active_blks.data(),
                                     static_cast<uint32_t>(active_blks.size()),
                                     rows_mx[0].data(), rows_mx[1].data(),
                                     rows_mx[2].data(), rows_mx[3].data(), out_sp4);
    for (int r = 0; r < 4; ++r) {
        const float ref_r = si::vec_dot_mxfp4_q8_1(a_sp_q8.data(), rows_mx[r].data(), K);
        CHECK(std::fabs(out_sp4[r] - ref_r) < 1e-4f, "vec_dot_mxfp4_q8_1_sparse_x4 matches single-row kernel");
    }

    // 5. Verify quantize_bf16_row_to_q8_0 matches F32 quantize_row_q8_0 and handles zero blocks cleanly
    {
        const uint32_t Kq = 256;
        std::vector<uint16_t> bf16_row(Kq, 0);
        std::vector<float> f32_row(Kq, 0.0f);
        for (uint32_t i = 32; i < Kq; ++i) {
            float v = dist(rng);
            uint32_t u = 0;
            std::memcpy(&u, &v, sizeof(float));
            const uint16_t b16 = static_cast<uint16_t>(u >> 16u);
            bf16_row[i] = b16;
            const uint32_t u2 = static_cast<uint32_t>(b16) << 16u;
            std::memcpy(&f32_row[i], &u2, sizeof(float));
        }
        std::vector<uint8_t> q8_bf16(si::dtype_nbytes(si::DType::Q8_0, Kq));
        std::vector<uint8_t> q8_ref(si::dtype_nbytes(si::DType::Q8_0, Kq));
        si::quantize_bf16_row_to_q8_0(bf16_row.data(), q8_bf16.data(), Kq);
        si::quantize_row_q8_0(f32_row.data(), q8_ref.data(), Kq);
        std::vector<float> dq_bf16(Kq), dq_ref(Kq);
        si::dequantize_row(si::DType::Q8_0, q8_bf16.data(), dq_bf16.data(), Kq);
        si::dequantize_row(si::DType::Q8_0, q8_ref.data(), dq_ref.data(), Kq);
        for (uint32_t i = 0; i < 32; ++i) {
            CHECK(dq_bf16[i] == 0.0f, "quantize_bf16_row_to_q8_0 zero block stays exact zero");
        }
        for (uint32_t i = 32; i < Kq; ++i) {
            CHECK(std::fabs(dq_bf16[i] - dq_ref[i]) < 1e-4f, "quantize_bf16_row_to_q8_0 matches quantize_row_q8_0");
            CHECK(std::fabs(dq_bf16[i] - f32_row[i]) < 0.02f, "quantize_bf16_row_to_q8_0 roundtrip accurate");
        }
    }

    std::printf("[PASS] MXFP4 GGML layout & SIMD dot parity (ref=%.4f, f32=%.4f, q8_1=%.4f, rel=%.5f)\n",
                ref_dot, simd_f32_dot, simd_q8_dot, rel_err);
}

void test_nemochonk_e2e_and_parity() {
    // Build a synthetic 3-layer NemoChonk model exercising ALL layer types:
    //   Layer 0: GDP (r=3, hv=64, hk=128) + Dense non-gated ReLU^2 FFN (128)
    //   Layer 1: GDP (r=3) + Attention-only (NO FFN sublayer!)
    //   Layer 2: MQA (kv_heads=1, no RoPE) + Latent MXFP4 non-gated ReLU^2 MoE (sigmoid + exp_probs_b + 3.16 scale + shared expert)
    const uint32_t H = 64;
    const uint32_t V = 128;
    const uint32_t n_head = 2;
    const uint32_t head_dim = 32;
    const uint32_t hc_mult = 3;
    const uint32_t ssm_h = 2;
    const uint32_t ssm_d = 128;
    const uint32_t ssm_v = 64;
    const uint32_t ssm_r = 3;
    const uint32_t ssm_conv = 4;
    const uint32_t ssm_inner = ssm_h * ssm_v;  // 128
    const uint32_t conv_ch = ssm_h * (ssm_d + ssm_r * (ssm_d + ssm_v));  // 2 * (128 + 3*(128+64)) = 1408
    const uint32_t dense_ff = 128;
    const uint32_t moe_lat = 64;
    const uint32_t moe_ff = 128;
    const uint32_t n_exp = 8;
    const uint32_t n_exp_used = 2;

    std::mt19937 rng(1337);
    std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
    auto rand_f32 = [&](std::size_t n) {
        std::vector<float> v(n);
        for (float& x : v) x = dist(rng);
        return v;
    };
    auto rand_mxfp4 = [&](uint32_t rows, uint32_t cols) {
        auto f = rand_f32(static_cast<std::size_t>(rows) * cols);
        const std::size_t rb = si::dtype_nbytes(si::DType::MXFP4, cols);
        std::vector<uint8_t> out(static_cast<std::size_t>(rows) * rb);
        for (uint32_t r = 0; r < rows; ++r) {
            si::quantize_row_mxfp4(f.data() + static_cast<std::size_t>(r) * cols, out.data() + static_cast<std::size_t>(r) * rb, cols);
        }
        return out;
    };

    MiniGgufWriter w;
    w.add_str("general.architecture", "nemochonk");
    w.add_str("general.name", "NemoChonk-Synthetic");
    w.add_u32("nemochonk.block_count", 3);
    w.add_u32("nemochonk.embedding_length", H);
    w.add_u32("nemochonk.context_length", 128);
    w.add_u32("nemochonk.attention.head_count", n_head);
    w.add_i32_arr("nemochonk.attention.head_count_kv", {0, 0, 1});
    w.add_i32_arr("nemochonk.feed_forward_length", {static_cast<int32_t>(dense_ff), 0, 0});
    w.add_i32_arr("nemochonk.expert_feed_forward_length", {0, 0, static_cast<int32_t>(moe_ff)});
    w.add_u32("nemochonk.attention.key_length", head_dim);
    w.add_u32("nemochonk.attention.value_length", head_dim);
    w.add_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
    w.add_f32("nemochonk.attention.layer_norm_epsilon", 1e-6f);
    w.add_u32("nemochonk.hyper_connection.count", hc_mult);
    w.add_u32("nemochonk.ssm.conv_kernel", ssm_conv);
    w.add_u32("nemochonk.ssm.group_count", ssm_h);
    w.add_u32("nemochonk.ssm.state_size", ssm_d);
    w.add_u32("nemochonk.ssm.time_step_rank", ssm_h);
    w.add_u32("nemochonk.ssm.inner_size", ssm_inner);
    w.add_u32("nemochonk.expert_count", n_exp);
    w.add_u32("nemochonk.expert_used_count", n_exp_used);
    w.add_u32("nemochonk.expert_shared_count", 1);
    w.add_u32("nemochonk.moe_latent_size", moe_lat);
    w.add_f32("nemochonk.expert_weights_scale", 3.16f);
    w.add_bool("nemochonk.expert_weights_norm", true);
    w.add_u32("nemochonk.expert_gating_func", 2);
    w.add_str("nemochonk.router_bias_space", "score");
    w.add_u32("nemochonk.attention.indexer.head_count", 2);
    w.add_u32("nemochonk.attention.indexer.key_length", 32);
    w.add_u32("nemochonk.attention.indexer.top_k", 2048);

    std::vector<std::string> vocab(V);
    for (uint32_t i = 0; i < V; ++i) vocab[i] = "tok" + std::to_string(i);
    w.add_str("tokenizer.ggml.model", "gpt2");
    w.add_str_arr("tokenizer.ggml.tokens", vocab);
    w.add_u32("tokenizer.ggml.bos_token_id", 1);
    w.add_u32("tokenizer.ggml.eos_token_id", 2);

    auto add_f32_t = [&](const std::string& name, const std::vector<uint64_t>& dims, const std::vector<float>& v) {
        w.add_tensor(name, dims, 0, v.data(), v.size() * sizeof(float));
    };

    add_f32_t("token_embd.weight", {H, V}, rand_f32(H * V));
    add_f32_t("output.weight", {H, V}, rand_f32(H * V));
    add_f32_t("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32_t("hc_head_read.weight", {hc_mult}, {0.35f, 0.35f, 0.30f});

    std::vector<float> id_mix = {0.9f, 0.05f, 0.05f, 0.05f, 0.9f, 0.05f, 0.05f, 0.05f, 0.9f};
    std::vector<float> hc_rw = {0.4f, 0.35f, 0.25f};

    for (uint32_t l = 0; l < 3; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32_t(p + "attn_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32_t(p + "hc_attn_read.weight", {hc_mult}, hc_rw);
        add_f32_t(p + "hc_attn_write.weight", {hc_mult}, hc_rw);
        add_f32_t(p + "hc_attn_mix.weight", {hc_mult, hc_mult}, id_mix);

        if (l < 2) {
            // GDP recurrent layer
            add_f32_t(p + "attn_q.weight", {H, ssm_h * ssm_d}, rand_f32(H * ssm_h * ssm_d));
            add_f32_t(p + "attn_k.weight", {H, ssm_r * ssm_h * ssm_d}, rand_f32(H * ssm_r * ssm_h * ssm_d));
            add_f32_t(p + "attn_v.weight", {H, ssm_r * ssm_inner}, rand_f32(H * ssm_r * ssm_inner));
            add_f32_t(p + "attn_gate.weight", {H, ssm_inner}, rand_f32(H * ssm_inner));
            add_f32_t(p + "attn_output.weight", {ssm_inner, H}, rand_f32(ssm_inner * H));
            add_f32_t(p + "ssm_conv1d.weight", {ssm_conv, conv_ch}, rand_f32(ssm_conv * conv_ch));
            add_f32_t(p + "ssm_alpha.weight", {H, ssm_h}, rand_f32(H * ssm_h));
            add_f32_t(p + "ssm_beta.weight", {H, ssm_r * ssm_h}, rand_f32(H * ssm_r * ssm_h));
            add_f32_t(p + "ssm_a.weight", {ssm_h}, std::vector<float>(ssm_h, -0.5f));
            add_f32_t(p + "ssm_dt.bias", {ssm_h}, std::vector<float>(ssm_h, 0.1f));
            add_f32_t(p + "ssm_norm.weight", {ssm_inner}, std::vector<float>(ssm_inner, 1.0f));
        } else {
            // MQA full attention (no RoPE)
            add_f32_t(p + "attn_q.weight", {H, n_head * head_dim}, rand_f32(H * n_head * head_dim));
            add_f32_t(p + "attn_k.weight", {H, head_dim}, rand_f32(H * head_dim));
            add_f32_t(p + "attn_v.weight", {H, head_dim}, rand_f32(H * head_dim));
            add_f32_t(p + "attn_output.weight", {n_head * head_dim, H}, rand_f32(n_head * head_dim * H));
        }

        if (l == 0) {
            add_f32_t(p + "ffn_norm.weight", {H}, std::vector<float>(H, 1.0f));
            add_f32_t(p + "hc_ffn_read.weight", {hc_mult}, hc_rw);
            add_f32_t(p + "hc_ffn_write.weight", {hc_mult}, hc_rw);
            add_f32_t(p + "hc_ffn_mix.weight", {hc_mult, hc_mult}, id_mix);
            add_f32_t(p + "ffn_up.weight", {H, dense_ff}, rand_f32(H * dense_ff));
            add_f32_t(p + "ffn_down.weight", {dense_ff, H}, rand_f32(dense_ff * H));
        } else if (l == 2) {
            add_f32_t(p + "ffn_norm.weight", {H}, std::vector<float>(H, 1.0f));
            add_f32_t(p + "hc_ffn_read.weight", {hc_mult}, hc_rw);
            add_f32_t(p + "hc_ffn_write.weight", {hc_mult}, hc_rw);
            add_f32_t(p + "hc_ffn_mix.weight", {hc_mult, hc_mult}, id_mix);
            add_f32_t(p + "hc_moe_read.weight", {hc_mult}, {0.3f, 0.4f, 0.3f});
            add_f32_t(p + "ffn_pre_exp_norm.weight", {H}, std::vector<float>(H, 1.0f));
            add_f32_t(p + "ffn_gate_inp.weight", {H, n_exp}, rand_f32(H * n_exp));
            add_f32_t(p + "exp_probs_b.bias", {n_exp}, rand_f32(n_exp));
            add_f32_t(p + "ffn_latent_down.weight", {H, moe_lat}, rand_f32(H * moe_lat));
            add_f32_t(p + "ffn_latent_up.weight", {moe_lat, H}, rand_f32(moe_lat * H));
            add_f32_t(p + "ffn_routed_norm.weight", {moe_lat}, std::vector<float>(moe_lat, 1.0f));
            add_f32_t(p + "ffn_up_shexp.weight", {H, moe_ff}, rand_f32(H * moe_ff));
            add_f32_t(p + "ffn_down_shexp.weight", {moe_ff, H}, rand_f32(moe_ff * H));
            auto up_mx = rand_mxfp4(n_exp * moe_ff, moe_lat);
            auto dn_mx = rand_mxfp4(n_exp * moe_lat, moe_ff);
            w.add_tensor(p + "ffn_up_exps.weight", {moe_lat, moe_ff, n_exp}, 39, up_mx.data(), up_mx.size());
            w.add_tensor(p + "ffn_down_exps.weight", {moe_ff, moe_lat, n_exp}, 39, dn_mx.data(), dn_mx.size());
        }
    }

    const std::string gguf_path = "/tmp/test_nemochonk_synth.gguf";
    CHECK(w.write(gguf_path), "wrote synthetic NemoChonk GGUF");

    auto ar_or = si::load_model_archive(gguf_path);
    CHECK(ar_or.is_ok(), "load_model_archive succeeded");
    if (!ar_or) { std::filesystem::remove(gguf_path); return; }
    const auto& cfg = (*ar_or)->config;
    CHECK(cfg.arch == "nemochonk", "parsed arch == nemochonk");
    CHECK(cfg.hc_static && cfg.hc_count == 3, "parsed static 3-stream HC");
    CHECK(cfg.gdn_householder_count == 3 && cfg.gdn_gate_before_norm, "parsed GDP r=3");
    CHECK(cfg.no_rope && cfg.relu_clamp == 16.0f, "parsed no_rope and relu_clamp=16");
    CHECK(cfg.is_gdn_layer(0) && cfg.is_gdn_layer(1) && !cfg.is_gdn_layer(2), "per-layer GDP/MQA schedule");
    CHECK(cfg.layer_has_ffn(0) && !cfg.layer_has_ffn(1) && cfg.layer_has_ffn(2), "per-layer has_ffn schedule");
    CHECK(!cfg.layer_is_moe(0) && !cfg.layer_is_moe(1) && cfg.layer_is_moe(2), "per-layer MoE schedule");

    si::DeviceRegistry reg;
    (void)reg.discover();
    si::Device* cpu_dev = reg.find_device("cpu:0");
    CHECK(cpu_dev != nullptr, "found cpu:0");

    auto plan_cpu = si::PlacementPlanner::plan(cfg, {cpu_dev});
    CHECK(plan_cpu.is_ok(), "CPU PlacementPlan succeeded");
    auto model_cpu = si::TransformerModel::load(**ar_or, *plan_cpu, 64, si::KVDType::F32);
    CHECK(model_cpu.is_ok(), "CPU TransformerModel::load succeeded");

    const std::vector<int32_t> prompt = {1, 5, 12, 7};
    auto logits_prefill = (*model_cpu)->forward(prompt, 0);
    CHECK(logits_prefill.is_ok() && logits_prefill->size() == V, "CPU prefill forward succeeded");
    int32_t next_tok[1] = {23};
    auto logits_decode = (*model_cpu)->forward(next_tok, static_cast<uint32_t>(prompt.size()));
    CHECK(logits_decode.is_ok() && logits_decode->size() == V, "CPU decode forward succeeded");
    bool finite_ok = true;
    for (float x : *logits_decode) { if (!std::isfinite(x)) finite_ok = false; }
    CHECK(finite_ok, "CPU logits all finite");

    // Verify prefill+decode matches token-by-token sequential decode on CPU!
    (*model_cpu)->reset_kv();
    std::vector<float> seq_logits;
    std::vector<int32_t> all_toks = {1, 5, 12, 7, 23};
    for (uint32_t p = 0; p < all_toks.size(); ++p) {
        int32_t one[1] = {all_toks[p]};
        auto r = (*model_cpu)->forward(one, p);
        CHECK(r.is_ok(), "CPU sequential token forward succeeded");
        if (r) seq_logits = std::move(*r);
    }
    float max_seq_diff = 0.0f;
    for (uint32_t i = 0; i < V; ++i) {
        max_seq_diff = std::max(max_seq_diff, std::fabs((*logits_decode)[i] - seq_logits[i]));
    }
    CHECK(max_seq_diff < 1e-4f, "NemoChonk prefill+decode matches sequential decode");
    std::printf("[PASS] NemoChonk CPU E2E prefill vs sequential max_diff=%.2e\n", max_seq_diff);

    // If a CUDA or HIP GPU is present, verify GPU vs CPU parity (including MXFP4 MoE + GDP + NVFP4 KV + Regimes 1/2/3)!
    si::Device* cuda_dev = reg.find_device("cuda:0");
    if (!cuda_dev) cuda_dev = reg.find_device("hip:0");
    if (cuda_dev) {
        auto plan_gpu = si::PlacementPlanner::plan(cfg, {cuda_dev});
        CHECK(plan_gpu.is_ok(), "CUDA PlacementPlan succeeded");
        auto model_gpu = si::TransformerModel::load(**ar_or, *plan_gpu, 64, si::KVDType::F32);
        CHECK(model_gpu.is_ok(), "CUDA TransformerModel::load succeeded");
        if (model_gpu) {
            auto gpu_pref = (*model_gpu)->forward(prompt, 0);
            auto gpu_dec  = (*model_gpu)->forward(next_tok, static_cast<uint32_t>(prompt.size()));
            CHECK(gpu_pref.is_ok() && gpu_dec.is_ok(), "CUDA prefill & decode succeeded");
            if (gpu_dec) {
                float max_gpu_diff = 0.0f;
                for (uint32_t i = 0; i < V; ++i) {
                    max_gpu_diff = std::max(max_gpu_diff, std::fabs((*gpu_dec)[i] - (*logits_decode)[i]));
                }
                CHECK(max_gpu_diff < 2e-2f, "CUDA vs CPU NemoChonk MXFP4 parity");
                std::printf("[PASS] NemoChonk CUDA vs CPU MXFP4 parity max_diff=%.4e\n", max_gpu_diff);
            }
        }

        // Regime 2: Full-RAM + Hot-VRAM (VRAM=3 slots, 100% of remaining experts preloaded in RAM -> 0 NVMe hits!)
        ::setenv("SI_GPU_EXP_CACHE_SLOTS", "3", 1);
        auto model_reg2 = si::TransformerModel::load(**ar_or, *plan_gpu, 64, si::KVDType::F32);
        ::unsetenv("SI_GPU_EXP_CACHE_SLOTS");
        CHECK(model_reg2.is_ok(), "CUDA Regime 2 (Full-RAM + Hot-VRAM) model load succeeded");
        if (model_reg2) {
            auto r2p = (*model_reg2)->forward(prompt, 0);
            auto r2d = (*model_reg2)->forward(next_tok, static_cast<uint32_t>(prompt.size()));
            CHECK(r2p.is_ok() && r2d.is_ok(), "CUDA Regime 2 prefill & decode succeeded");
            if (r2d) {
                float max_r2_diff = 0.0f;
                for (uint32_t i = 0; i < V; ++i) {
                    max_r2_diff = std::max(max_r2_diff, std::fabs((*r2d)[i] - (*logits_decode)[i]));
                }
                const auto& st2 = (*model_reg2)->stats();
                CHECK(max_r2_diff < 2e-2f, "CUDA Regime 2 vs CPU parity");
                CHECK(st2.moe_nvme_cache_hits == 0, "Regime 2 (Full-RAM) has ZERO NVMe hits");
                CHECK(st2.moe_ram_cache_hits > 0 && st2.moe_gpu_cache_hits > 0, "Regime 2 uses both VRAM and RAM");
                std::printf("[PASS] NemoChonk Regime 2 (Full-RAM + Hot-VRAM) CUDA parity max_diff=%.4e "
                            "(VRAM=%llu, RAM=%llu, NVMe=%llu)\n",
                            max_r2_diff,
                            static_cast<unsigned long long>(st2.moe_gpu_cache_hits),
                            static_cast<unsigned long long>(st2.moe_ram_cache_hits),
                            static_cast<unsigned long long>(st2.moe_nvme_cache_hits));
            }
        }

        // Regime 2 Long Prefill (M=280 >= 256): exercises synchronous pipelined preseed_hot_vram(),
        // ascending bias-sort prewarm, stream_mxfp4 PCIe+CPU hybrid prefill, and blocking-sync bg H2D!
        {
            std::vector<int32_t> long_prompt(280);
            for (std::size_t i = 0; i < long_prompt.size(); ++i) {
                long_prompt[i] = static_cast<int32_t>((i * 13u + 5u) % V);
            }
            auto model_gpu_lp = si::TransformerModel::load(**ar_or, *plan_gpu, 320, si::KVDType::F32);
            ::setenv("SI_GPU_EXP_CACHE_SLOTS", "3", 1);
            auto model_r2_lp = si::TransformerModel::load(**ar_or, *plan_gpu, 320, si::KVDType::F32);
            ::unsetenv("SI_GPU_EXP_CACHE_SLOTS");
            CHECK(model_gpu_lp.is_ok() && model_r2_lp.is_ok(), "CUDA Regime 2 long-prefill load succeeded");
            if (model_gpu_lp && model_r2_lp) {
                auto ref_p = (*model_gpu_lp)->forward(long_prompt, 0);
                auto ref_d = (*model_gpu_lp)->forward(next_tok, static_cast<uint32_t>(long_prompt.size()));
                auto r2_p  = (*model_r2_lp)->forward(long_prompt, 0);
                auto r2_d  = (*model_r2_lp)->forward(next_tok, static_cast<uint32_t>(long_prompt.size()));
                CHECK(ref_p.is_ok() && ref_d.is_ok() && r2_p.is_ok() && r2_d.is_ok(),
                      "CUDA Regime 2 long-prefill + preseed_hot_vram + decode succeeded");
                if (ref_d && r2_d) {
                    float max_lp_diff = 0.0f;
                    for (uint32_t i = 0; i < V; ++i) {
                        max_lp_diff = std::max(max_lp_diff, std::fabs((*r2_d)[i] - (*ref_d)[i]));
                    }
                    const auto& st_lp = (*model_r2_lp)->stats();
                    CHECK(max_lp_diff < 2e-2f, "CUDA Regime 2 long-prefill + preseed_hot_vram parity vs all-VRAM");
                    CHECK(st_lp.moe_nvme_cache_hits == 0, "Regime 2 long-prefill has ZERO NVMe hits");
                    std::printf("[PASS] NemoChonk Regime 2 Long-Prefill (M=280) + preseed_hot_vram parity "
                                "max_diff=%.4e (VRAM=%llu, RAM=%llu, promos=%llu)\n",
                                max_lp_diff,
                                static_cast<unsigned long long>(st_lp.moe_gpu_cache_hits),
                                static_cast<unsigned long long>(st_lp.moe_ram_cache_hits),
                                static_cast<unsigned long long>(st_lp.moe_expert_promotions));
                }
            }
        }

        // Regime 3: NVMe + Async RAM & VRAM Caches (3 VRAM slots + 3 RAM slots out of 8 experts)
        ::setenv("SI_GPU_EXP_CACHE_SLOTS", "3", 1);
        ::setenv("SI_RAM_EXP_CACHE_SLOTS", "3", 1);
        auto model_tiered = si::TransformerModel::load(**ar_or, *plan_gpu, 64, si::KVDType::F32);
        ::unsetenv("SI_GPU_EXP_CACHE_SLOTS");
        ::unsetenv("SI_RAM_EXP_CACHE_SLOTS");
        CHECK(model_tiered.is_ok(), "CUDA 3-Tier MXFP4 cache model load succeeded");
        if (model_tiered) {
            auto tp = (*model_tiered)->forward(prompt, 0);
            auto td = (*model_tiered)->forward(next_tok, static_cast<uint32_t>(prompt.size()));
            CHECK(tp.is_ok() && td.is_ok(), "CUDA 3-Tier prefill & decode succeeded");
            if (td) {
                float max_tier_diff = 0.0f;
                for (uint32_t i = 0; i < V; ++i) {
                    max_tier_diff = std::max(max_tier_diff, std::fabs((*td)[i] - (*logits_decode)[i]));
                }
                CHECK(max_tier_diff < 2e-2f, "CUDA 3-Tier (VRAM->RAM->NVMe) vs CPU MXFP4 parity");
                // Run several more decode steps to verify promotions, hits, and VRAM->RAM demotions remain finite & exact!
                for (uint32_t step = 0; step < 6; ++step) {
                    int32_t tok_s[1] = {static_cast<int32_t>((step * 17 + 3) % V)};
                    auto r = (*model_tiered)->forward(tok_s, static_cast<uint32_t>(prompt.size() + 1 + step));
                    CHECK(r.is_ok(), "CUDA 3-Tier multi-step decode succeeded");
                }
                const auto& st = (*model_tiered)->stats();
                CHECK(st.moe_gpu_cache_hits > 0, "3-Tier cache recorded Tier 1 VRAM hits");
                CHECK(st.moe_expert_promotions > 0, "3-Tier cache recorded VRAM promotions");
                std::printf("[PASS] NemoChonk 3-Tier (VRAM->RAM->NVMe) CUDA parity max_diff=%.4e "
                            "(VRAM=%llu, RAM=%llu, NVMe=%llu, vram_promos=%llu)\n",
                            max_tier_diff,
                            static_cast<unsigned long long>(st.moe_gpu_cache_hits),
                            static_cast<unsigned long long>(st.moe_ram_cache_hits),
                            static_cast<unsigned long long>(st.moe_nvme_cache_hits),
                            static_cast<unsigned long long>(st.moe_expert_promotions));
            }
        }
    }

    std::filesystem::remove(gguf_path);
}

void test_nemochonk_chat_template_slot2() {
    const std::vector<si::ChatMessage> msgs = {
        {"user", "What is the codename?"}
    };
    const auto with_gen = si::ChatTemplateRenderer::render("", "nemochonk", msgs, true, "", "</s>");
    const auto no_gen   = si::ChatTemplateRenderer::render("", "nemochonk", msgs, false, "", "</s>");
    CHECK(with_gen.prompt == "[INST]What is the codename?[/INST]",
          "nemochonk with_gen wraps user in [INST]...[/INST] without duplicate BOS");
    CHECK(no_gen.prompt == "[INST]What is the codename?",
          "nemochonk no_gen defers [/INST] so out-of-prompt Slot 2 lands before [/INST]");
    const std::string suffix = with_gen.prompt.substr(no_gen.prompt.size());
    CHECK(suffix == "[/INST]", "nemochonk generation suffix is [/INST]");
    bool has_eos = false, has_inst = false;
    for (const auto& s : with_gen.stop_sequences) {
        if (s == "</s>") has_eos = true;
        if (s == "[INST]") has_inst = true;
    }
    CHECK(has_eos && has_inst, "nemochonk stop sequences include both </s> and [INST]");

    // Verify Tekken/Mistral bracket special tokens ([SYSTEM_PROMPT], [INST], [/INST], [THINK])
    // encode to their exact single special token IDs instead of literal BPE character splits!
    si::TokenizerSpec spec;
    spec.model_type = "bpe";
    spec.bos_id = 1;
    spec.eos_id = 2;
    spec.vocab = {"<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "h", "i", "hi"};
    spec.merges = {"h i"};
    si::Tokenizer tok(spec);
    const auto ids = tok.encode("[SYSTEM_PROMPT]hi[/SYSTEM_PROMPT][INST]hi[/INST]", true);
    const std::vector<int32_t> expected = {1, 5, 9, 6, 3, 9, 4};
    CHECK(ids == expected, "Tekken bracket special tokens encode as single special token IDs");

    // Verify complex Mistral Tekken v15 Jinja template containing dict literals inside lists
    // (`messages + [{'role': '__end__'}]`), macros, and `namespace(...)` terminates immediately
    // and falls back cleanly to the native nemochonk preset without hanging.
    const std::string v15_jinja =
        "{%- macro render_content(c) -%}{{- c -}}{%- endmacro -%}"
        "{%- set ns = namespace(role=none) -%}"
        "{%- for message in messages + [{'role': '__end__'}] -%}"
        "{%- if message['role'] == 'user' -%}[INST]{{- render_content(message['content']) -}}[/INST]{%- endif -%}"
        "{%- endfor -%}";
    const auto v15_res = si::ChatTemplateRenderer::render(v15_jinja, "nemochonk", msgs, true, "<s>", "</s>");
    CHECK(v15_res.prompt == "<s>[INST]What is the codename?[/INST]",
          "Mistral v15 Jinja with dict-in-list and macros renders cleanly without hanging");

    std::printf("[PASS] NemoChonk chat template Slot-2 split, stop sequences & Tekken special tokens\n");
}

void test_gdp_r3_multichunk_parity() {
    constexpr uint32_t seq_len = 48u;
    constexpr uint32_t R = 3u;
    constexpr uint32_t nkh = 2u, nvh = 4u, hk = 16u, hv = 16u;
    const uint32_t q_dim = nkh * hk;
    const uint32_t v_dim = nvh * hv;
    const uint32_t conv_dim = (1u + R) * q_dim + R * v_dim;

    std::mt19937 rng(20261225u);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<float> qkv(seq_len * conv_dim), z_gate(seq_len * v_dim);
    std::vector<float> beta(seq_len * R * nvh), alpha(seq_len * nvh);
    std::vector<float> conv_w(conv_dim * 4u), a_log(nvh, -1.5f), dt_bias(nvh, 0.1f), norm_w(v_dim, 1.0f);
    for (float& x : qkv) x = dist(rng);
    for (float& x : z_gate) x = dist(rng);
    for (float& x : beta) x = dist(rng);
    for (float& x : alpha) x = dist(rng);
    for (float& x : conv_w) x = dist(rng);

    si::GdnLayerState st_seq, st_chk;
    st_seq.init(conv_dim, 4u, nkh, nvh, hk, hv);
    st_chk.init(conv_dim, 4u, nkh, nvh, hk, hv);

    si::GdnStepInputs in{};
    in.seq_len = seq_len;
    in.qkv = qkv.data();
    in.conv_weight = conv_w.data();
    in.alpha = alpha.data();
    in.a_log = a_log.data();
    in.dt_bias = dt_bias.data();
    in.beta_in = beta.data();
    in.z_gate = z_gate.data();
    in.norm_weight = norm_w.data();
    in.norm_eps = 1e-6f;
    in.a_is_neg_exp = false;
    in.sigmoid_gate = false;
    in.tiled_v_heads = false;
    in.householder_count = R;
    in.decay_min = -10.0f;
    in.gate_before_norm = true;

    si::GdnLayerState st_1tok;
    st_1tok.init(conv_dim, 4u, nkh, nvh, hk, hv);
    std::vector<float> out_seq(seq_len * v_dim), out_chk(seq_len * v_dim), out_1tok(seq_len * v_dim);
    si::gdn_step_sequential_f32(st_seq, in, out_seq.data());
    si::gdn_prefill_chunked_f32(st_chk, in, out_chk.data(), 16u);
    for (uint32_t t = 0u; t < seq_len; ++t) {
        si::GdnStepInputs in1 = in;
        in1.seq_len = 1u;
        in1.qkv = qkv.data() + static_cast<std::size_t>(t) * conv_dim;
        in1.alpha = alpha.data() + static_cast<std::size_t>(t) * nvh;
        in1.beta_in = beta.data() + static_cast<std::size_t>(t) * R * nvh;
        in1.z_gate = z_gate.data() + static_cast<std::size_t>(t) * v_dim;
        si::gdn_step_f32(st_1tok, in1, out_1tok.data() + static_cast<std::size_t>(t) * v_dim);
    }
    float step1_diff = 0.0f;
    for (std::size_t i = 0; i < out_seq.size(); ++i) {
        step1_diff = std::max(step1_diff, std::fabs(out_seq[i] - out_1tok[i]));
    }
    CHECK(step1_diff < 1e-5f, "GDP R=3 48-tok batch vs 48x 1-tok decode parity");

    float max_diff = 0.0f;
    for (std::size_t i = 0; i < out_seq.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(out_seq[i] - out_chk[i]));
    }
    CHECK(max_diff < 1e-4f, "GDP R=3 multi-chunk vs sequential output parity");

    float state_diff = 0.0f;
    for (std::size_t i = 0; i < st_seq.ssm_state.size(); ++i) {
        state_diff = std::max(state_diff, std::fabs(st_seq.ssm_state[i] - st_chk.ssm_state[i]));
    }
    CHECK(state_diff < 1e-4f, "GDP R=3 multi-chunk vs sequential state parity");
    std::printf("[PASS] NemoChonk GDP R=3 multi-chunk parity (out=%.2e, state=%.2e)\n", max_diff, state_diff);
}

} // namespace

void test_exact_speculative_rejection_sampling() {
    // Verify Sampler::verify_speculative_token preserves the EXACT target marginal distribution
    // p(x) regardless of whether the delta draft token has high probability, low probability,
    // or zero probability (outside top_k/top_p).
    const std::vector<float> logits = {2.0f, 1.5f, 0.8f, -0.5f, -5.0f};
    si::SamplerConfig sc;
    sc.temperature = 0.8f;
    sc.top_k = 4;
    sc.top_p = 0.95f;
    sc.min_p = 0.0f;
    sc.seed = 12345;

    constexpr int kTrials = 40000;
    std::vector<int> ref_cnt(logits.size(), 0);
    {
        si::Sampler s(sc);
        for (int i = 0; i < kTrials; ++i) ++ref_cnt[s.sample(logits)];
    }
    for (int32_t draft_tok : {0, 2, 4}) {
        std::vector<int> spec_cnt(logits.size(), 0);
        si::Sampler s(sc);
        for (int i = 0; i < kTrials; ++i) {
            auto [acc, tok] = s.verify_speculative_token(logits, draft_tok);
            if (acc) CHECK(tok == draft_tok, "accepted speculative token must match draft_tok");
            else CHECK(tok != draft_tok || ref_cnt[draft_tok] == kTrials, "rejected token must differ from draft");
            ++spec_cnt[tok];
        }
        for (std::size_t c = 0; c < logits.size(); ++c) {
            const double p_ref = static_cast<double>(ref_cnt[c]) / kTrials;
            const double p_spec = static_cast<double>(spec_cnt[c]) / kTrials;
            CHECK(std::fabs(p_ref - p_spec) < 0.015,
                  "speculative rejection sampling marginal matches exact target distribution");
        }
    }
    // Greedy mode (temperature == 0) must accept iff draft_tok == argmax.
    {
        si::SamplerConfig gc;
        gc.temperature = 0.0f;
        si::Sampler gs(gc);
        auto [a0, t0] = gs.verify_speculative_token(logits, 0);
        auto [a1, t1] = gs.verify_speculative_token(logits, 1);
        CHECK(a0 && t0 == 0, "greedy speculative verify accepts argmax");
        CHECK(!a1 && t1 == 0, "greedy speculative verify rejects non-argmax and returns argmax");
    }
    std::printf("[PASS] Exact lossless speculative rejection sampling distribution & greedy parity\n");
}


static void test_thread_pool_active_spin_dekker() {
    si::ThreadPool pool(8);
    constexpr std::size_t kN = 1024;
    for (int iter = 0; iter < 500; ++iter) {
        if (iter % 25 == 0) pool.set_active_spin((iter / 25) % 2 == 0);
        std::atomic<std::size_t> sum{0};
        if (iter % 2 == 0) {
            pool.parallel_for_static(kN, [&](std::size_t b, std::size_t e) {
                std::size_t local = 0;
                for (std::size_t i = b; i < e; ++i) local += i;
                sum.fetch_add(local, std::memory_order_relaxed);
            });
        } else {
            pool.parallel_for(kN, [&](std::size_t b, std::size_t e) {
                std::size_t local = 0;
                for (std::size_t i = b; i < e; ++i) local += i;
                sum.fetch_add(local, std::memory_order_relaxed);
            });
        }
        CHECK(sum.load(std::memory_order_relaxed) == (kN * (kN - 1)) / 2,
              "ThreadPool Dekker spin/sleep transition must compute exact sum without lost wakeups");
    }
    // Verify guided work-stealing exact-once coverage across boundary sizes & thread caps,
    // and confirm tail chunks shrink down to 1 item (preventing hybrid P+E straggler stalls).
    for (const std::size_t n : {std::size_t(0), std::size_t(1), std::size_t(2), std::size_t(7),
                                std::size_t(13), std::size_t(64), std::size_t(513), std::size_t(3072)}) {
        for (const uint32_t cap : {0u, 1u, 3u, 8u}) {
            std::vector<std::atomic<uint32_t>> hits(n);
            for (auto& h : hits) h.store(0u, std::memory_order_relaxed);
            std::atomic<std::size_t> min_chunk{n + 1u};
            std::atomic<std::size_t> max_chunk{0u};
            pool.parallel_for_capped(n, cap, [&](std::size_t b, std::size_t e) {
                CHECK(b < e && e <= n, "ThreadPool guided chunk bounds valid");
                const std::size_t len = e - b;
                std::size_t prev_min = min_chunk.load(std::memory_order_relaxed);
                while (len < prev_min && !min_chunk.compare_exchange_weak(prev_min, len, std::memory_order_relaxed)) {}
                std::size_t prev_max = max_chunk.load(std::memory_order_relaxed);
                while (len > prev_max && !max_chunk.compare_exchange_weak(prev_max, len, std::memory_order_relaxed)) {}
                for (std::size_t i = b; i < e; ++i) hits[i].fetch_add(1u, std::memory_order_relaxed);
            });
            for (std::size_t i = 0; i < n; ++i) {
                CHECK(hits[i].load(std::memory_order_relaxed) == 1u,
                      "ThreadPool guided work-stealing visits every item exactly once");
            }
            if (n == 3072u && cap == 0u) {
                CHECK(min_chunk.load(std::memory_order_relaxed) == 1u &&
                      max_chunk.load(std::memory_order_relaxed) > 16u,
                      "ThreadPool guided chunks start large for locality and taper to 1 at the tail");
            }
        }
    }
    pool.set_active_spin(false);
    std::printf("[PASS] ThreadPool Dekker active-spin, guided stealing & zero-lost-wakeup stress test\n");
}


static void test_filtered_candidate_sampler_exact_parity() {
    // Verify two-shard GPU logit-filter math matches full-vocab Sampler bit-for-bit across
    // min_p > 0, min_p == 0 + top_k > 0, and top_p < 1.0.
    std::vector<float> logits(2048, -25.0f);
    logits[17]   = 12.4f;
    logits[102]  = 11.9f;
    logits[500]  = 11.1f;
    logits[1024] = 12.1f; // shard 1
    logits[1555] = 10.7f; // shard 1
    logits[1999] = 9.5f;  // shard 1

    const std::vector<si::SamplerConfig> cfgs = {
        si::SamplerConfig{0.7f, 40u, 0.95f, 0.05f, 777u},
        si::SamplerConfig{0.8f, 4u,  0.90f, 0.0f,  888u},
        si::SamplerConfig{1.0f, 0u,  0.95f, 0.02f, 999u},
    };
    for (const auto& sc : cfgs) {
        si::Sampler s_full(sc), s_cand(sc);
        const float inv_t = 1.0f / sc.temperature;
        const float tail_delta = 16.5f * sc.temperature;
        const float keep_delta = (sc.min_p > 0.0f)
                                     ? std::min(tail_delta, -sc.temperature * std::log(sc.min_p) + 1e-3f)
                                     : std::min(tail_delta, 8.0f * sc.temperature);

        // Simulate 2 independent TP shards extracting (max_r, sum_exp_r, survivors_r)
        float max_r[2] = {-3.4e38f, -3.4e38f};
        float sum_r[2] = {0.0f, 0.0f};
        std::vector<std::pair<int32_t, float>> merged;
        for (int r = 0; r < 2; ++r) {
            const std::size_t lo = r * 1024u, hi = lo + 1024u;
            for (std::size_t i = lo; i < hi; ++i) max_r[r] = std::max(max_r[r], logits[i]);
            for (std::size_t i = lo; i < hi; ++i) {
                if (logits[i] >= max_r[r] - tail_delta) sum_r[r] += std::exp((logits[i] - max_r[r]) * inv_t);
                if (logits[i] >= max_r[r] - keep_delta) merged.emplace_back(static_cast<int32_t>(i), logits[i]);
            }
        }
        const float gmax = std::max(max_r[0], max_r[1]);
        const float z_sum = sum_r[0] * std::exp((max_r[0] - gmax) * inv_t) +
                            sum_r[1] * std::exp((max_r[1] - gmax) * inv_t);

        for (int i = 0; i < 200; ++i) {
            const int32_t t_full = s_full.sample(logits);
            const int32_t t_cand = s_cand.sample_from_candidates(merged, gmax, z_sum);
            CHECK(t_full == t_cand, "sample_from_candidates must match full-vocab sample bit-for-bit");
        }
        for (int32_t draft_tok : {17, 1024, 500, 1999}) {
            for (int i = 0; i < 100; ++i) {
                const auto r_full = s_full.verify_speculative_token(logits, draft_tok);
                const auto r_cand = s_cand.verify_speculative_from_candidates(merged, gmax, z_sum, draft_tok);
                CHECK(r_full == r_cand, "verify_speculative_from_candidates must match full-vocab bit-for-bit");
            }
        }
    }
    std::printf("[PASS] Filtered-candidate two-shard GPU sampler exact bit-for-bit parity\n");
}

static void test_mxfp4_q8_1_x4_transpose_lut_parity() {
    using namespace si;
    // Regression test for Wave 13 AVX2 4x4 transpose-add + 1KB E8M0 LUT in vec_dot_mxfp4_q8_1_x4/sparse_x4.
    constexpr uint32_t kBlocks = 64u;
    constexpr uint32_t K = kBlocks * 32u;
    std::vector<float> act(K);
    std::vector<BlockQ8_1> q8(kBlocks);
    std::mt19937 rng(20261225u);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
    for (uint32_t i = 0; i < K; ++i) act[i] = dist(rng);
    // Zero out a few blocks to exercise sparse skipping too.
    for (uint32_t i = 3 * 32u; i < 4 * 32u; ++i) act[i] = 0.0f;
    for (uint32_t i = 19 * 32u; i < 20 * 32u; ++i) act[i] = 0.0f;
    quantize_row_q8_1(act.data(), q8.data(), K);

    std::vector<BlockMXFP4> rows[4];
    for (int r = 0; r < 4; ++r) {
        rows[r].resize(kBlocks);
        for (uint32_t b = 0; b < kBlocks; ++b) {
            // Cover subnormal e=0,1 and normal e in [115..135]
            rows[r][b].e = (b < 2u) ? static_cast<uint8_t>(b) : static_cast<uint8_t>(118u + ((b * 7u + r * 3u) % 18u));
            for (int j = 0; j < 16; ++j) {
                const uint8_t lo = static_cast<uint8_t>((b + j + r * 5u) & 0x0Fu);
                const uint8_t hi = static_cast<uint8_t>((b * 3u + j * 5u + r) & 0x0Fu);
                rows[r][b].qs[j] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }

    float out_x4[4] = {};
    vec_dot_mxfp4_q8_1_x4(q8.data(), rows[0].data(), rows[1].data(), rows[2].data(), rows[3].data(), K, out_x4);
    for (int r = 0; r < 4; ++r) {
        const float ref = vec_dot_mxfp4_q8_1(q8.data(), rows[r].data(), K);
        CHECK(std::fabs(out_x4[r] - ref) <= 1e-4f * std::max(1.0f, std::fabs(ref)),
              "vec_dot_mxfp4_q8_1_x4 must match scalar vec_dot_mxfp4_q8_1");
    }

    std::vector<uint16_t> active;
    for (uint32_t b = 0; b < kBlocks; ++b) {
        if (q8[b].d != 0.0f) active.push_back(static_cast<uint16_t>(b));
    }
    float out_sp[4] = {};
    vec_dot_mxfp4_q8_1_sparse_x4(q8.data(), active.data(), static_cast<uint32_t>(active.size()),
                                 rows[0].data(), rows[1].data(), rows[2].data(), rows[3].data(), out_sp);
    for (int r = 0; r < 4; ++r) {
        CHECK(std::fabs(out_sp[r] - out_x4[r]) <= 1e-5f * std::max(1.0f, std::fabs(out_x4[r])),
              "vec_dot_mxfp4_q8_1_sparse_x4 must match dense x4 exactly");
    }

    // Regression test for unified 4x4 Q8_1 x MXFP4 kernel (AVX-512-VNNI / AVX-VNNI / AVX2, m=1..4 + sparse zero blocks)
    std::vector<std::vector<BlockQ8_1>> q8_batch(4, std::vector<BlockQ8_1>(kBlocks));
    for (uint32_t m = 0; m < 4u; ++m) {
        std::vector<float> a_m(K, 0.0f);
        for (uint32_t b = 0; b < kBlocks; ++b) {
            if (b == 5u || (m > 0u && ((b + m) % 5u == 0u))) continue; // jointly-zero & partially-zero blocks
            for (uint32_t j = 0; j < 32u; ++j) a_m[b * 32u + j] = dist(rng);
        }
        quantize_row_q8_1(a_m.data(), q8_batch[m].data(), K);
    }
    const BlockQ8_1* a_ptrs[4] = {q8_batch[0].data(), q8_batch[1].data(), q8_batch[2].data(), q8_batch[3].data()};
    for (uint32_t mc : {1u, 2u, 3u, 4u}) {
        float out44[4][4] = {};
        vec_dot_mxfp4_q8_1_4x4(a_ptrs, mc, rows[0].data(), rows[1].data(), rows[2].data(), rows[3].data(), K, out44);
        for (uint32_t m = 0; m < mc; ++m) {
            float ref4[4] = {};
            vec_dot_mxfp4_q8_1_x4(a_ptrs[m], rows[0].data(), rows[1].data(), rows[2].data(), rows[3].data(), K, ref4);
            for (int r = 0; r < 4; ++r) {
                CHECK(std::fabs(out44[m][r] - ref4[r]) <= 1e-4f * std::max(1.0f, std::fabs(ref4[r])),
                      "vec_dot_mxfp4_q8_1_4x4 must match vec_dot_mxfp4_q8_1_x4");
            }
        }
    }
    // Also verify NemoChonk-95B exact shapes: dense lat_dim=768 (24 blks) and sparse ff_dim=4096 (128 blks, idx+8 prefetch).
    for (uint32_t shape_blks : {24u, 128u}) {
        const uint32_t sK = shape_blks * 32u;
        std::vector<float> s_act(sK, 0.0f);
        std::vector<BlockQ8_1> s_q8(shape_blks);
        for (uint32_t b = 0; b < shape_blks; ++b) {
            // Keep ~55% of blocks active for 128-blk sparse test to exercise idx+8 lookahead prefetch & tail.
            if (shape_blks == 128u && ((b * 13u + 5u) % 10u) < 4u) continue;
            for (uint32_t j = 0; j < 32u; ++j) s_act[b * 32u + j] = dist(rng);
        }
        quantize_row_q8_1(s_act.data(), s_q8.data(), sK);
        std::vector<BlockMXFP4> s_rows[4];
        for (int r = 0; r < 4; ++r) {
            s_rows[r].resize(shape_blks);
            for (uint32_t b = 0; b < shape_blks; ++b) {
                s_rows[r][b].e = static_cast<uint8_t>(120u + ((b * 5u + r * 7u) % 15u));
                for (int j = 0; j < 16; ++j) {
                    s_rows[r][b].qs[j] = static_cast<uint8_t>(((b + j + r) & 0x0Fu) | (((b * 3u + j + r) & 0x0Fu) << 4));
                }
            }
        }
        float d4[4] = {};
        vec_dot_mxfp4_q8_1_x4(s_q8.data(), s_rows[0].data(), s_rows[1].data(), s_rows[2].data(), s_rows[3].data(), sK, d4);
        std::vector<uint16_t> s_active;
        for (uint32_t b = 0; b < shape_blks; ++b) {
            if (s_q8[b].d != 0.0f) s_active.push_back(static_cast<uint16_t>(b));
        }
        float sp4[4] = {};
        vec_dot_mxfp4_q8_1_sparse_x4(s_q8.data(), s_active.data(), static_cast<uint32_t>(s_active.size()),
                                     s_rows[0].data(), s_rows[1].data(), s_rows[2].data(), s_rows[3].data(), sp4);
        for (int r = 0; r < 4; ++r) {
            const float ref = vec_dot_mxfp4_q8_1(s_q8.data(), s_rows[r].data(), sK);
            CHECK(std::fabs(d4[r] - ref) <= 1e-4f * std::max(1.0f, std::fabs(ref)),
                  "NemoChonk MXFP4 dense x4 parity failed");
            CHECK(std::fabs(sp4[r] - d4[r]) <= 1e-5f * std::max(1.0f, std::fabs(d4[r])),
                  "NemoChonk MXFP4 sparse x4 parity failed");
        }
    }
    // Regression test for AVX2/AVX-512 quantize_row_q8_1 (all-zero block, edge scales, exact qs/sum_q0/sum_q1/s)
    {
        constexpr uint32_t kQ = 128u; // 4 blocks: blk 0 normal, blk 1 all-zero, blk 2 large/neg, blk 3 mixed
        std::vector<float> src(kQ, 0.0f);
        for (uint32_t j = 0u; j < 32u; ++j) src[j] = (static_cast<float>(j) - 15.5f) * 0.13f;
        // blk 1 stays 0.0f
        for (uint32_t j = 0u; j < 32u; ++j) src[64u + j] = (j % 2u == 0u ? 1.0f : -1.0f) * (10.0f + static_cast<float>(j));
        for (uint32_t j = 0u; j < 32u; ++j) src[96u + j] = dist(rng);
        std::vector<BlockQ8_1> got(4);
        std::memset(got.data(), 0x5A, got.size() * sizeof(BlockQ8_1));
        quantize_row_q8_1(src.data(), got.data(), kQ);
        // Block 1 must be exact zero
        CHECK(got[1].d == 0.0f && got[1].s == 0.0f && got[1].sum_q0 == 0 && got[1].sum_q1 == 0,
              "quantize_row_q8_1 zero block must clear d/s/sum_q");
        for (int j = 0; j < 32; ++j) CHECK(got[1].qs[j] == 0, "quantize_row_q8_1 zero block qs must be 0");
        for (uint32_t b = 0u; b < 4u; ++b) {
            if (b == 1u) continue;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[b * 32u + j]));
            const float ref_d = amax / 127.0f;
            CHECK(std::fabs(got[b].d - ref_d) <= 1e-6f * std::max(1.0f, ref_d), "quantize_row_q8_1 d mismatch");
            int32_t s0 = 0, s1 = 0;
            for (int j = 0; j < 16; ++j) {
                const float ref_v = got[b].d * static_cast<float>(got[b].qs[j]);
                CHECK(std::fabs(ref_v - src[b * 32u + j]) <= got[b].d * 0.6f + 1e-5f, "quantize_row_q8_1 q0 value error");
                s0 += got[b].qs[j];
            }
            for (int j = 16; j < 32; ++j) {
                const float ref_v = got[b].d * static_cast<float>(got[b].qs[j]);
                CHECK(std::fabs(ref_v - src[b * 32u + j]) <= got[b].d * 0.6f + 1e-5f, "quantize_row_q8_1 q1 value error");
                s1 += got[b].qs[j];
            }
            CHECK(got[b].sum_q0 == s0 && got[b].sum_q1 == s1, "quantize_row_q8_1 sum_q0/sum_q1 must match qs");
            CHECK(std::fabs(got[b].s - got[b].d * static_cast<float>(s0 + s1)) <= 1e-4f * std::max(1.0f, std::fabs(got[b].s)),
                  "quantize_row_q8_1 s mismatch");
        }
    }
    std::printf("[PASS] MXFP4 Q8_1 x4/sparse_x4 AVX2/AVX-VNNI transpose-add + NemoChonk 768/4096 parity\n");
}

static void test_pack_mxfp4_split_layout() {
    using namespace si;
    constexpr uint32_t N = 6u;
    constexpr uint32_t total_K = 128u;
    constexpr uint32_t slice_K = 64u;
    constexpr uint32_t col_blk_start = 2u; // slice columns [64..127]
    const std::size_t src_rb = dtype_nbytes(DType::MXFP4, total_K);
    std::vector<uint8_t> src(N * src_rb);
    for (std::size_t i = 0; i < src.size(); ++i) {
        src[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
    }
    const std::size_t dst_bytes = N * dtype_nbytes(DType::MXFP4, slice_K);
    std::vector<uint8_t> dst(dst_bytes, 0u);
    pack_mxfp4_split(src.data(), N, slice_K, src_rb, col_blk_start, dst.data());

    const uint32_t nb = slice_K >> 5u;
    const std::size_t nib_rb = slice_K >> 1u;
    const uint8_t* dst_nib = dst.data();
    const uint8_t* dst_sc  = dst.data() + N * nib_rb;
    for (uint32_t r = 0; r < N; ++r) {
        const uint8_t* srow = src.data() + r * src_rb + col_blk_start * 17u;
        for (uint32_t b = 0; b < nb; ++b) {
            CHECK(dst_sc[r * nb + b] == srow[b * 17u], "split_mxfp4 scale byte mismatch");
            for (uint32_t j = 0; j < 16u; ++j) {
                CHECK(dst_nib[r * nib_rb + b * 16u + j] == srow[b * 17u + 1u + j],
                      "split_mxfp4 nibble byte mismatch");
            }
        }
    }
    std::printf("[PASS] Shared pack_mxfp4_split [nibbles|scales] layout & col-slice parity\n");
}


static void test_gdp_r3_gpu_vtile_parity() {
    si::DeviceRegistry reg;
    (void)reg.discover();
    si::Device* gpu = reg.find_device("hip:0");
    if (!gpu) gpu = reg.find_device("cuda:0");
    if (!gpu) {
        std::printf("[SKIP] GDP R=3 GPU vtile parity (no HIP/CUDA device)\n");
        return;
    }
    constexpr uint32_t seq_len = 19u;
    constexpr uint32_t R = 3u;
    constexpr uint32_t nkh = 2u, nvh = 4u, hk = 128u, hv = 64u;
    const uint32_t q_dim = nkh * hk;
    const uint32_t v_dim = nvh * hv;
    const uint32_t conv_dim = (1u + R) * q_dim + R * v_dim;

    std::mt19937 rng(20261226u);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    std::vector<float> qkv(seq_len * conv_dim), z_gate(seq_len * v_dim);
    std::vector<float> beta(seq_len * R * nvh), alpha(seq_len * nvh);
    std::vector<float> conv_w(conv_dim * 4u), a_log(nvh, -1.2f), dt_bias(nvh, 0.05f), norm_w(v_dim, 1.0f);
    for (float& x : qkv) x = dist(rng);
    for (float& x : z_gate) x = dist(rng);
    for (float& x : beta) x = dist(rng);
    for (float& x : alpha) x = dist(rng);
    for (float& x : conv_w) x = dist(rng);

    si::GdnLayerState st_cpu;
    st_cpu.init(conv_dim, 4u, nkh, nvh, hk, hv);
    si::GdnStepInputs in{};
    in.seq_len = seq_len;
    in.qkv = qkv.data();
    in.conv_weight = conv_w.data();
    in.alpha = alpha.data();
    in.a_log = a_log.data();
    in.dt_bias = dt_bias.data();
    in.beta_in = beta.data();
    in.z_gate = z_gate.data();
    in.norm_weight = norm_w.data();
    in.norm_eps = 1e-6f;
    in.a_is_neg_exp = false;
    in.sigmoid_gate = false;
    in.tiled_v_heads = false;
    in.householder_count = R;
    in.decay_min = -10.0f;
    in.gate_before_norm = true;
    std::vector<float> out_cpu(seq_len * v_dim);
    si::gdn_step_sequential_f32(st_cpu, in, out_cpu.data());

    auto& stream = gpu->default_stream();
    auto upload = [&](const std::vector<float>& v) {
        auto b = gpu->allocate(v.size() * sizeof(float), si::MemDomain::DeviceLocal);
        CHECK(b.is_ok(), "GPU allocate succeeded");
        CHECK(gpu->copy_to_device(**b, 0, v.data(), v.size() * sizeof(float)).is_ok(), "GPU H2D succeeded");
        return std::move(*b);
    };
    auto d_qkv   = upload(qkv);
    auto d_z     = upload(z_gate);
    auto d_ba    = upload(beta);
    auto d_alpha = upload(alpha);
    auto d_cw    = upload(conv_w);
    auto d_alog  = upload(a_log);
    auto d_dtb   = upload(dt_bias);
    auto d_nw    = upload(norm_w);
    std::vector<float> zeros_conv(conv_dim * 3u, 0.0f);
    std::vector<float> zeros_ssm(static_cast<std::size_t>(nvh) * hv * hk, 0.0f);
    auto d_cs = upload(zeros_conv);
    auto d_ss = upload(zeros_ssm);
    auto d_out = gpu->allocate(out_cpu.size() * sizeof(float), si::MemDomain::DeviceLocal);
    CHECK(d_out.is_ok(), "GPU out allocate succeeded");

    si::GdnGpuParams gp{};
    gp.seq_len = seq_len;
    gp.conv_dim = conv_dim;
    gp.conv_kernel = 4u;
    gp.n_k_heads = nkh;
    gp.n_v_heads = nvh;
    gp.head_k_dim = hk;
    gp.head_v_dim = hv;
    gp.qkvz_stride = conv_dim;
    gp.ba_stride = R * nvh;
    gp.norm_eps = 1e-6f;
    gp.a_is_neg_exp = false;
    gp.sigmoid_gate = false;
    gp.tiled_v_heads = false;
    gp.householder_count = R;
    gp.decay_min = -10.0f;
    gp.gate_before_norm = true;

    CHECK(gpu->op_gdn_step(stream, *d_qkv, d_z.get(), *d_ba, d_alpha.get(), *d_cw,
                           d_alog.get(), d_dtb.get(), d_nw.get(), *d_cs, *d_ss, **d_out, gp).is_ok(),
          "GPU op_gdn_step R=3 (hk=128, hv=64) succeeded");
    std::vector<float> out_gpu(out_cpu.size()), ssm_gpu(zeros_ssm.size());
    CHECK(stream.synchronize().is_ok(), "GPU sync");
    CHECK(gpu->copy_from_device(out_gpu.data(), **d_out, 0, out_gpu.size() * sizeof(float)).is_ok(), "GPU D2H out");
    CHECK(gpu->copy_from_device(ssm_gpu.data(), *d_ss, 0, ssm_gpu.size() * sizeof(float)).is_ok(), "GPU D2H ssm");

    float max_out = 0.0f, max_ssm = 0.0f;
    for (std::size_t i = 0; i < out_cpu.size(); ++i) {
        CHECK(std::isfinite(out_gpu[i]), "GPU GDP R=3 output finite");
        max_out = std::max(max_out, std::fabs(out_gpu[i] - out_cpu[i]));
    }
    for (std::size_t i = 0; i < ssm_gpu.size(); ++i) {
        CHECK(std::isfinite(ssm_gpu[i]), "GPU GDP R=3 ssm state finite");
        max_ssm = std::max(max_ssm, std::fabs(ssm_gpu[i] - st_cpu.ssm_state[i]));
    }
    CHECK(max_out < 1e-4f, "GPU GDP R=3 vtile (hk=128, hv=64) output matches CPU");
    CHECK(max_ssm < 1e-4f, "GPU GDP R=3 vtile (hk=128, hv=64) state matches CPU");
    std::printf("[PASS] GPU (%s) GDP R=3 vtile (hk=128, hv=64, T=%u) parity (out=%.2e, state=%.2e)\n",
                gpu->info().id.c_str(), seq_len, max_out, max_ssm);
}

void test_mxfp4_gpu_gemm_and_fused_gu_parity() {
    si::DeviceRegistry reg;
    (void)reg.discover();
    si::Device* hip = reg.find_device("hip:0");
    if (!hip) {
        std::printf("[SKIP] No hip:0 device for MXFP4 GEMV / FusedGU parity test\n");
        return;
    }
    auto& stream = hip->default_stream();
    std::mt19937 rng(0x5A17C0DEu);
    std::uniform_real_distribution<float> dist(-0.45f, 0.45f);

    auto quant_mxfp4_mat = [&](uint32_t N, uint32_t K, std::vector<float>& deq_ref) {
        const std::size_t rb = si::dtype_nbytes(si::DType::MXFP4, K);
        std::vector<uint8_t> raw(static_cast<std::size_t>(N) * rb);
        deq_ref.resize(static_cast<std::size_t>(N) * K);
        std::uniform_int_distribution<int> exp_dist(121, 129);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        const uint32_t nb = K >> 5u;
        for (uint32_t n = 0; n < N; ++n) {
            auto* blks = reinterpret_cast<si::BlockMXFP4*>(raw.data() + static_cast<std::size_t>(n) * rb);
            for (uint32_t b = 0; b < nb; ++b) {
                blks[b].e = static_cast<uint8_t>(exp_dist(rng));
                for (int j = 0; j < 16; ++j) blks[b].qs[j] = static_cast<uint8_t>(byte_dist(rng));
            }
            CHECK(si::dequantize_row(si::DType::MXFP4, blks,
                                     deq_ref.data() + static_cast<std::size_t>(n) * K, K),
                  "dequantize MXFP4 row");
        }
        return raw;
    };

    // 1. Verify M={1, 2, 4, 6, 16} across N=512 (1row) and N=2048 (2row), plus ldc & beta
    const uint32_t K = 1024;
    for (uint32_t N : {512u, 2048u}) {
        std::vector<float> w_ref;
        auto w_raw = quant_mxfp4_mat(N, K, w_ref);
        auto d_w = hip->allocate(w_raw.size(), si::MemDomain::DeviceLocal);
        CHECK(d_w.is_ok(), "alloc MXFP4 W");
        CHECK(hip->copy_to_device(**d_w, 0, w_raw.data(), w_raw.size()).is_ok(), "H2D MXFP4 W");

        for (uint32_t M : {1u, 2u, 4u, 6u, 16u}) {
            const uint32_t ldc = (M <= 6u && N == 2048u) ? (N + 64u) : N;
            const float alpha = (M == 4u) ? 0.75f : 1.0f;
            const float beta  = (M == 2u) ? 0.25f : 0.0f;
            std::vector<float> a(static_cast<std::size_t>(M) * K);
            for (auto& v : a) v = dist(rng);
            std::vector<float> c_init(static_cast<std::size_t>(M) * ldc, 0.3f);
            std::vector<float> c_ref = c_init;
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) {
                        acc += static_cast<double>(a[m * K + k]) * static_cast<double>(w_ref[n * K + k]);
                    }
                    c_ref[m * ldc + n] = alpha * static_cast<float>(acc) + beta * c_init[m * ldc + n];
                }
            }
            auto d_a = hip->allocate(a.size() * sizeof(float), si::MemDomain::DeviceLocal);
            auto d_c = hip->allocate(c_init.size() * sizeof(float), si::MemDomain::DeviceLocal);
            CHECK(d_a.is_ok() && d_c.is_ok(), "alloc A/C");
            CHECK(hip->copy_to_device(**d_a, 0, a.data(), a.size() * sizeof(float)).is_ok(), "H2D A");
            CHECK(hip->copy_to_device(**d_c, 0, c_init.data(), c_init.size() * sizeof(float)).is_ok(), "H2D C");

            si::GemmParams gp{};
            gp.M = M; gp.N = N; gp.K = K;
            gp.b_dtype = si::DType::MXFP4;
            gp.trans_b = true;
            gp.alpha = alpha;
            gp.beta = beta;
            gp.ldc = (ldc != N) ? ldc : 0u;
            CHECK(hip->op_gemm(stream, **d_a, **d_w, **d_c, gp).is_ok(), "hip op_gemm MXFP4");
            CHECK(stream.synchronize().is_ok(), "hip sync");
            std::vector<float> c_gpu(c_init.size());
            CHECK(hip->copy_from_device(c_gpu.data(), **d_c, 0, c_gpu.size() * sizeof(float)).is_ok(), "D2H C");

            double num = 0.0, den = 0.0;
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n = 0; n < N; ++n) {
                    const double d = static_cast<double>(c_gpu[m * ldc + n]) - static_cast<double>(c_ref[m * ldc + n]);
                    num += d * d;
                    den += static_cast<double>(c_ref[m * ldc + n]) * static_cast<double>(c_ref[m * ldc + n]);
                }
                for (uint32_t n = N; n < ldc; ++n) {
                    CHECK(c_gpu[m * ldc + n] == c_init[m * ldc + n], "MXFP4 ldc guard untouched");
                }
            }
            const double rel = std::sqrt(num / std::max(den, 1e-12));
            CHECK(rel < 2e-3, "hip MXFP4 op_gemm parity rel < 2e-3");
        }
    }

    // 2. Verify op_fused_gate_up_silu (M=1 SiLU/GeLU) & op_fused_gate_up_silu_scaled (M=4 emit_f16_preq -> down)
    const uint32_t H = 1024, FF = 1536;
    std::vector<float> wg_ref, wu_ref, wd_ref;
    auto wg_raw = quant_mxfp4_mat(FF, H, wg_ref);
    auto wu_raw = quant_mxfp4_mat(FF, H, wu_ref);
    auto wd_raw = quant_mxfp4_mat(H, FF, wd_ref);
    auto d_wg = hip->allocate(wg_raw.size(), si::MemDomain::DeviceLocal);
    auto d_wu = hip->allocate(wu_raw.size(), si::MemDomain::DeviceLocal);
    auto d_wd = hip->allocate(wd_raw.size(), si::MemDomain::DeviceLocal);
    CHECK(d_wg.is_ok() && d_wu.is_ok() && d_wd.is_ok(), "alloc MXFP4 MLP weights");
    CHECK(hip->copy_to_device(**d_wg, 0, wg_raw.data(), wg_raw.size()).is_ok(), "H2D wg");
    CHECK(hip->copy_to_device(**d_wu, 0, wu_raw.data(), wu_raw.size()).is_ok(), "H2D wu");
    CHECK(hip->copy_to_device(**d_wd, 0, wd_raw.data(), wd_raw.size()).is_ok(), "H2D wd");

    for (bool gelu : {false, true}) {
        const uint32_t M = gelu ? 1u : 4u;
        std::vector<float> x(static_cast<std::size_t>(M) * H);
        for (auto& v : x) v = dist(rng);
        std::vector<float> act_ref(static_cast<std::size_t>(M) * FF);
        std::vector<float> down_ref(static_cast<std::size_t>(M) * H, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < FF; ++n) {
                double g = 0.0, u = 0.0;
                for (uint32_t k = 0; k < H; ++k) {
                    g += static_cast<double>(x[m * H + k]) * static_cast<double>(wg_ref[n * H + k]);
                    u += static_cast<double>(x[m * H + k]) * static_cast<double>(wu_ref[n * H + k]);
                }
                const float gf = static_cast<float>(g), uf = static_cast<float>(u);
                const float a = gelu
                    ? (0.5f * gf * (1.0f + std::tanh(0.7978845608f * (gf + 0.044715f * gf * gf * gf))))
                    : (gf / (1.0f + std::exp(-gf)));
                act_ref[m * FF + n] = a * uf;
            }
            for (uint32_t h = 0; h < H; ++h) {
                double acc = 0.0;
                for (uint32_t n = 0; n < FF; ++n) {
                    acc += static_cast<double>(act_ref[m * FF + n]) * static_cast<double>(wd_ref[h * FF + n]);
                }
                down_ref[m * H + h] = static_cast<float>(acc);
            }
        }
        auto d_x = hip->allocate(x.size() * sizeof(float), si::MemDomain::DeviceLocal);
        auto d_act = hip->allocate(act_ref.size() * sizeof(float), si::MemDomain::DeviceLocal);
        auto d_out = hip->allocate(down_ref.size() * sizeof(float), si::MemDomain::DeviceLocal);
        CHECK(d_x.is_ok() && d_act.is_ok() && d_out.is_ok(), "alloc MLP bufs");
        CHECK(hip->copy_to_device(**d_x, 0, x.data(), x.size() * sizeof(float)).is_ok(), "H2D x");

        if (M == 1u) {
            CHECK(hip->op_fused_gate_up_silu(stream, **d_x, **d_wg, **d_wu, **d_act,
                                             1u, FF, H, si::DType::MXFP4, si::DType::MXFP4, gelu).is_ok(),
                  "hip op_fused_gate_up_silu MXFP4 GeLU");
        } else {
            CHECK(hip->op_fused_gate_up_silu_scaled(stream, **d_x, **d_wg, **d_wu, **d_act,
                                                    M, FF, H, si::DType::MXFP4, 1.0f, 1.0f,
                                                    gelu, false, true).is_ok(),
                  "hip op_fused_gate_up_silu_scaled MXFP4 M=4 emit_f16");
        }
        si::GemmParams dp{};
        dp.M = M; dp.N = H; dp.K = FF;
        dp.b_dtype = si::DType::MXFP4;
        dp.trans_b = true;
        dp.reuse_a_preq = (M > 1u);
        CHECK(hip->op_gemm(stream, **d_act, **d_wd, **d_out, dp).is_ok(), "hip MXFP4 down op_gemm");
        CHECK(stream.synchronize().is_ok(), "hip MLP sync");

        std::vector<float> act_gpu(act_ref.size()), down_gpu(down_ref.size());
        CHECK(hip->copy_from_device(act_gpu.data(), **d_act, 0, act_gpu.size() * sizeof(float)).is_ok(), "D2H act");
        CHECK(hip->copy_from_device(down_gpu.data(), **d_out, 0, down_gpu.size() * sizeof(float)).is_ok(), "D2H out");

        double an = 0.0, ad = 0.0, dn = 0.0, dd = 0.0;
        for (std::size_t i = 0; i < act_ref.size(); ++i) {
            const double e = static_cast<double>(act_gpu[i]) - static_cast<double>(act_ref[i]);
            an += e * e; ad += static_cast<double>(act_ref[i]) * static_cast<double>(act_ref[i]);
        }
        for (std::size_t i = 0; i < down_ref.size(); ++i) {
            const double e = static_cast<double>(down_gpu[i]) - static_cast<double>(down_ref[i]);
            dn += e * e; dd += static_cast<double>(down_ref[i]) * static_cast<double>(down_ref[i]);
        }
        const double act_rel = std::sqrt(an / std::max(ad, 1e-12));
        const double down_rel = std::sqrt(dn / std::max(dd, 1e-12));
        CHECK(act_rel < 2e-3, "hip MXFP4 fused Gate/Up act parity < 2e-3");
        CHECK(down_rel < 3e-3, "hip MXFP4 fused Gate/Up -> down parity < 3e-3");
        std::printf("[PASS] hip:0 MXFP4 FusedGU(%s, M=%u) act_rel=%.6f down_rel=%.6f\n",
                    gelu ? "GeLU" : "SiLU+emitF16", M, act_rel, down_rel);
    }
    std::printf("[PASS] hip:0 MXFP4 GEMV (M=1,2,4,6,16; N=512,2048; ldc/beta) parity\n");
}


static void test_nemochonk_hybrid_m64_coexec() {
    // Regression test for Regime 2 MXFP4 CPU+GPU hybrid co-execution at medium prefill (M=72 >= 64, E=40 >= 32)
    // and thread_local container reuse across consecutive forward() calls.
    si::DeviceRegistry reg;
    (void)reg.discover();
    si::Device* gpu_dev = reg.find_device("cuda:0");
    if (!gpu_dev) gpu_dev = reg.find_device("hip:0");
    if (!gpu_dev) {
        std::printf("[SKIP] NemoChonk M=72 hybrid co-exec parity (no cuda:0/hip:0)\n");
        return;
    }

    const uint32_t H = 256;
    const uint32_t V = 128;
    const uint32_t n_head = 4;
    const uint32_t head_dim = 64;
    const uint32_t hc_mult = 3;
    const uint32_t moe_lat = 256;
    const uint32_t moe_ff = 128;
    const uint32_t n_exp = 40;
    const uint32_t n_exp_used = 6;

    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-0.12f, 0.12f);
    auto rand_f32 = [&](std::size_t n) {
        std::vector<float> v(n);
        for (float& x : v) x = dist(rng);
        return v;
    };
    auto rand_mxfp4 = [&](uint32_t rows, uint32_t cols) {
        auto f = rand_f32(static_cast<std::size_t>(rows) * cols);
        const std::size_t rb = si::dtype_nbytes(si::DType::MXFP4, cols);
        std::vector<uint8_t> out(static_cast<std::size_t>(rows) * rb);
        for (uint32_t r = 0; r < rows; ++r) {
            si::quantize_row_mxfp4(f.data() + static_cast<std::size_t>(r) * cols,
                                   out.data() + static_cast<std::size_t>(r) * rb, cols);
        }
        return out;
    };

    MiniGgufWriter w;
    w.add_str("general.architecture", "nemochonk");
    w.add_str("general.name", "NemoChonk-Hybrid-M64-Synthetic");
    w.add_u32("nemochonk.block_count", 1);
    w.add_u32("nemochonk.embedding_length", H);
    w.add_u32("nemochonk.context_length", 256);
    w.add_u32("nemochonk.attention.head_count", n_head);
    w.add_i32_arr("nemochonk.attention.head_count_kv", {1});
    w.add_i32_arr("nemochonk.feed_forward_length", {0});
    w.add_i32_arr("nemochonk.expert_feed_forward_length", {static_cast<int32_t>(moe_ff)});
    w.add_u32("nemochonk.attention.key_length", head_dim);
    w.add_u32("nemochonk.attention.value_length", head_dim);
    w.add_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
    w.add_f32("nemochonk.attention.layer_norm_epsilon", 1e-6f);
    w.add_u32("nemochonk.hyper_connection.count", hc_mult);
    w.add_u32("nemochonk.expert_count", n_exp);
    w.add_u32("nemochonk.expert_used_count", n_exp_used);
    w.add_u32("nemochonk.expert_shared_count", 1);
    w.add_u32("nemochonk.moe_latent_size", moe_lat);
    w.add_f32("nemochonk.expert_weights_scale", 3.16f);
    w.add_bool("nemochonk.expert_weights_norm", true);
    w.add_u32("nemochonk.expert_gating_func", 2);
    w.add_str("nemochonk.router_bias_space", "score");

    std::vector<std::string> vocab(V);
    for (uint32_t i = 0; i < V; ++i) vocab[i] = "tok" + std::to_string(i);
    w.add_str("tokenizer.ggml.model", "gpt2");
    w.add_str_arr("tokenizer.ggml.tokens", vocab);
    w.add_u32("tokenizer.ggml.bos_token_id", 1);
    w.add_u32("tokenizer.ggml.eos_token_id", 2);

    auto add_f32_t = [&](const std::string& name, const std::vector<uint64_t>& dims, const std::vector<float>& v) {
        w.add_tensor(name, dims, 0, v.data(), v.size() * sizeof(float));
    };

    add_f32_t("token_embd.weight", {H, V}, rand_f32(H * V));
    add_f32_t("output.weight", {H, V}, rand_f32(H * V));
    add_f32_t("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32_t("hc_head_read.weight", {hc_mult}, {0.35f, 0.35f, 0.30f});

    std::vector<float> id_mix = {0.9f, 0.05f, 0.05f, 0.05f, 0.9f, 0.05f, 0.05f, 0.05f, 0.9f};
    std::vector<float> hc_rw = {0.4f, 0.35f, 0.25f};
    const std::string p = "blk.0.";
    add_f32_t(p + "attn_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32_t(p + "hc_attn_read.weight", {hc_mult}, hc_rw);
    add_f32_t(p + "hc_attn_write.weight", {hc_mult}, hc_rw);
    add_f32_t(p + "hc_attn_mix.weight", {hc_mult, hc_mult}, id_mix);
    add_f32_t(p + "attn_q.weight", {H, n_head * head_dim}, rand_f32(H * n_head * head_dim));
    add_f32_t(p + "attn_k.weight", {H, head_dim}, rand_f32(H * head_dim));
    add_f32_t(p + "attn_v.weight", {H, head_dim}, rand_f32(H * head_dim));
    add_f32_t(p + "attn_output.weight", {n_head * head_dim, H}, rand_f32(n_head * head_dim * H));
    add_f32_t(p + "ffn_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32_t(p + "hc_ffn_read.weight", {hc_mult}, hc_rw);
    add_f32_t(p + "hc_ffn_write.weight", {hc_mult}, hc_rw);
    add_f32_t(p + "hc_ffn_mix.weight", {hc_mult, hc_mult}, id_mix);
    add_f32_t(p + "hc_moe_read.weight", {hc_mult}, {0.3f, 0.4f, 0.3f});
    add_f32_t(p + "ffn_pre_exp_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32_t(p + "ffn_gate_inp.weight", {H, n_exp}, rand_f32(H * n_exp));
    add_f32_t(p + "exp_probs_b.bias", {n_exp}, rand_f32(n_exp));
    add_f32_t(p + "ffn_latent_down.weight", {H, moe_lat}, rand_f32(H * moe_lat));
    add_f32_t(p + "ffn_latent_up.weight", {moe_lat, H}, rand_f32(moe_lat * H));
    add_f32_t(p + "ffn_routed_norm.weight", {moe_lat}, std::vector<float>(moe_lat, 1.0f));
    add_f32_t(p + "ffn_up_shexp.weight", {H, moe_ff}, rand_f32(H * moe_ff));
    add_f32_t(p + "ffn_down_shexp.weight", {moe_ff, H}, rand_f32(moe_ff * H));
    auto up_mx = rand_mxfp4(n_exp * moe_ff, moe_lat);
    auto dn_mx = rand_mxfp4(n_exp * moe_lat, moe_ff);
    w.add_tensor(p + "ffn_up_exps.weight", {moe_lat, moe_ff, n_exp}, 39, up_mx.data(), up_mx.size());
    w.add_tensor(p + "ffn_down_exps.weight", {moe_ff, moe_lat, n_exp}, 39, dn_mx.data(), dn_mx.size());

    const std::string gguf_path = "/tmp/test_nemochonk_hybrid_m64.gguf";
    CHECK(w.write(gguf_path), "wrote synthetic NemoChonk M64 hybrid GGUF");
    auto ar_or = si::load_model_archive(gguf_path);
    CHECK(ar_or.is_ok(), "load_model_archive hybrid M64 succeeded");
    if (!ar_or) { std::filesystem::remove(gguf_path); return; }

    auto plan_gpu = si::PlacementPlanner::plan((*ar_or)->config, {gpu_dev});
    CHECK(plan_gpu.is_ok(), "hybrid M64 GPU PlacementPlan succeeded");
    if (!plan_gpu) { std::filesystem::remove(gguf_path); return; }

    auto model_ref = si::TransformerModel::load(**ar_or, *plan_gpu, 160, si::KVDType::F32);
    ::setenv("SI_GPU_EXP_CACHE_SLOTS", "4", 1);
    auto model_r2 = si::TransformerModel::load(**ar_or, *plan_gpu, 160, si::KVDType::F32);
    ::unsetenv("SI_GPU_EXP_CACHE_SLOTS");
    CHECK(model_ref.is_ok() && model_r2.is_ok(), "hybrid M64 all-VRAM and Regime 2 loads succeeded");
    if (model_ref && model_r2) {
        std::vector<int32_t> prompt_a(72), prompt_b(72);
        for (uint32_t i = 0; i < 72u; ++i) {
            prompt_a[i] = static_cast<int32_t>((i * 7u + 3u) % V);
            prompt_b[i] = static_cast<int32_t>((i * 11u + 19u) % V);
        }
        float worst_diff = 0.0f;
        float worst_rel_l2 = 0.0f;
        float max_ref_abs = 0.0f;
        for (int pass = 0; pass < 2; ++pass) {
            const auto& pr = (pass == 0) ? prompt_a : prompt_b;
            const uint32_t pos = static_cast<uint32_t>(pass) * 72u;
            auto ref_out = (*model_ref)->forward(pr, pos);
            auto r2_out  = (*model_r2)->forward(pr, pos);
            CHECK(ref_out.is_ok() && r2_out.is_ok(), "hybrid M64 forward succeeded");
            if (ref_out && r2_out) {
                double num = 0.0, den = 0.0;
                for (uint32_t i = 0; i < V; ++i) {
                    const float rv = (*ref_out)[i];
                    const float dv = (*r2_out)[i] - rv;
                    worst_diff = std::max(worst_diff, std::fabs(dv));
                    max_ref_abs = std::max(max_ref_abs, std::fabs(rv));
                    num += static_cast<double>(dv) * dv;
                    den += static_cast<double>(rv) * rv;
                }
                worst_rel_l2 = std::max(worst_rel_l2, static_cast<float>(std::sqrt(num / std::max(den, 1e-12))));
            }
        }
        const auto& st = (*model_r2)->stats();
        CHECK(worst_rel_l2 < 1.2e-1f, "NemoChonk M=72 E=40 Regime 2 hybrid co-exec parity vs all-VRAM");
        CHECK(st.moe_nvme_cache_hits == 0, "NemoChonk M=72 hybrid co-exec has ZERO NVMe hits");
        CHECK(st.moe_ram_cache_hits > 0 && st.moe_gpu_cache_hits > 0, "NemoChonk M=72 hybrid co-exec uses VRAM and RAM");
        std::printf("[PASS] NemoChonk M=72 E=40 Regime 2 CPU+GPU hybrid co-exec parity (2 passes) "
                    "max_diff=%.4e rel_l2=%.4e max_ref=%.3f (VRAM=%llu, RAM=%llu)\n",
                    worst_diff, worst_rel_l2, max_ref_abs,
                    static_cast<unsigned long long>(st.moe_gpu_cache_hits),
                    static_cast<unsigned long long>(st.moe_ram_cache_hits));
    }

    std::filesystem::remove(gguf_path);
}


static void test_mxfp4_moe_soft_tanh_relu_clamp() {
    // Regression test distinguishing soft-tanh ReLU^2: (cap * tanh(v / cap))^2 (saturates at cap^2=256)
    // from hard-clamping v*v at cap (16) or hard-clamping v at cap (std::min(v, cap)^2).
    // Uses exact-E2M1 inputs & weights (0 FP4 quantization noise) with up_proj dot = 8.0 (cap=16.0):
    //   soft-tanh: (16 * tanh(0.5))^2 = 54.614...
    //   hard v*v:  min(64, 16)        = 16.0 (old Blackwell MMA bug)
    //   hard v:    min(8, 16)^2       = 64.0 (old cpu_moe.cpp bug)
    si::DeviceRegistry reg;
    (void)reg.discover();
    si::Device* cpu_dev = reg.find_device("cpu:0");
    CHECK(cpu_dev != nullptr, "soft-tanh test found cpu:0");
    if (!cpu_dev) return;

    const uint32_t M = 64u, H = 256u, FF = 128u, E = 2u, K_top = 1u;
    const float cap = 16.0f;
    // Exact E2M1: x = 1.5, wu = 0.03125 -> up dot = 256 * 1.5 * 0.03125 = 12.0f
    // After soft-tanh ReLU^2: y = (16 * tanh(12/16))^2 = 103.274... (nearest MXFP4 E2M1 = 3.0*32 = 96.0 -> 7.0% rel)
    //   Old broken Blackwell MMA hard-clamp v*v<=16 gave 16.0 (84.5% rel error!)
    //   Old broken cpu_moe.cpp hard-clamp min(v,16)^2 gave 144.0 (39.4% rel error!)
    // Exact E2M1 down: wd = 0.0625 -> down dot = 128 * y * 0.0625 = 8 * y
    // With router logits = [2.0, -2.0], sigmoid(2.0) = 0.880797, weights_scale = 1.0f
    std::vector<float> x(static_cast<std::size_t>(M) * H, 1.5f);
    std::vector<float> rl(static_cast<std::size_t>(M) * E, -2.0f);
    for (uint32_t m = 0u; m < M; ++m) rl[m * E + (m & 1u)] = 2.0f;
    std::vector<float> wu_f(static_cast<std::size_t>(E) * FF * H, 0.03125f);
    std::vector<float> wd_f(static_cast<std::size_t>(E) * H * FF, 0.0625f);
    const std::size_t urb = si::dtype_nbytes(si::DType::MXFP4, H);
    const std::size_t drb = si::dtype_nbytes(si::DType::MXFP4, FF);
    std::vector<uint8_t> wu(static_cast<std::size_t>(E) * FF * urb);
    std::vector<uint8_t> wd(static_cast<std::size_t>(E) * H * drb);
    for (uint32_t r = 0u; r < E * FF; ++r) si::quantize_row_mxfp4(wu_f.data() + static_cast<std::size_t>(r) * H, wu.data() + static_cast<std::size_t>(r) * urb, H);
    for (uint32_t r = 0u; r < E * H; ++r) si::quantize_row_mxfp4(wd_f.data() + static_cast<std::size_t>(r) * FF, wd.data() + static_cast<std::size_t>(r) * drb, FF);

    const float up_exact = 256.0f * 1.5f * 0.03125f;  // 12.0f
    const float act_ref = std::pow(cap * std::tanh(up_exact / cap), 2.0f);  // 103.274...
    const float sig2 = 1.0f / (1.0f + std::exp(-2.0f));
    const float out_ref = sig2 * (128.0f * act_ref * 0.0625f);

    si::MoeFusedParams mp{};
    mp.M = M; mp.H = H; mp.FF = FF; mp.num_experts = E; mp.top_k = K_top;
    mp.norm_topk_prob = false; mp.gelu = false;
    mp.gate_dtype = si::DType::MXFP4; mp.up_dtype = si::DType::MXFP4; mp.down_dtype = si::DType::MXFP4;
    mp.non_gated = true; mp.relu_clamp = cap; mp.sigmoid_gating = true; mp.weights_scale = 1.0f;

    auto run_dev = [&](si::Device* dev, const char* label, float tol) {
        auto bx = dev->allocate(x.size() * sizeof(float), si::MemDomain::DeviceLocal);
        auto brl = dev->allocate(rl.size() * sizeof(float), si::MemDomain::DeviceLocal);
        auto bwu = dev->allocate(wu.size(), si::MemDomain::DeviceLocal);
        auto bwd = dev->allocate(wd.size(), si::MemDomain::DeviceLocal);
        auto bo = dev->allocate(x.size() * sizeof(float), si::MemDomain::DeviceLocal);
        CHECK(bx && brl && bwu && bwd && bo, "soft-tanh allocs succeeded");
        CHECK(dev->copy_to_device(**bx, 0, x.data(), x.size() * sizeof(float)).is_ok(), "H2D x");
        CHECK(dev->copy_to_device(**brl, 0, rl.data(), rl.size() * sizeof(float)).is_ok(), "H2D rl");
        CHECK(dev->copy_to_device(**bwu, 0, wu.data(), wu.size()).is_ok(), "H2D wu");
        CHECK(dev->copy_to_device(**bwd, 0, wd.data(), wd.size()).is_ok(), "H2D wd");
        auto& st = dev->default_stream();
        CHECK(dev->op_moe_fused_ffn(st, **bx, **brl, **bwu, **bwu, **bwd, **bo, mp).is_ok(), "op_moe_fused_ffn soft-tanh");
        CHECK(st.synchronize().is_ok(), "sync soft-tanh");
        std::vector<float> out(x.size());
        CHECK(dev->copy_from_device(out.data(), **bo, 0, out.size() * sizeof(float)).is_ok(), "D2H out");
        float max_rel = 0.0f;
        for (float v : out) max_rel = std::max(max_rel, std::fabs(v - out_ref) / out_ref);
        CHECK(max_rel < tol, label);
        std::printf("[PASS] %s soft-tanh ReLU^2 (v=12, cap=16): got=%.3f ref=%.3f max_rel=%.4e\n",
                    label, out[0], out_ref, max_rel);
    };

    run_dev(cpu_dev, "cpu:0 MXFP4 MoE", 1e-2f);
    if (si::Device* cu = reg.find_device("cuda:0")) {
        // Blackwell FP4 TC quantizes act=54.614 to nearest E2M1 (56.0 -> ~2.5% rel), whereas
        // broken hard-clamp v*v<=16 gave 16.0 (~71% rel error!) and hard-clamp v<=16 gave 64.0 (~17% rel error!).
        run_dev(cu, "cuda:0 MXFP4 MoE", 1e-1f);
    }
}

int main() {
    test_ggml_mxfp4_layout_and_simd();
    test_thread_pool_active_spin_dekker();
    test_exact_speculative_rejection_sampling();
    test_filtered_candidate_sampler_exact_parity();
    test_mxfp4_q8_1_x4_transpose_lut_parity();
    test_pack_mxfp4_split_layout();
    test_nemochonk_chat_template_slot2();
    test_gdp_r3_multichunk_parity();
    test_gdp_r3_gpu_vtile_parity();
    test_mxfp4_gpu_gemm_and_fused_gu_parity();
    test_nemochonk_e2e_and_parity();
    test_nemochonk_hybrid_m64_coexec();
    test_mxfp4_moe_soft_tanh_relu_clamp();
    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL NEMOCHONK & MXFP4 TESTS PASSED!\n");
    return 0;
}
