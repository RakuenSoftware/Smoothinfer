#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "arch/transformer.h"
#include "hal/registry.h"
#include "model/model_config.h"
#include "plan/planner.h"
#include "runtime/kld.h"
#include "smoothinfer/hal.h"
#include "smoothinfer/quant.h"

namespace {

int g_fails = 0;

void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fails;
    }
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    const std::size_t n = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < n; ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

// Independent scalar INT32 reference matching Stage 2 contract.
std::vector<float> ref_w8a8_gemm(const std::vector<float>& A,
                                 const std::vector<int8_t>& B,
                                 const std::vector<float>& b_scales,
                                 const std::vector<float>& C_init,
                                 uint32_t M, uint32_t N, uint32_t K,
                                 uint32_t ldc, uint32_t c_col_offset,
                                 float alpha, float beta,
                                 si::W8A8ActMode mode, float static_scale) {
    const uint32_t stride = (ldc > 0u) ? ldc : N;
    std::vector<float> out = C_init;
    if (out.size() < static_cast<std::size_t>(M) * stride) {
        out.assign(static_cast<std::size_t>(M) * stride, 0.0f);
    }

    std::vector<int8_t> aq(static_cast<std::size_t>(M) * K, 0);
    std::vector<float> as(M, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        float sc = 0.0f, inv_s = 0.0f;
        if (mode == si::W8A8ActMode::StaticPerTensor) {
            sc = static_scale;
            inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        } else {
            float amax = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                amax = std::max(amax, std::fabs(A[static_cast<std::size_t>(m) * K + k]));
            }
            if (amax > 0.0f) {
                sc = amax / 127.0f;
                inv_s = 127.0f / amax;
            }
        }
        as[m] = sc;
        if (inv_s > 0.0f) {
            for (uint32_t k = 0; k < K; ++k) {
                const int q = std::clamp<int>(
                    static_cast<int>(std::nearbyintf(A[static_cast<std::size_t>(m) * K + k] * inv_s)),
                    -127, 127);
                aq[static_cast<std::size_t>(m) * K + k] = static_cast<int8_t>(q);
            }
        }
    }

    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            int64_t acc = 0;
            for (uint32_t k = 0; k < K; ++k) {
                acc += static_cast<int32_t>(aq[static_cast<std::size_t>(m) * K + k]) *
                       static_cast<int32_t>(B[static_cast<std::size_t>(n) * K + k]);
            }
            const float val = alpha * as[m] * b_scales[n] * static_cast<float>(acc);
            const std::size_t idx = static_cast<std::size_t>(m) * stride + c_col_offset + n;
            out[idx] = (beta == 0.0f) ? val : (val + beta * out[idx]);
        }
    }
    return out;
}

struct StTensorSpec {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

std::vector<uint8_t> f32_bytes(const std::vector<float>& v) {
    std::vector<uint8_t> b(v.size() * sizeof(float));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

void write_safetensors(const std::filesystem::path& path, const std::vector<StTensorSpec>& specs) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (std::size_t i = 0; i < specs.size(); ++i) {
        if (i > 0) hdr += ",";
        hdr += "\"" + specs[i].name + "\":{\"dtype\":\"" + specs[i].dtype + "\",\"shape\":[";
        for (std::size_t s = 0; s < specs[i].shape.size(); ++s) {
            if (s > 0) hdr += ",";
            hdr += std::to_string(specs[i].shape[s]);
        }
        const uint64_t end = off + specs[i].bytes.size();
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
        off = end;
    }
    hdr += "}";
    while ((hdr.size() & 7u) != 0u) hdr.push_back(' ');
    const uint64_t hlen = hdr.size();
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& sp : specs) {
        f.write(reinterpret_cast<const char*>(sp.bytes.data()), static_cast<std::streamsize>(sp.bytes.size()));
    }
}

void make_tiny_w8a8_model_dir(const std::filesystem::path& dir, bool fused_qkv_gu, float perturb) {
    std::filesystem::create_directories(dir);
    {
        std::ofstream cf(dir / "config.json");
        cf << R"({
  "model_type": "llama",
  "hidden_size": 64,
  "intermediate_size": 128,
  "num_hidden_layers": 1,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "head_dim": 16,
  "vocab_size": 32,
  "max_position_embeddings": 128,
  "rms_norm_eps": 1e-5,
  "quantization_config": {
    "quant_method": "compressed-tensors",
    "format": "int-quantized",
    "smoothing": "folded"
  }
})";
    }
    {
        std::ofstream tf(dir / "tokenizer.json");
        tf << R"({"model":{"type":"BPE","vocab":{)";
        for (int i = 0; i < 32; ++i) {
            if (i > 0) tf << ",";
            tf << "\"t" << i << "\":" << i;
        }
        tf << R"(},"merges":[]},"added_tokens":[]})";
    }

    std::mt19937 rng(20261229);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    auto gen_f32 = [&](std::size_t n, float scale = 1.0f) {
        std::vector<float> v(n);
        for (float& x : v) x = dist(rng) * scale;
        return v;
    };

    std::vector<StTensorSpec> specs;
    auto add_f32 = [&](const std::string& name, std::vector<int64_t> shape, const std::vector<float>& v) {
        specs.push_back({name, "F32", std::move(shape), f32_bytes(v)});
    };
    auto add_w8a8 = [&](const std::string& prefix, uint32_t N, uint32_t K, float input_scale) {
        auto wf = gen_f32(static_cast<std::size_t>(N) * K, 1.0f + perturb);
        std::vector<uint8_t> wi8(static_cast<std::size_t>(N) * K);
        std::vector<float> sc(N);
        for (uint32_t r = 0; r < N; ++r) {
            float am = 0.0f;
            for (uint32_t c = 0; c < K; ++c) am = std::max(am, std::fabs(wf[r * K + c]));
            sc[r] = (am > 0.0f) ? (am / 127.0f) : 1.0f;
            for (uint32_t c = 0; c < K; ++c) {
                const int q = std::clamp<int>(static_cast<int>(std::lround(wf[r * K + c] / sc[r])), -127, 127);
                wi8[r * K + c] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        }
        specs.push_back({prefix + ".weight", "I8", {N, K}, std::move(wi8)});
        specs.push_back({prefix + ".weight_scale", "F32", {N}, f32_bytes(sc)});
        if (input_scale > 0.0f) {
            specs.push_back({prefix + ".input_scale", "F32", {1}, f32_bytes({input_scale})});
        }
    };

    add_f32("model.embed_tokens.weight", {32, 64}, gen_f32(32 * 64, 1.5f));
    std::vector<float> ones(64, 1.0f);
    add_f32("model.layers.0.input_layernorm.weight", {64}, ones);
    if (fused_qkv_gu) {
        // Fused QKV [64 + 32 + 32 = 128, 64] & fused gate_up [256, 64]
        add_w8a8("model.layers.0.self_attn.qkv_proj", 128, 64, 0.02f);
    } else {
        // Distinct static scales on Q vs K vs V to test activation cache-key safety!
        add_w8a8("model.layers.0.self_attn.q_proj", 64, 64, 0.015f);
        add_w8a8("model.layers.0.self_attn.k_proj", 32, 64, 0.035f);
        add_w8a8("model.layers.0.self_attn.v_proj", 32, 64, 0.0f); // DynamicPerToken
    }
    add_w8a8("model.layers.0.self_attn.o_proj", 64, 64, 0.0f);
    add_f32("model.layers.0.post_attention_layernorm.weight", {64}, ones);
    if (fused_qkv_gu) {
        add_w8a8("model.layers.0.mlp.gate_up_proj", 256, 64, 0.0f);
    } else {
        add_w8a8("model.layers.0.mlp.gate_proj", 128, 64, 0.025f);
        add_w8a8("model.layers.0.mlp.up_proj", 128, 64, 0.045f);
    }
    add_w8a8("model.layers.0.mlp.down_proj", 64, 128, 0.0f);
    add_f32("model.norm.weight", {64}, ones);
    add_f32("lm_head.weight", {32, 64}, gen_f32(32 * 64, 1.0f));
    write_safetensors(dir / "model.safetensors", specs);
}

} // namespace

int main() {
    std::printf("=== Stage 0 / 2 / 3 SmoothQuant W8A8 & Strict KLD Test ===\n");

    // ------------------------------------------------------------------------
    // 1. Stage 0: Strict KLD summary checks (alignment, non-finite, p99.9, max_pos)
    // ------------------------------------------------------------------------
    {
        std::vector<std::vector<float>> ref = {
            {1.0f, 2.0f, 0.5f, -0.5f},
            {0.1f, -0.2f, 3.0f, 0.4f},
            {2.0f, 1.0f, 0.0f, -1.0f},
        };
        std::vector<std::vector<float>> cand = ref;
        cand[1][2] = 2.0f; // peak KL at position 1
        std::vector<int32_t> targets = {1, 2, 0};

        si::KldEvalOptions opts{};
        opts.strict_alignment = true;
        opts.fail_on_nonfinite = true;
        auto ok_or = si::compute_kld_summary_checked(ref, cand, targets, opts);
        check(ok_or.is_ok(), "strict KLD valid input");
        if (ok_or) {
            check(ok_or->positions == 3, "strict KLD positions == 3");
            check(ok_or->max_kl_pos == 1, "strict KLD max_kl_pos == 1");
            check(ok_or->p999_kl >= ok_or->p99_kl && ok_or->p999_kl <= ok_or->max_kl + 1e-12, "strict KLD p999 bounds");
            check(ok_or->skipped_rows == 0 && ok_or->nonfinite_rows == 0, "strict KLD zero skipped/nonfinite");
            check(ok_or->mean_nll_ref > 0.0 && ok_or->mean_nll_cand > ok_or->mean_nll_ref, "strict KLD mean_nll");
        }

        // Strict alignment must reject mismatched row counts and mismatched vocab sizes.
        auto mis_rows = si::compute_kld_summary_checked(ref, {ref[0], ref[1]}, targets, opts);
        check(!mis_rows.is_ok(), "strict KLD rejects mismatched row counts");
        auto bad_vocab = cand;
        bad_vocab[2].push_back(0.0f);
        auto mis_vocab = si::compute_kld_summary_checked(ref, bad_vocab, targets, opts);
        check(!mis_vocab.is_ok(), "strict KLD rejects mismatched vocab sizes");

        // Non-finite logits must be rejected when fail_on_nonfinite=true and counted when false.
        auto nan_cand = cand;
        nan_cand[0][1] = std::numeric_limits<float>::quiet_NaN();
        auto nan_strict = si::compute_kld_summary_checked(ref, nan_cand, targets, opts);
        check(!nan_strict.is_ok(), "strict KLD rejects NaN logits");
        auto nan_compat = si::compute_kld_summary(ref, nan_cand, targets);
        check(nan_compat.nonfinite_rows == 1 && nan_compat.positions == 2, "compat KLD counts nonfinite_rows");
        std::printf("  [OK] Stage 0 strict KLD alignment, NaN/Inf rejection, p99.9 & max_kl_pos verified\n");
    }

    // ------------------------------------------------------------------------
    // 2. Stage 2 & 3: Direct op_gemm W8A8 parity & cache-key safety across all native devices
    // ------------------------------------------------------------------------
    si::DeviceRegistry reg;
    check(reg.discover().is_ok(), "device discovery");

    std::vector<si::Device*> native_devs;
    for (si::Device* d : reg.devices()) {
        if ((d->info().supported_quants & si::QuantBit::W8A8_NATIVE) != 0u) {
            native_devs.push_back(d);
        }
    }
    check(!native_devs.empty(), "at least cpu:0 advertises QuantBit::W8A8_NATIVE");

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> fdist(-2.5f, 2.5f);
    std::uniform_int_distribution<int> idist(-127, 127);
    std::uniform_real_distribution<float> sdist(0.005f, 0.08f);

    struct ShapeCase { uint32_t M, N, K, ldc, col_off; float alpha, beta; };
    const std::vector<ShapeCase> cases = {
        {1,  32,  64,  0,  0, 1.0f, 0.0f},
        {4,  65, 128,  0,  0, 1.0f, 0.0f},
        {7,  32, 256,  0,  0, 0.75f, 0.25f},
        {12, 64, 128, 96, 16, 1.25f, 0.5f},
        {16, 128, 256, 0,  0, 1.0f, 0.0f},
        {33, 130, 192, 0,  0, 0.5f, 0.0f},
    };

    for (si::Device* dev : native_devs) {
        float worst_diff = 0.0f;
        for (const auto& sc : cases) {
            std::vector<float> hA(static_cast<std::size_t>(sc.M) * sc.K);
            std::vector<int8_t> hB(static_cast<std::size_t>(sc.N) * sc.K);
            std::vector<float> hBs(sc.N);
            const uint32_t stride = (sc.ldc > 0u) ? sc.ldc : sc.N;
            std::vector<float> hC0(static_cast<std::size_t>(sc.M) * stride);
            for (float& x : hA) x = fdist(rng);
            for (int8_t& x : hB) x = static_cast<int8_t>(idist(rng));
            for (float& x : hBs) x = sdist(rng);
            for (float& x : hC0) x = fdist(rng);

            auto dA = dev->allocate(hA.size() * sizeof(float), si::MemDomain::DeviceLocal);
            auto dB = dev->allocate(hB.size(), si::MemDomain::DeviceLocal);
            auto dBs = dev->allocate(hBs.size() * sizeof(float), si::MemDomain::DeviceLocal);
            auto dC = dev->allocate(hC0.size() * sizeof(float), si::MemDomain::DeviceLocal);
            check(dA && dB && dBs && dC, "W8A8 device alloc");
            check(dev->copy_to_device(**dA, 0, hA.data(), hA.size() * sizeof(float)).is_ok(), "copy A");
            check(dev->copy_to_device(**dB, 0, hB.data(), hB.size()).is_ok(), "copy B");
            check(dev->copy_to_device(**dBs, 0, hBs.data(), hBs.size() * sizeof(float)).is_ok(), "copy Bs");

            for (int mode_i = 0; mode_i < 2; ++mode_i) {
                const auto mode = (mode_i == 0) ? si::W8A8ActMode::DynamicPerToken : si::W8A8ActMode::StaticPerTensor;
                const float stat_s = (mode_i == 0) ? 0.0f : 0.03f;
                check(dev->copy_to_device(**dC, 0, hC0.data(), hC0.size() * sizeof(float)).is_ok(), "copy C0");

                si::GemmParams gp{};
                gp.M = sc.M; gp.N = sc.N; gp.K = sc.K;
                gp.trans_b = true;
                gp.alpha = sc.alpha; gp.beta = sc.beta;
                gp.dtype = si::DType::F32; gp.b_dtype = si::DType::I8;
                gp.ldc = sc.ldc; gp.c_col_offset = sc.col_off;
                gp.b_row_scales = dBs->get();
                gp.w8a8_act_mode = mode;
                gp.a_static_scale = stat_s;
                gp.a_scale_policy_id = si::w8a8_scale_policy_id(mode, stat_s);

                check(dev->op_gemm(dev->default_stream(), **dA, **dB, **dC, gp).is_ok(), "op_gemm W8A8");
                check(dev->synchronize().is_ok(), "sync W8A8");

                std::vector<float> hOut(hC0.size());
                check(dev->copy_from_device(hOut.data(), **dC, 0, hOut.size() * sizeof(float)).is_ok(), "read C");
                const auto ref = ref_w8a8_gemm(hA, hB, hBs, hC0, sc.M, sc.N, sc.K,
                                               sc.ldc, sc.col_off, sc.alpha, sc.beta, mode, stat_s);
                const float diff = max_abs_diff(hOut, ref);
                worst_diff = std::max(worst_diff, diff);
                if (diff > 1e-4f) {
                    std::fprintf(stderr, "[FAIL] W8A8 %s M=%u N=%u K=%u mode=%d diff=%.6f\n",
                                 dev->info().id.c_str(), sc.M, sc.N, sc.K, mode_i, diff);
                    ++g_fails;
                }
            }
        }

        // Cache-key safety test: reuse_a_preq=true with SAME A buffer across distinct static scales & dynamic mode!
        {
            const uint32_t M = 8, N = 32, K = 128;
            std::vector<float> hA(M * K);
            std::vector<int8_t> hB(N * K);
            std::vector<float> hBs(N);
            std::vector<float> hC0(M * N, 0.0f);
            for (float& x : hA) x = fdist(rng);
            for (int8_t& x : hB) x = static_cast<int8_t>(idist(rng));
            for (float& x : hBs) x = sdist(rng);

            auto dA = dev->allocate(hA.size() * sizeof(float), si::MemDomain::DeviceLocal);
            auto dB = dev->allocate(hB.size(), si::MemDomain::DeviceLocal);
            auto dBs = dev->allocate(hBs.size() * sizeof(float), si::MemDomain::DeviceLocal);
            auto dC = dev->allocate(hC0.size() * sizeof(float), si::MemDomain::DeviceLocal);
            check(dev->copy_to_device(**dA, 0, hA.data(), hA.size() * sizeof(float)).is_ok(), "ck copy A");
            check(dev->copy_to_device(**dB, 0, hB.data(), hB.size()).is_ok(), "ck copy B");
            check(dev->copy_to_device(**dBs, 0, hBs.data(), hBs.size() * sizeof(float)).is_ok(), "ck copy Bs");

            const std::pair<si::W8A8ActMode, float> policies[3] = {
                {si::W8A8ActMode::StaticPerTensor, 0.015f},
                {si::W8A8ActMode::StaticPerTensor, 0.120f},
                {si::W8A8ActMode::DynamicPerToken, 0.0f},
            };
            for (int pi = 0; pi < 3; ++pi) {
                si::GemmParams gp{};
                gp.M = M; gp.N = N; gp.K = K;
                gp.trans_b = true; gp.alpha = 1.0f; gp.beta = 0.0f;
                gp.dtype = si::DType::F32; gp.b_dtype = si::DType::I8;
                gp.reuse_a_preq = (pi > 0); // Must NOT alias across different scale policies!
                gp.b_row_scales = dBs->get();
                gp.w8a8_act_mode = policies[pi].first;
                gp.a_static_scale = policies[pi].second;
                gp.a_scale_policy_id = si::w8a8_scale_policy_id(policies[pi].first, policies[pi].second);
                check(dev->op_gemm(dev->default_stream(), **dA, **dB, **dC, gp).is_ok(), "ck op_gemm");
                check(dev->synchronize().is_ok(), "ck sync");
                std::vector<float> hOut(M * N);
                check(dev->copy_from_device(hOut.data(), **dC, 0, hOut.size() * sizeof(float)).is_ok(), "ck read");
                const auto ref = ref_w8a8_gemm(hA, hB, hBs, hC0, M, N, K, 0, 0, 1.0f, 0.0f,
                                               policies[pi].first, policies[pi].second);
                const float diff = max_abs_diff(hOut, ref);
                check(diff < 1e-4f, "W8A8 cache-key safety across distinct scale policies");
            }
        }

        std::printf("  [OK] Native W8A8 GEMM + cache-key safety on %-10s (worst_diff=%.7f)\n",
                    dev->info().id.c_str(), worst_diff);
    }

    // ------------------------------------------------------------------------
    // 3. Stage 2 Loader, Fused QKV/GateUp Slicing, Telemetry & Two-Checkpoint KLD
    // ------------------------------------------------------------------------
    {
        const auto tmp = std::filesystem::temp_directory_path() / "si_test_smoothquant_w8a8";
        std::filesystem::remove_all(tmp);
        const auto dir_split = tmp / "w8a8_split";
        const auto dir_fused = tmp / "w8a8_fused";
        const auto dir_pert  = tmp / "w8a8_pert";
        make_tiny_w8a8_model_dir(dir_split, false, 0.0f);
        make_tiny_w8a8_model_dir(dir_fused, true,  0.0f);
        make_tiny_w8a8_model_dir(dir_pert,  false, 0.08f);

        auto ar_s = si::load_model_archive(dir_split.string());
        auto ar_f = si::load_model_archive(dir_fused.string());
        auto ar_p = si::load_model_archive(dir_pert.string());
        check(ar_s.is_ok() && ar_f.is_ok() && ar_p.is_ok(), "load W8A8 SafeTensors archives");

        // Verify zero-copy I8 + row_scales + smoothing metadata + fused split row_scales slicing
        if (ar_s && ar_f) {
            check((*ar_s)->config.smoothing_mode == "folded", "smoothing_mode metadata parsed");
            const auto* wq = (*ar_s)->find_tensor("model.layers.0.self_attn.q_proj.weight");
            const auto* wk = (*ar_s)->find_tensor("model.layers.0.self_attn.k_proj.weight");
            const auto* wv = (*ar_s)->find_tensor("model.layers.0.self_attn.v_proj.weight");
            check(wq && wq->dtype == si::DType::I8 && wq->row_scales && wq->row_scale_count == 64 &&
                  wq->w8a8_act_mode == si::W8A8ActMode::StaticPerTensor, "q_proj zero-copy static W8A8");
            check(wk && wk->dtype == si::DType::I8 && wk->a_scale_policy_id != wq->a_scale_policy_id,
                  "k_proj distinct static policy_id");
            check(wv && wv->dtype == si::DType::I8 && wv->w8a8_act_mode == si::W8A8ActMode::DynamicPerToken,
                  "v_proj dynamic W8A8");

            // Fused qkv_proj and gate_up_proj must have sliced row_scales on every split child!
            const auto* fq = (*ar_f)->find_tensor("model.layers.0.self_attn.q_proj.weight");
            const auto* fk = (*ar_f)->find_tensor("model.layers.0.self_attn.k_proj.weight");
            const auto* fv = (*ar_f)->find_tensor("model.layers.0.self_attn.v_proj.weight");
            const auto* fg = (*ar_f)->find_tensor("model.layers.0.mlp.gate_proj.weight");
            const auto* fu = (*ar_f)->find_tensor("model.layers.0.mlp.up_proj.weight");
            check(fq && fq->row_scales && fq->row_scale_count == 64, "fused qkv -> q row_scales");
            check(fk && fk->row_scales == fq->row_scales + 64 && fk->row_scale_count == 32, "fused qkv -> k row_scales");
            check(fv && fv->row_scales == fq->row_scales + 96 && fv->row_scale_count == 32, "fused qkv -> v row_scales");
            check(fg && fg->row_scales && fg->row_scale_count == 128, "fused gate_up -> gate row_scales");
            check(fu && fu->row_scales == fg->row_scales + 128 && fu->row_scale_count == 128, "fused gate_up -> up row_scales");
        }

        const std::vector<int32_t> toks = {1, 5, 9, 13, 17, 21, 25, 29};
        si::Device* cpu = reg.find_device("cpu:0");
        check(cpu != nullptr, "cpu:0 found");

        auto load_on = [&](si::Device* d, const si::ModelArchive& ar) {
            si::PlacementOptions po{};
            po.enable_hetero_tp = false;
            po.auto_parallel_mode = false;
            auto plan = si::PlacementPlanner::plan(ar.config, {d}, po);
            check(plan.is_ok(), "plan");
            auto m = si::TransformerModel::load(ar, *plan, 64, si::KVDType::F32);
            check(m.is_ok(), "model load");
            return m;
        };

        auto m_cpu_ref  = load_on(cpu, **ar_s);
        auto m_cpu_pert = load_on(cpu, **ar_p);
        si::KldEvalOptions kopts{};
        kopts.mode = si::KldEvalOptions::Mode::Both;
        kopts.decode_prefix_len = 3;

        // Same model vs same model: 0.0 KL on both PrefillBatch and M=1 ForcedDecode + native W8A8 telemetry!
        auto m_cpu_same = load_on(cpu, **ar_s);
        auto rep_same = si::evaluate_model_kld(**m_cpu_ref, **m_cpu_same, toks, kopts);
        check(rep_same.is_ok(), "two-checkpoint KLD same");
        if (rep_same) {
            check(rep_same->has_prefill && rep_same->has_forced_decode, "Both mode ran prefill & forced decode");
            check(rep_same->prefill.max_kl < 1e-6 && rep_same->forced_decode.max_kl < 1e-6, "identical W8A8 KLD == 0");
            check((*m_cpu_same)->stats().gemm_native_w8a8 > 0 &&
                  (*m_cpu_same)->stats().gemm_f16_compat_fallback == 0,
                  "ExecStats reports native_w8a8 > 0 and f16_compat == 0");
        }

        // Two distinct checkpoints (ref vs perturbed): both prefill and forced decode detect nonzero KL!
        auto rep_pert = si::evaluate_model_kld(**m_cpu_ref, **m_cpu_pert, toks, kopts);
        check(rep_pert.is_ok(), "two-checkpoint KLD perturbed");
        if (rep_pert) {
            check(rep_pert->prefill.mean_kl > 1e-4 && rep_pert->forced_decode.mean_kl > 1e-4,
                  "two-checkpoint KLD detects perturbation in prefill & forced decode");
            std::printf("  [OK] Two-checkpoint KLD (Prefill mean=%.6f, ForcedDecode mean=%.6f, native_w8a8=%llu)\n",
                        rep_pert->prefill.mean_kl, rep_pert->forced_decode.mean_kl,
                        static_cast<unsigned long long>((*m_cpu_pert)->stats().gemm_native_w8a8));
        }

        // Cross-device end-to-end W8A8 model parity (CPU vs Vulkan vs HIP/CUDA) on both split & fused checkpoints!
        for (si::Device* d : native_devs) {
            if (d == cpu) continue;
            auto m_gpu = load_on(d, **ar_s);
            auto rep_dev = si::evaluate_model_kld(**m_cpu_ref, **m_gpu, toks, kopts);
            check(rep_dev.is_ok(), "cross-device W8A8 KLD");
            if (rep_dev) {
                std::printf("  [OK] E2E W8A8 cpu:0 vs %-10s prefill_max_kl=%.7f decode_max_kl=%.7f (native_w8a8=%llu)\n",
                            d->info().id.c_str(), rep_dev->prefill.max_kl, rep_dev->forced_decode.max_kl,
                            static_cast<unsigned long long>((*m_gpu)->stats().gemm_native_w8a8));
                check(rep_dev->prefill.max_kl < 1e-4 && rep_dev->forced_decode.max_kl < 1e-4,
                      "cross-device W8A8 E2E KLD < 1e-4");
                check((*m_gpu)->stats().gemm_native_w8a8 > 0, "GPU ExecStats reports native_w8a8 > 0");
            }

            // Fused qkv + gate_up model parity
            auto m_cpu_f = load_on(cpu, **ar_f);
            auto m_gpu_f = load_on(d, **ar_f);
            auto rep_f = si::evaluate_model_kld(**m_cpu_f, **m_gpu_f, toks, kopts);
            check(rep_f.is_ok() && rep_f->prefill.max_kl < 1e-4 && rep_f->forced_decode.max_kl < 1e-4,
                  "fused QKV/gate_up W8A8 E2E KLD < 1e-4");
        }
        // Section 4a: Fail-closed double-smoothing runtime guard
        {
            check(si::validate_runtime_smoothing((*ar_s)->config, false).is_ok(),
                  "validate_runtime_smoothing allows folded when runtime smooth=false");
            check(!si::validate_runtime_smoothing((*ar_s)->config, true).is_ok(),
                  "validate_runtime_smoothing fails closed on already-folded checkpoint");
            si::ModelConfig plain_cfg = (*ar_s)->config;
            plain_cfg.smoothing_mode = "none";
            check(si::validate_runtime_smoothing(plain_cfg, true).is_ok(),
                  "validate_runtime_smoothing allows non-folded checkpoint");
        }

        // Section 4b: Stage 3.3 TP2 row-sharded & col-sharded W8A8 GEMM parity on every native device
        {
            constexpr uint32_t M = 24u, N = 128u, K = 128u;
            std::mt19937 rng_tp(909u);
            std::uniform_real_distribution<float> da(-1.5f, 1.5f), ds(0.01f, 0.08f);
            std::uniform_int_distribution<int> dw(-127, 127);
            std::vector<float> hA(M * K), hBs(N), hC0(M * N, 0.0f);
            std::vector<int8_t> hB(N * K);
            for (float& x : hA) x = da(rng_tp);
            for (float& x : hBs) x = ds(rng_tp);
            for (int8_t& x : hB) x = static_cast<int8_t>(dw(rng_tp));

            // Row-sharded (N split into [0..N/2) and [N/2..N), slicing row_scales identically)
            const auto ref_full = ref_w8a8_gemm(hA, hB, hBs, hC0, M, N, K, N, 0u, 1.0f, 0.0f,
                                                si::W8A8ActMode::DynamicPerToken, 0.0f);
            // Col-sharded with static scale (K split into [0..K/2) and [K/2..K), retaining full N row_scales)
            const float stat_sc = 0.025f;
            const auto ref_stat = ref_w8a8_gemm(hA, hB, hBs, hC0, M, N, K, N, 0u, 1.0f, 0.0f,
                                                si::W8A8ActMode::StaticPerTensor, stat_sc);

            for (si::Device* dev : native_devs) {
                auto& st = dev->default_stream();
                auto dA = *dev->allocate(hA.size() * 4);
                check(dev->copy_to_device(*dA, 0, hA.data(), hA.size() * 4).is_ok(), "tp2 copy A");

                // Row-shard check: two half-N slices written with c_col_offset=0 and N/2
                const uint32_t nh = N / 2u;
                auto dB0 = *dev->allocate(nh * K);
                auto dB1 = *dev->allocate(nh * K);
                auto dS0 = *dev->allocate(nh * 4);
                auto dS1 = *dev->allocate(nh * 4);
                auto dC  = *dev->allocate(M * N * 4);
                check(dev->copy_to_device(*dB0, 0, hB.data(), nh * K).is_ok(), "tp2 rB0");
                check(dev->copy_to_device(*dB1, 0, hB.data() + nh * K, nh * K).is_ok(), "tp2 rB1");
                check(dev->copy_to_device(*dS0, 0, hBs.data(), nh * 4).is_ok(), "tp2 rS0");
                check(dev->copy_to_device(*dS1, 0, hBs.data() + nh, nh * 4).is_ok(), "tp2 rS1");
                si::GemmParams gp0{};
                gp0.M = M; gp0.N = nh; gp0.K = K; gp0.trans_b = true; gp0.b_dtype = si::DType::I8;
                gp0.ldc = N; gp0.c_col_offset = 0u; gp0.b_row_scales = dS0.get();
                gp0.w8a8_act_mode = si::W8A8ActMode::DynamicPerToken;
                gp0.a_scale_policy_id = si::w8a8_scale_policy_id(gp0.w8a8_act_mode, 0.0f);
                si::GemmParams gp1 = gp0;
                gp1.c_col_offset = nh; gp1.b_row_scales = dS1.get(); gp1.reuse_a_preq = true;
                check(dev->op_gemm(st, *dA, *dB0, *dC, gp0).is_ok(), "tp2 row shard 0");
                check(dev->op_gemm(st, *dA, *dB1, *dC, gp1).is_ok(), "tp2 row shard 1");
                check(dev->synchronize().is_ok(), "tp2 row sync");
                std::vector<float> got_r(M * N);
                check(dev->copy_from_device(got_r.data(), *dC, 0, got_r.size() * 4).is_ok(), "tp2 row dl");
                check(max_abs_diff(got_r, ref_full) < 2e-4f, "tp2 row-sharded W8A8 parity");

                // Col-shard check: split K into 2 halves, retain full N row_scales, accumulate via beta=1.0
                const uint32_t kh = K / 2u;
                std::vector<float> hA0(M * kh), hA1(M * kh);
                std::vector<int8_t> hBc0(N * kh), hBc1(N * kh);
                for (uint32_t m = 0; m < M; ++m) {
                    std::memcpy(hA0.data() + m * kh, hA.data() + m * K, kh * 4);
                    std::memcpy(hA1.data() + m * kh, hA.data() + m * K + kh, kh * 4);
                }
                for (uint32_t n = 0; n < N; ++n) {
                    std::memcpy(hBc0.data() + n * kh, hB.data() + n * K, kh);
                    std::memcpy(hBc1.data() + n * kh, hB.data() + n * K + kh, kh);
                }
                auto dAc0 = *dev->allocate(hA0.size() * 4), dAc1 = *dev->allocate(hA1.size() * 4);
                auto dBc0 = *dev->allocate(hBc0.size()), dBc1 = *dev->allocate(hBc1.size());
                auto dSfull = *dev->allocate(N * 4);
                check(dev->copy_to_device(*dAc0, 0, hA0.data(), hA0.size() * 4).is_ok(), "tp2 cA0");
                check(dev->copy_to_device(*dAc1, 0, hA1.data(), hA1.size() * 4).is_ok(), "tp2 cA1");
                check(dev->copy_to_device(*dBc0, 0, hBc0.data(), hBc0.size()).is_ok(), "tp2 cB0");
                check(dev->copy_to_device(*dBc1, 0, hBc1.data(), hBc1.size()).is_ok(), "tp2 cB1");
                check(dev->copy_to_device(*dSfull, 0, hBs.data(), N * 4).is_ok(), "tp2 cS");
                si::GemmParams gpc0{};
                gpc0.M = M; gpc0.N = N; gpc0.K = kh; gpc0.trans_b = true; gpc0.b_dtype = si::DType::I8;
                gpc0.beta = 0.0f; gpc0.b_row_scales = dSfull.get();
                gpc0.w8a8_act_mode = si::W8A8ActMode::StaticPerTensor; gpc0.a_static_scale = stat_sc;
                gpc0.a_scale_policy_id = si::w8a8_scale_policy_id(gpc0.w8a8_act_mode, stat_sc);
                si::GemmParams gpc1 = gpc0; gpc1.beta = 1.0f;
                check(dev->op_gemm(st, *dAc0, *dBc0, *dC, gpc0).is_ok(), "tp2 col shard 0");
                check(dev->op_gemm(st, *dAc1, *dBc1, *dC, gpc1).is_ok(), "tp2 col shard 1");
                check(dev->synchronize().is_ok(), "tp2 col sync");
                std::vector<float> got_c(M * N);
                check(dev->copy_from_device(got_c.data(), *dC, 0, got_c.size() * 4).is_ok(), "tp2 col dl");
                check(max_abs_diff(got_c, ref_stat) < 2e-4f, "tp2 col-sharded W8A8 parity");
            }
            std::printf("  [OK] Stage 3.3 TP2 row-sharded & col-sharded W8A8 parity across %zu device(s)\n", native_devs.size());
        }

        // Section 4c: Stage 3.3 Mixed config_groups E2E (W8A8 attention + NVFP4 MLP in ONE checkpoint)
        {
            const auto mixed_dir = tmp / "mixed_w8a8_nvfp4";
            std::filesystem::create_directories(mixed_dir);
            {
                std::ofstream f(mixed_dir / "config.json");
                f << "{\n"
                  << "  \"model_type\": \"llama\",\n"
                  << "  \"architectures\": [\"LlamaForCausalLM\"],\n"
                  << "  \"vocab_size\": 32,\n"
                  << "  \"hidden_size\": 64,\n"
                  << "  \"intermediate_size\": 128,\n"
                  << "  \"num_hidden_layers\": 1,\n"
                  << "  \"num_attention_heads\": 2,\n"
                  << "  \"num_key_value_heads\": 1,\n"
                  << "  \"head_dim\": 32,\n"
                  << "  \"rms_norm_eps\": 1e-5,\n"
                  << "  \"rope_theta\": 10000.0,\n"
                  << "  \"quantization_config\": {\"quant_method\": \"compressed-tensors\", \"format\": \"mixed-quantized\", \"smoothing\": \"folded\"}\n"
                  << "}\n";
            }
            std::mt19937 rng_m(777u);
            std::uniform_real_distribution<float> df(-0.35f, 0.35f), dsc(0.005f, 0.025f);
            std::uniform_int_distribution<int> di8(-120, 120);
            std::uniform_int_distribution<int> du8(0, 255);
            std::vector<StTensorSpec> specs;
            auto add_f32 = [&](const std::string& nm, std::vector<int64_t> sh, bool ones) {
                std::size_t n = 1; for (auto v : sh) n *= static_cast<std::size_t>(v);
                std::vector<float> v(n, 1.0f);
                if (!ones) for (float& x : v) x = df(rng_m);
                specs.push_back({nm, "F32", sh, f32_bytes(v)});
            };
            auto add_w8 = [&](const std::string& pfx, uint32_t N, uint32_t K) {
                std::vector<uint8_t> wb(N * K);
                for (uint8_t& b : wb) b = static_cast<uint8_t>(static_cast<int8_t>(di8(rng_m)));
                std::vector<float> sc(N); for (float& s : sc) s = dsc(rng_m);
                specs.push_back({pfx + ".weight", "I8", {N, K}, std::move(wb)});
                specs.push_back({pfx + ".weight_scale", "F32", {N}, f32_bytes(sc)});
            };
            auto add_nv4 = [&](const std::string& pfx, uint32_t N, uint32_t K) {
                std::vector<uint8_t> pk(N * (K / 2u));
                for (uint8_t& b : pk) b = static_cast<uint8_t>(du8(rng_m));
                // Valid positive E4M3FN scales (0x38 = 1.0f, 0x34 = 0.75f, 0x30 = 0.5f)
                static constexpr uint8_t kSc[4] = {0x30u, 0x34u, 0x38u, 0x3Cu};
                std::vector<uint8_t> sc(N * (K / 16u));
                for (std::size_t i = 0; i < sc.size(); ++i) sc[i] = kSc[i & 3u];
                std::vector<float> sc2 = {0.02f};
                specs.push_back({pfx + ".weight_packed", "U8", {N, K / 2u}, std::move(pk)});
                specs.push_back({pfx + ".weight_scale", "F8_E4M3", {N, K / 16u}, std::move(sc)});
                specs.push_back({pfx + ".weight_scale_2", "F32", {1}, f32_bytes(sc2)});
            };
            add_f32("model.embed_tokens.weight", {32, 64}, false);
            add_f32("model.norm.weight", {64}, true);
            add_f32("lm_head.weight", {32, 64}, false);
            add_f32("model.layers.0.input_layernorm.weight", {64}, true);
            add_f32("model.layers.0.post_attention_layernorm.weight", {64}, true);
            // W8A8 Attention
            add_w8("model.layers.0.self_attn.q_proj", 64, 64);
            add_w8("model.layers.0.self_attn.k_proj", 32, 64);
            add_w8("model.layers.0.self_attn.v_proj", 32, 64);
            add_w8("model.layers.0.self_attn.o_proj", 64, 64);
            // NVFP4 MLP
            add_nv4("model.layers.0.mlp.gate_proj", 128, 64);
            add_nv4("model.layers.0.mlp.up_proj", 128, 64);
            add_nv4("model.layers.0.mlp.down_proj", 64, 128);
            write_safetensors(mixed_dir / "model.safetensors", specs);

            auto ar_m = si::load_model_archive(mixed_dir.string());
            check(ar_m.is_ok(), "mixed W8A8+NVFP4 archive load");
            if (ar_m) {
                auto m_cpu_m = load_on(cpu, **ar_m);
                auto m_cpu_m2 = load_on(cpu, **ar_m);
                auto rep_self = si::evaluate_model_kld(**m_cpu_m, **m_cpu_m2, toks, kopts);
                check(rep_self.is_ok() && rep_self->prefill.max_kl < 1e-6 && rep_self->forced_decode.max_kl < 1e-6,
                      "mixed W8A8+NVFP4 CPU self-KLD == 0");
                const auto& st_c = (*m_cpu_m2)->stats();
                check(st_c.gemm_native_w8a8 > 0 && (st_c.gemm_native_nvfp4_w4a8 > 0 || st_c.gemm_native_nvfp4_w4a16 > 0) &&
                      st_c.gemm_f16_compat_fallback == 0,
                      "mixed W8A8+NVFP4 CPU telemetry asserts BOTH native_w8a8 & native_nvfp4 with f16_compat==0");
                for (si::Device* d : native_devs) {
                    if (d == cpu) continue;
                    auto m_gpu_m = load_on(d, **ar_m);
                    auto rep_gm = si::evaluate_model_kld(**m_cpu_m, **m_gpu_m, toks, kopts);
                    check(rep_gm.is_ok(), "mixed W8A8+NVFP4 cross-device KLD");
                    if (rep_gm) {
                        const auto& sg = (*m_gpu_m)->stats();
                        std::printf("  [OK] Stage 3.3 Mixed W8A8+NVFP4 cpu:0 vs %-10s prefill_max_kl=%.6f decode_max_kl=%.6f (w8a8=%llu nv4=%llu)\n",
                                    d->info().id.c_str(), rep_gm->prefill.max_kl, rep_gm->forced_decode.max_kl,
                                    static_cast<unsigned long long>(sg.gemm_native_w8a8),
                                    static_cast<unsigned long long>(sg.gemm_native_nvfp4_w4a4 + sg.gemm_native_nvfp4_w4a16));
                        check(rep_gm->prefill.max_kl < 5e-3 && rep_gm->forced_decode.max_kl < 5e-3,
                              "mixed W8A8+NVFP4 cross-device KLD < 5e-3");
                        check(sg.gemm_native_w8a8 > 0 && (sg.gemm_native_nvfp4_w4a4 + sg.gemm_native_nvfp4_w4a16) > 0 &&
                              sg.gemm_f16_compat_fallback == 0,
                              "mixed W8A8+NVFP4 GPU telemetry asserts BOTH native_w8a8 & native_nvfp4");
                    }
                }
            }
        }

        std::filesystem::remove_all(tmp);
    }

    if (g_fails == 0) {
        std::printf("[PASS] test_smoothquant_w8a8\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_smoothquant_w8a8 had %d failures\n", g_fails);
    return 1;
}
