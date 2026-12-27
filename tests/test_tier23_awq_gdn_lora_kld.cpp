#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "arch/transformer.h"
#include "hal/registry.h"
#include "model/safetensors.h"
#include "plan/planner.h"
#include "runtime/gdn.h"
#include "runtime/kld.h"
#include "runtime/lora.h"
#include "smoothinfer/quant.h"

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fail;
    }
}

struct StTensorSpec {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

void write_safetensors(const std::filesystem::path& path, const std::vector<StTensorSpec>& tensors) {
    std::string hdr = "{";
    std::size_t off = 0;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        if (i > 0) hdr += ",";
        const auto& t = tensors[i];
        hdr += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (std::size_t d = 0; d < t.shape.size(); ++d) {
            if (d > 0) hdr += ",";
            hdr += std::to_string(t.shape[d]);
        }
        const std::size_t end = off + t.bytes.size();
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
        off = end;
    }
    hdr += "}";

    std::ofstream f(path, std::ios::binary);
    const uint64_t hlen = hdr.size();
    f.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& t : tensors) {
        f.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
    }
}

template <typename T>
std::vector<uint8_t> to_bytes(const std::vector<T>& v) {
    std::vector<uint8_t> out(v.size() * sizeof(T));
    if (!out.empty()) std::memcpy(out.data(), v.data(), out.size());
    return out;
}

} // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "si_test_tier23";
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);

    // ------------------------------------------------------------------
    // 1. Direct Blockwise FP8, AWQ, and GPTQ Safetensors Unpacking
    // ------------------------------------------------------------------
    {
        // 1a. Blockwise FP8 (N=16, K=16, weight_block_size=[8, 8])
        const fs::path fp8_dir = tmp_dir / "fp8";
        fs::create_directories(fp8_dir);
        {
            std::ofstream cfg(fp8_dir / "config.json");
            cfg << R"({"model_type":"qwen3","vocab_size":32,"hidden_size":16,"intermediate_size":32,
                       "num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,
                       "quantization_config":{"quant_method":"fp8","weight_block_size":[8,8]}})";
        }
        std::vector<uint8_t> w_fp8(16 * 16);
        std::vector<float> s_inv = {2.0f, 0.5f, 1.5f, 3.0f};
        for (int r = 0; r < 16; ++r) {
            for (int c = 0; c < 16; ++c) {
                w_fp8[r * 16 + c] = si::f32_to_fp8_e4m3(0.5f);
            }
        }
        write_safetensors(fp8_dir / "model.safetensors", {
            {"model.layers.0.self_attn.q_proj.weight", "F8_E4M3", {16, 16}, w_fp8},
            {"model.layers.0.self_attn.q_proj.weight_scale_inv", "F32", {2, 2}, to_bytes(s_inv)},
        });
        auto ar = si::load_safetensors(fp8_dir.string());
        check(static_cast<bool>(ar), "load blockwise FP8 safetensors");
        const auto* wt = (*ar)->find_tensor("model.layers.0.self_attn.q_proj.weight");
        check(wt != nullptr && wt->dtype == si::DType::F16, "FP8 unpacked to F16");
        std::vector<float> vals(16 * 16);
        si::dequantize_row(wt->dtype, wt->data, vals.data(), 16 * 16);
        // Block (0,0) = 0.5 * 2.0 = 1.0; Block (1,1) = 0.5 * 3.0 = 1.5
        check(std::fabs(vals[0] - 1.0f) < 1e-3f, "FP8 block (0,0) scale applied");
        check(std::fabs(vals[15 * 16 + 15] - 1.5f) < 1e-3f, "FP8 block (1,1) scale applied");
        std::printf("  [Blockwise FP8] unpacked val(0,0)=%.3f val(15,15)=%.3f OK\n", vals[0], vals[255]);

        // 1b. AWQ INT4 (K=32, N=16, group_size=16)
        const fs::path awq_dir = tmp_dir / "awq";
        fs::create_directories(awq_dir);
        {
            std::ofstream cfg(awq_dir / "config.json");
            cfg << R"({"model_type":"qwen3","vocab_size":32,"hidden_size":32,"intermediate_size":32,
                       "num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,
                       "quantization_config":{"quant_method":"awq","bits":4,"group_size":16}})";
        }
        // Real AutoAWQ GEMM packing: channel `sub` is packed into nibble kAwqPackShift[sub]
        static constexpr uint32_t kAwqOrder[8] = {0, 4, 1, 5, 2, 6, 3, 7};
        std::vector<uint32_t> qweight(32 * 2, 0u);  // [K=32, N/8=2]
        std::vector<uint32_t> qzeros(2 * 2, 0u);    // [K/16=2, N/8=2]
        std::vector<uint16_t> scales(2 * 16);       // [2, 16] F16
        for (uint32_t g = 0; g < 2; ++g) {
            for (uint32_t n = 0; n < 16; ++n) {
                scales[g * 16 + n] = si::f32_to_f16(0.25f);
                qzeros[g * 2 + (n >> 3)] |= (4u << (kAwqOrder[n & 7u] * 4u));
            }
        }
        for (uint32_t k = 0; k < 32; ++k) {
            for (uint32_t n = 0; n < 16; ++n) {
                const uint32_t q = (n + k) % 10u + 2u;  // in [2..11]
                qweight[k * 2 + (n >> 3)] |= (q << (kAwqOrder[n & 7u] * 4u));
            }
        }
        write_safetensors(awq_dir / "model.safetensors", {
            {"model.layers.0.self_attn.q_proj.qweight", "I32", {32, 2}, to_bytes(qweight)},
            {"model.layers.0.self_attn.q_proj.qzeros",  "I32", {2, 2},  to_bytes(qzeros)},
            {"model.layers.0.self_attn.q_proj.scales",  "F16", {2, 16}, to_bytes(scales)},
        });
        auto awq_ar = si::load_safetensors(awq_dir.string());
        check(static_cast<bool>(awq_ar), "load AWQ safetensors");
        const auto* awq_w = (*awq_ar)->find_tensor("model.layers.0.self_attn.q_proj.weight");
        check(awq_w != nullptr && awq_w->shape.size() == 2 && awq_w->shape[0] == 16 && awq_w->shape[1] == 32,
              "AWQ unpacked shape [16, 32]");
        std::vector<float> awq_f(16 * 32);
        si::dequantize_row(awq_w->dtype, awq_w->data, awq_f.data(), 16 * 32);
        float max_awq_err = 0.0f;
        for (uint32_t n = 0; n < 16; ++n) {
            for (uint32_t k = 0; k < 32; ++k) {
                const float exp_v = static_cast<float>(static_cast<int>((n + k) % 10u + 2u) - 4) * 0.25f;
                max_awq_err = std::max(max_awq_err, std::fabs(awq_f[n * 32 + k] - exp_v));
            }
        }
        std::printf("  [AWQ INT4]      max_unpack_err=%.6f OK\n", max_awq_err);
        check(max_awq_err < 1e-3f, "AWQ exact unpack");

        // 1c. GPTQ INT4 (K=32, N=16, group_size=16)
        const fs::path gptq_dir = tmp_dir / "gptq";
        fs::create_directories(gptq_dir);
        {
            std::ofstream cfg(gptq_dir / "config.json");
            cfg << R"({"model_type":"llama","vocab_size":32,"hidden_size":32,"intermediate_size":32,
                       "num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,
                       "quantization_config":{"quant_method":"gptq","bits":4,"group_size":16,"sym":false}})";
        }
        std::vector<uint32_t> g_qw(4 * 16, 0u);  // [K/8=4, N=16]
        std::vector<uint32_t> g_qz(2 * 2, 0u);   // [K/16=2, N/8=2], stored as zero-1 (=5 -> zero=6)
        for (uint32_t g = 0; g < 2; ++g) {
            for (uint32_t n = 0; n < 16; ++n) {
                g_qz[g * 2 + (n >> 3)] |= (5u << ((n & 7u) * 4u));
            }
        }
        for (uint32_t k = 0; k < 32; ++k) {
            for (uint32_t n = 0; n < 16; ++n) {
                const uint32_t q = (k * 3u + n) % 16u;
                g_qw[(k >> 3) * 16 + n] |= (q << ((k & 7u) * 4u));
            }
        }
        write_safetensors(gptq_dir / "model.safetensors", {
            {"model.layers.0.self_attn.q_proj.qweight", "I32", {4, 16}, to_bytes(g_qw)},
            {"model.layers.0.self_attn.q_proj.qzeros",  "I32", {2, 2},  to_bytes(g_qz)},
            {"model.layers.0.self_attn.q_proj.scales",  "F16", {2, 16}, to_bytes(scales)},
        });
        auto gptq_ar = si::load_safetensors(gptq_dir.string());
        check(static_cast<bool>(gptq_ar), "load GPTQ safetensors");
        const auto* gptq_w = (*gptq_ar)->find_tensor("model.layers.0.self_attn.q_proj.weight");
        check(gptq_w != nullptr && gptq_w->shape[0] == 16 && gptq_w->shape[1] == 32, "GPTQ unpacked shape");
        std::vector<float> gptq_f(16 * 32);
        si::dequantize_row(gptq_w->dtype, gptq_w->data, gptq_f.data(), 16 * 32);
        float max_gptq_err = 0.0f;
        for (uint32_t n = 0; n < 16; ++n) {
            for (uint32_t k = 0; k < 32; ++k) {
                const float exp_v = static_cast<float>(static_cast<int>((k * 3u + n) % 16u) - 6) * 0.25f;
                max_gptq_err = std::max(max_gptq_err, std::fabs(gptq_f[n * 32 + k] - exp_v));
            }
        }
        std::printf("  [GPTQ INT4]     max_unpack_err=%.6f OK\n", max_gptq_err);
        check(max_gptq_err < 1e-3f, "GPTQ exact unpack");
    }

    // ------------------------------------------------------------------
    // 2. Hybrid Linear-Attention / SSM (Gated DeltaNet GDN):
    //    Verify multi-token prefill equals sequential single-token decode!
    // ------------------------------------------------------------------
    {
        constexpr uint32_t nk = 2, nv = 4, hk = 8, hv = 8, W = 4, T = 5;
        constexpr uint32_t conv_d = 2 * nk * hk + nv * hv;
        std::vector<float> qkv(T * conv_d), cw(conv_d * W), alpha(T * nv), beta(T * nv), z(T * nv * hv);
        std::vector<float> alog(nv, -1.0f), dtb(nv, 0.2f), nw(hv, 1.0f);
        for (std::size_t i = 0; i < qkv.size(); ++i) qkv[i] = std::sin(static_cast<float>(i) * 0.17f);
        for (std::size_t i = 0; i < cw.size(); ++i) cw[i] = 0.25f + 0.1f * std::cos(static_cast<float>(i));
        for (std::size_t i = 0; i < alpha.size(); ++i) alpha[i] = 0.1f * std::sin(static_cast<float>(i));
        for (std::size_t i = 0; i < beta.size(); ++i) beta[i] = 0.3f * std::cos(static_cast<float>(i));
        for (std::size_t i = 0; i < z.size(); ++i) z[i] = 0.5f * std::sin(static_cast<float>(i) * 0.11f);

        si::GdnLayerState st_batch, st_step;
        st_batch.init(conv_d, W, nk, nv, hk, hv);
        st_step.init(conv_d, W, nk, nv, hk, hv);

        std::vector<float> out_batch(T * nv * hv);
        si::GdnStepInputs in_b{T, qkv.data(), cw.data(), nullptr, alpha.data(), alog.data(),
                               dtb.data(), beta.data(), z.data(), nw.data(), 1e-6f};
        si::gdn_step_f32(st_batch, in_b, out_batch.data());

        std::vector<float> out_step(T * nv * hv);
        for (uint32_t t = 0; t < T; ++t) {
            si::GdnStepInputs in_1{1, qkv.data() + t * conv_d, cw.data(), nullptr,
                                   alpha.data() + t * nv, alog.data(), dtb.data(),
                                   beta.data() + t * nv, z.data() + t * nv * hv, nw.data(), 1e-6f};
            si::gdn_step_f32(st_step, in_1, out_step.data() + t * nv * hv);
        }

        float max_gdn_diff = 0.0f;
        for (std::size_t i = 0; i < out_batch.size(); ++i) {
            check(std::isfinite(out_batch[i]), "GDN output finite");
            max_gdn_diff = std::max(max_gdn_diff, std::fabs(out_batch[i] - out_step[i]));
        }
        std::printf("  [GDN DeltaNet]  batch_vs_step_diff=%.7f OK\n", max_gdn_diff);
        check(max_gdn_diff < 1e-6f, "GDN batch vs step equivalence");
    }

    // ------------------------------------------------------------------
    // 3. Hot-Swappable Runtime LoRA Adapter (PEFT Safetensors loading + exact delta)
    // ------------------------------------------------------------------
    {
        const fs::path lora_dir = tmp_dir / "lora";
        fs::create_directories(lora_dir);
        {
            std::ofstream cfg(lora_dir / "adapter_config.json");
            cfg << R"({"r":4,"lora_alpha":8.0})";  // scale = 8.0 / 4 = 2.0
        }
        std::vector<float> a_mat(4 * 16, 0.25f);  // [rank=4, K=16]
        std::vector<float> b_mat(16 * 4, 0.5f);   // [N=16, rank=4]
        write_safetensors(lora_dir / "adapter_model.safetensors", {
            {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", "F32", {4, 16}, to_bytes(a_mat)},
            {"base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight", "F32", {16, 4}, to_bytes(b_mat)},
        });
        auto lora_or = si::LoraAdapter::load(lora_dir.string());
        check(static_cast<bool>(lora_or), "LoraAdapter::load");
        check((*lora_or)->num_targets() == 1, "LoRA loaded 1 target");
        check(si::LoraAdapter::canonical_target_name("blk.0.attn_q.weight") == "layers.0.q_proj",
              "GGUF -> canonical LoRA target name");
        check(si::LoraAdapter::canonical_target_name("model.layers.0.self_attn.q_proj.weight") == "layers.0.q_proj",
              "HF -> canonical LoRA target name");

        si::DeviceRegistry reg;
        check(reg.discover().is_ok(), "discover devices");
        si::Device* cpu = reg.find_device("cpu:0");
        auto dp_or = (*lora_or)->get_for_device(*cpu, "layers.0.q_proj");
        check(dp_or && *dp_or != nullptr && (*dp_or)->rank == 4 && std::fabs((*dp_or)->scale - 2.0f) < 1e-5f,
              "LoRA uploaded to device with scale=2.0");

        // Verify delta math: x=[1..1] (16 ones) -> A @ x = [4,4,4,4] -> B @ (A @ x) = [8..8] -> * scale(2) = 16.0
        auto x_b = *cpu->allocate(16 * sizeof(float));
        auto t_b = *cpu->allocate(4 * sizeof(float));
        auto y_b = *cpu->allocate(16 * sizeof(float));
        std::vector<float> ones(16, 1.0f), zeros(16, 0.0f), out(16);
        check(cpu->copy_to_device(*x_b, 0, ones.data(), x_b->size_bytes()).is_ok(), "up x");
        check(cpu->copy_to_device(*y_b, 0, zeros.data(), y_b->size_bytes()).is_ok(), "zero y");
        check(cpu->op_gemm(cpu->default_stream(), *x_b, *(*dp_or)->a_buf, *t_b,
                           {.M = 1, .N = 4, .K = 16, .trans_b = true}).is_ok(), "lora A gemm");
        check(cpu->op_gemm(cpu->default_stream(), *t_b, *(*dp_or)->b_buf, *y_b,
                           {.M = 1, .N = 16, .K = 4, .trans_b = true, .alpha = (*dp_or)->scale, .beta = 1.0f}).is_ok(),
              "lora B gemm");
        check(cpu->copy_from_device(out.data(), *y_b, 0, y_b->size_bytes()).is_ok(), "dl y");
        check(std::fabs(out[0] - 16.0f) < 1e-4f, "LoRA delta exact value == 16.0");
        std::printf("  [Runtime LoRA]  delta_out[0]=%.4f (expected 16.0) OK\n", out[0]);
    }

    // ------------------------------------------------------------------
    // 4. KLD & Perplexity Evaluator
    // ------------------------------------------------------------------
    {
        std::vector<std::vector<float>> ref = {{2.0f, 0.5f, -1.0f, 0.0f}, {-0.5f, 3.0f, 1.0f, 0.2f}};
        std::vector<std::vector<float>> pert = {{1.7f, 0.7f, -0.8f, 0.1f}, {-0.4f, 2.5f, 1.3f, 0.2f}};
        const int32_t targets[2] = {0, 1};

        auto s_id = si::compute_kld_summary(ref, ref, targets);
        check(s_id.positions == 2, "KLD positions == 2");
        check(s_id.mean_kl < 1e-12 && s_id.max_kl < 1e-12, "identical logits -> 0.0 KLD");
        check(std::fabs(s_id.top1_agreement - 1.0) < 1e-12, "identical top1 == 100%");
        check(std::fabs(s_id.ppl_ratio - 1.0) < 1e-12, "identical ppl_ratio == 1.0");

        auto s_pt = si::compute_kld_summary(ref, pert, targets);
        check(s_pt.mean_kl > 0.001 && s_pt.mean_kl < 0.2, "perturbed logits -> positive finite KLD");
        check(s_pt.ppl_cand > s_pt.ppl_ref, "perturbed logits increase perplexity");
        std::printf("  [KLD Eval]      ident_kl=%.8f  pert_kl=%.5f  ppl_ratio=%.4f OK\n",
                    s_id.mean_kl, s_pt.mean_kl, s_pt.ppl_ratio);
    }

    fs::remove_all(tmp_dir);

    if (g_fail == 0) {
        std::printf("[PASS] test_tier23_awq_gdn_lora_kld\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_tier23_awq_gdn_lora_kld had %d failures\n", g_fail);
    return 1;
}
