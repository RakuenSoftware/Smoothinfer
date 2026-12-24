#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <vector>

#include "arch/transformer.h"
#include "hal/registry.h"
#include "model/model_config.h"
#include "plan/planner.h"
#include "smoothinfer/quant.h"

#define SI_CHECK(cond)                                                              \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::cerr << "FAIL at " << __FILE__ << ":" << __LINE__ << ": " #cond    \
                      << "\n";                                                      \
            return 1;                                                               \
        }                                                                           \
    } while (0)

namespace {

namespace fs = std::filesystem;

struct TensorWrite {
    std::string name;
    si::DType dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

std::vector<uint8_t> make_weights_f32(std::size_t n, std::mt19937& rng, float scale) {
    std::uniform_real_distribution<float> d(-scale, scale);
    std::vector<float> f(n);
    for (auto& x : f) x = d(rng);
    std::vector<uint8_t> b(n * 4);
    std::memcpy(b.data(), f.data(), b.size());
    return b;
}

std::vector<uint8_t> make_ones_f32(std::size_t n) {
    std::vector<float> f(n, 1.0f);
    std::vector<uint8_t> b(n * 4);
    std::memcpy(b.data(), f.data(), b.size());
    return b;
}

std::vector<uint8_t> make_weights_bf16(std::size_t n, std::mt19937& rng, float scale) {
    std::uniform_real_distribution<float> d(-scale, scale);
    std::vector<uint16_t> h(n);
    for (auto& x : h) x = si::f32_to_bf16(d(rng));
    std::vector<uint8_t> b(n * 2);
    std::memcpy(b.data(), h.data(), b.size());
    return b;
}

std::vector<uint8_t> make_weights_q8_0(uint32_t rows, uint32_t cols, std::mt19937& rng, float scale) {
    std::uniform_real_distribution<float> d(-scale, scale);
    std::vector<float> row(cols);
    const std::size_t rb = si::dtype_nbytes(si::DType::Q8_0, cols);
    std::vector<uint8_t> b(rows * rb);
    for (uint32_t r = 0; r < rows; ++r) {
        for (auto& x : row) x = d(rng);
        si::quantize_row_q8_0(row.data(), b.data() + r * rb, cols);
    }
    return b;
}

// Writes a self-contained GGUF v3 file for a multi-layer Qwen3-style dense model with Q8_0 projections!
void write_dense_gguf(const fs::path& path, const si::ModelConfig& cfg) {
    std::mt19937 rng(777);
    std::vector<TensorWrite> tws;

    auto add_q8 = [&](const std::string& name, uint32_t rows, uint32_t cols) {
        tws.push_back({name, si::DType::Q8_0, {rows, cols}, make_weights_q8_0(rows, cols, rng, 0.15f)});
    };
    auto add_f32_1d = [&](const std::string& name, uint32_t cols, bool ones) {
        tws.push_back({name, si::DType::F32, {cols},
                       ones ? make_ones_f32(cols) : make_weights_f32(cols, rng, 0.05f)});
    };

    const uint32_t H = cfg.hidden_size;
    const uint32_t Q = cfg.num_heads * cfg.head_dim;
    const uint32_t KV = cfg.num_kv_heads * cfg.head_dim;
    const uint32_t FF = cfg.intermediate_size;

    add_q8("token_embd.weight", cfg.vocab_size, H);
    add_f32_1d("output_norm.weight", H, true);
    add_q8("output.weight", cfg.vocab_size, H);

    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32_1d(p + "attn_norm.weight", H, true);
        add_q8(p + "attn_q.weight", Q, H);
        add_q8(p + "attn_k.weight", KV, H);
        add_q8(p + "attn_v.weight", KV, H);
        add_q8(p + "attn_output.weight", H, Q);
        add_f32_1d(p + "attn_q_norm.weight", cfg.head_dim, true);
        add_f32_1d(p + "attn_k_norm.weight", cfg.head_dim, true);
        add_f32_1d(p + "ffn_norm.weight", H, true);
        add_q8(p + "ffn_gate.weight", FF, H);
        add_q8(p + "ffn_up.weight", FF, H);
        add_q8(p + "ffn_down.weight", H, FF);
    }

    std::vector<uint8_t> out;
    auto wu32 = [&](uint32_t v) { auto* p = reinterpret_cast<const uint8_t*>(&v); out.insert(out.end(), p, p + 4); };
    auto wu64 = [&](uint64_t v) { auto* p = reinterpret_cast<const uint8_t*>(&v); out.insert(out.end(), p, p + 8); };
    auto wf32 = [&](float v)    { auto* p = reinterpret_cast<const uint8_t*>(&v); out.insert(out.end(), p, p + 4); };
    auto wstr = [&](const std::string& s) { wu64(s.size()); out.insert(out.end(), s.begin(), s.end()); };
    auto kv_s = [&](const std::string& k, const std::string& v) { wstr(k); wu32(8); wstr(v); };
    auto kv_u = [&](const std::string& k, uint32_t v) { wstr(k); wu32(4); wu32(v); };
    auto kv_f = [&](const std::string& k, float v) { wstr(k); wu32(6); wf32(v); };

    wu32(0x46554747u);
    wu32(3u);
    wu64(tws.size());
    wu64(9u);
    kv_s("general.architecture", "qwen3");
    kv_u("qwen3.block_count", cfg.num_layers);
    kv_u("qwen3.embedding_length", cfg.hidden_size);
    kv_u("qwen3.feed_forward_length", cfg.intermediate_size);
    kv_u("qwen3.attention.head_count", cfg.num_heads);
    kv_u("qwen3.attention.head_count_kv", cfg.num_kv_heads);
    kv_u("qwen3.attention.key_length", cfg.head_dim);
    kv_f("qwen3.attention.layer_norm_rms_epsilon", cfg.rms_norm_eps);
    kv_f("qwen3.rope.freq_base", cfg.rope_theta);

    uint64_t off = 0;
    for (const auto& t : tws) {
        wstr(t.name);
        wu32(static_cast<uint32_t>(t.shape.size()));
        // GGUF stores innermost dim first!
        for (auto it = t.shape.rbegin(); it != t.shape.rend(); ++it) {
            wu64(static_cast<uint64_t>(*it));
        }
        wu32(t.dtype == si::DType::Q8_0 ? 8u : 0u);
        wu64(off);
        off += ((t.bytes.size() + 31) / 32) * 32;
    }
    while (out.size() % 32 != 0) out.push_back(0);
    for (const auto& t : tws) {
        out.insert(out.end(), t.bytes.begin(), t.bytes.end());
        while (out.size() % 32 != 0) out.push_back(0);
    }

    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
}

// Writes a self-contained HuggingFace Safetensors directory for a 4-layer Qwen3-MoE BF16 model!
void write_moe_safetensors(const fs::path& dir, const si::ModelConfig& cfg) {
    fs::create_directories(dir);
    {
        std::ofstream f(dir / "config.json");
        f << "{"
          << "\"model_type\":\"qwen3_moe\","
          << "\"vocab_size\":" << cfg.vocab_size << ","
          << "\"hidden_size\":" << cfg.hidden_size << ","
          << "\"intermediate_size\":" << cfg.intermediate_size << ","
          << "\"moe_intermediate_size\":" << cfg.moe_intermediate_size << ","
          << "\"num_hidden_layers\":" << cfg.num_layers << ","
          << "\"num_attention_heads\":" << cfg.num_heads << ","
          << "\"num_key_value_heads\":" << cfg.num_kv_heads << ","
          << "\"head_dim\":" << cfg.head_dim << ","
          << "\"num_experts\":" << cfg.num_experts << ","
          << "\"num_experts_per_tok\":" << cfg.num_experts_per_tok << ","
          << "\"rms_norm_eps\":" << cfg.rms_norm_eps << ","
          << "\"rope_theta\":" << cfg.rope_theta << ","
          << "\"tie_word_embeddings\":false"
          << "}";
    }

    std::mt19937 rng(999);
    std::vector<TensorWrite> tws;
    auto add_bf16 = [&](const std::string& name, std::vector<int64_t> shape) {
        std::size_t n = 1;
        for (auto d : shape) n *= static_cast<std::size_t>(d);
        tws.push_back({name, si::DType::BF16, std::move(shape), make_weights_bf16(n, rng, 0.15f)});
    };
    auto add_norm = [&](const std::string& name, uint32_t dim) {
        tws.push_back({name, si::DType::F32, {dim}, make_ones_f32(dim)});
    };

    const uint32_t H = cfg.hidden_size;
    const uint32_t Q = cfg.num_heads * cfg.head_dim;
    const uint32_t KV = cfg.num_kv_heads * cfg.head_dim;
    const uint32_t MFF = cfg.moe_intermediate_size;

    add_bf16("model.embed_tokens.weight", {cfg.vocab_size, H});
    add_norm("model.norm.weight", H);
    add_bf16("lm_head.weight", {cfg.vocab_size, H});

    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        add_norm(p + "input_layernorm.weight", H);
        add_bf16(p + "self_attn.q_proj.weight", {Q, H});
        add_bf16(p + "self_attn.k_proj.weight", {KV, H});
        add_bf16(p + "self_attn.v_proj.weight", {KV, H});
        add_bf16(p + "self_attn.o_proj.weight", {H, Q});
        add_norm(p + "post_attention_layernorm.weight", H);
        add_bf16(p + "mlp.gate.weight", {cfg.num_experts, H});
        for (uint32_t e = 0; e < cfg.num_experts; ++e) {
            const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
            add_bf16(ep + "gate_proj.weight", {MFF, H});
            add_bf16(ep + "up_proj.weight", {MFF, H});
            add_bf16(ep + "down_proj.weight", {H, MFF});
        }
    }

    std::ostringstream hdr;
    hdr << "{";
    uint64_t off = 0;
    for (std::size_t i = 0; i < tws.size(); ++i) {
        const auto& t = tws[i];
        if (i > 0) hdr << ",";
        hdr << "\"" << t.name << "\":{\"dtype\":\""
            << (t.dtype == si::DType::BF16 ? "BF16" : "F32") << "\",\"shape\":[";
        for (std::size_t d = 0; d < t.shape.size(); ++d) {
            if (d > 0) hdr << ",";
            hdr << t.shape[d];
        }
        hdr << "],\"data_offsets\":[" << off << "," << (off + t.bytes.size()) << "]}";
        off += t.bytes.size();
    }
    hdr << "}";

    const std::string hstr = hdr.str();
    const uint64_t hlen = hstr.size();
    std::ofstream f(dir / "model.safetensors", std::ios::binary);
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
    for (const auto& t : tws) {
        f.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
    }
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float md = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        md = std::max(md, std::fabs(a[i] - b[i]));
    }
    return md;
}

} // namespace

int main() {
    const fs::path tmp_dir = fs::temp_directory_path() / "smoothinfer_test_hetero";
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);

    si::DeviceRegistry reg;
    SI_CHECK(reg.discover().is_ok());
    si::Device* cpu = reg.find_device("cpu:0");
    si::Device* vk = reg.find_device("vulkan:0");
    SI_CHECK(cpu != nullptr);

    const std::vector<int32_t> prompt = {1, 5, 12, 3, 19};

    // =========================================================================
    // Test 1: 4-Layer Dense Qwen3-style GGUF (Q8_0 weights + GQA + QK-Norm)
    //         Compare Pure CPU vs Pure Vulkan vs Asymmetric PP (vulkan:0 + cpu:0)!
    // =========================================================================
    {
        si::ModelConfig cfg{};
        cfg.arch = "qwen3";
        cfg.vocab_size = 64;
        cfg.hidden_size = 64;
        cfg.intermediate_size = 128;
        cfg.num_layers = 4;
        cfg.num_heads = 4;
        cfg.num_kv_heads = 2;
        cfg.head_dim = 16;
        cfg.rms_norm_eps = 1e-6f;
        cfg.rope_theta = 1000000.0f;

        const fs::path gguf_path = tmp_dir / "qwen3_dense_q8.gguf";
        write_dense_gguf(gguf_path, cfg);

        auto ar_or = si::load_model_archive(gguf_path.string());
        SI_CHECK(ar_or.is_ok());
        const auto& ar = **ar_or;
        SI_CHECK(ar.config.has_qk_norm);

        // Mode A: Pure CPU oracle
        si::PlacementOptions single_opts{};
        single_opts.preserve_device_order = true;
        auto plan_cpu = *si::PlacementPlanner::plan(ar.config, {cpu}, single_opts);
        auto model_cpu = *si::TransformerModel::load(ar, plan_cpu, 64);
        auto logits_cpu = *model_cpu->forward(prompt, 0);
        auto gen_cpu = *model_cpu->generate(prompt, 6, {.temperature = 0.0f});
        SI_CHECK(gen_cpu.size() == 6);

        if (vk) {
            // Mode B: Pure Vulkan (Radeon 780M)
            auto plan_vk = *si::PlacementPlanner::plan(ar.config, {vk}, single_opts);
            auto model_vk = *si::TransformerModel::load(ar, plan_vk, 64);
            auto logits_vk = *model_vk->forward(prompt, 0);
            auto gen_vk = *model_vk->generate(prompt, 6, {.temperature = 0.0f});

            const float diff_vk = max_abs_diff(logits_cpu, logits_vk);
            std::cout << "  [Dense GGUF Q8_0] CPU vs Vulkan 780M logit max_diff=" << diff_vk << "\n";
            SI_CHECK(diff_vk < 1e-3f);
            SI_CHECK(gen_vk == gen_cpu);

            // Mode C: Heterogeneous Asymmetric PP (layers 0..1 on vulkan:0, layers 2..3 on cpu:0)
            si::PlacementOptions hetero_opts{};
            hetero_opts.preserve_device_order = true;
            hetero_opts.split_ratios = {0.5, 0.5};
            auto plan_hetero = *si::PlacementPlanner::plan(ar.config, {vk, cpu}, hetero_opts);
            std::cout << plan_hetero.summary();
            SI_CHECK(plan_hetero.cross_device_cuts == 1);
            SI_CHECK(plan_hetero.layers[0].attn_device == vk);
            SI_CHECK(plan_hetero.layers[3].attn_device == cpu);

            auto model_hetero = *si::TransformerModel::load(ar, plan_hetero, 64);
            auto logits_hetero = *model_hetero->forward(prompt, 0);
            SI_CHECK(model_hetero->stats().cross_device_transfers >= 1);
            auto gen_hetero = *model_hetero->generate(prompt, 6, {.temperature = 0.0f});
            SI_CHECK(model_hetero->stats().cross_device_transfers >= 6);

            const float diff_h = max_abs_diff(logits_cpu, logits_hetero);
            std::cout << "  [Dense GGUF Q8_0] CPU vs Hetero(780M+CPU) logit max_diff=" << diff_h
                      << " xfers=" << model_hetero->stats().cross_device_transfers << "\n";
            SI_CHECK(diff_h < 1e-3f);
            SI_CHECK(gen_hetero == gen_cpu);
        }
    }

    // =========================================================================
    // Test 2: 4-Layer Qwen3-MoE HuggingFace Safetensors (BF16, 4 experts, top-2)
    //         Compare Pure CPU vs Pure Vulkan vs Hybrid MoE + Asymmetric PP!
    // =========================================================================
    {
        si::ModelConfig cfg{};
        cfg.arch = "qwen3moe";
        cfg.vocab_size = 64;
        cfg.hidden_size = 64;
        cfg.intermediate_size = 96;
        cfg.moe_intermediate_size = 96;
        cfg.num_layers = 4;
        cfg.num_heads = 4;
        cfg.num_kv_heads = 2;
        cfg.head_dim = 16;
        cfg.num_experts = 4;
        cfg.num_experts_per_tok = 2;
        cfg.rms_norm_eps = 1e-6f;
        cfg.rope_theta = 1000000.0f;

        const fs::path moe_dir = tmp_dir / "qwen3_moe_bf16";
        write_moe_safetensors(moe_dir, cfg);

        auto ar_or = si::load_model_archive(moe_dir.string());
        SI_CHECK(ar_or.is_ok());
        const auto& ar = **ar_or;
        SI_CHECK(ar.config.is_moe());

        si::PlacementOptions single_opts{};
        single_opts.preserve_device_order = true;
        auto plan_cpu = *si::PlacementPlanner::plan(ar.config, {cpu}, single_opts);
        auto model_cpu = *si::TransformerModel::load(ar, plan_cpu, 64);
        auto logits_cpu = *model_cpu->forward(prompt, 0);
        auto gen_cpu = *model_cpu->generate(prompt, 6, {.temperature = 0.0f});

        if (vk) {
            auto plan_vk = *si::PlacementPlanner::plan(ar.config, {vk}, single_opts);
            auto model_vk = *si::TransformerModel::load(ar, plan_vk, 64);
            auto logits_vk = *model_vk->forward(prompt, 0);
            auto gen_vk = *model_vk->generate(prompt, 6, {.temperature = 0.0f});

            const float diff_vk = max_abs_diff(logits_cpu, logits_vk);
            std::cout << "  [MoE Safetensors BF16] CPU vs Vulkan 780M logit max_diff=" << diff_vk << "\n";
            SI_CHECK(diff_vk < 1e-3f);
            SI_CHECK(gen_vk == gen_cpu);

            // Mode C: Heterogeneous Asymmetric PP + Per-Expert MoE split across vulkan:0 + cpu:0!
            si::PlacementOptions hetero_opts{};
            hetero_opts.preserve_device_order = true;
            hetero_opts.split_ratios = {0.5, 0.5};
            hetero_opts.enable_hybrid_moe = true;
            auto plan_hetero = *si::PlacementPlanner::plan(ar.config, {vk, cpu}, hetero_opts);
            std::cout << plan_hetero.summary();
            SI_CHECK(plan_hetero.layers[0].expert_devices[0] == vk);
            SI_CHECK(plan_hetero.layers[0].expert_devices[3] == cpu);

            auto model_hetero = *si::TransformerModel::load(ar, plan_hetero, 64);
            auto logits_hetero = *model_hetero->forward(prompt, 0);
            auto gen_hetero = *model_hetero->generate(prompt, 6, {.temperature = 0.0f});

            const float diff_h = max_abs_diff(logits_cpu, logits_hetero);
            std::cout << "  [MoE Safetensors BF16] CPU vs HybridMoE(780M+CPU) logit max_diff=" << diff_h
                      << " experts_dispatched=" << model_hetero->stats().moe_expert_dispatches
                      << " xfers=" << model_hetero->stats().cross_device_transfers << "\n";
            SI_CHECK(diff_h < 1e-3f);
            SI_CHECK(gen_hetero == gen_cpu);
        }
    }

    fs::remove_all(tmp_dir);
    std::cout << "PASS test_hetero_transformer\n";
    return 0;
}
