#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <vector>

#include "arch/transformer.h"
#include "comm/comm_group.h"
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

void write_dense_safetensors(const fs::path& dir, const si::ModelConfig& cfg) {
    fs::create_directories(dir);
    {
        std::ofstream f(dir / "config.json");
        f << "{"
          << "\"model_type\":\"qwen3\","
          << "\"vocab_size\":" << cfg.vocab_size << ","
          << "\"hidden_size\":" << cfg.hidden_size << ","
          << "\"intermediate_size\":" << cfg.intermediate_size << ","
          << "\"num_hidden_layers\":" << cfg.num_layers << ","
          << "\"num_attention_heads\":" << cfg.num_heads << ","
          << "\"num_key_value_heads\":" << cfg.num_kv_heads << ","
          << "\"head_dim\":" << cfg.head_dim << ","
          << "\"rms_norm_eps\":" << cfg.rms_norm_eps << ","
          << "\"rope_theta\":" << cfg.rope_theta << ","
          << "\"tie_word_embeddings\":false"
          << "}";
    }

    std::mt19937 rng(31415);
    std::uniform_real_distribution<float> d(-0.15f, 0.15f);

    struct TW { std::string name; std::vector<int64_t> shape; std::vector<uint8_t> bytes; bool is_f32; };
    std::vector<TW> tws;
    auto add_bf16 = [&](const std::string& n, std::vector<int64_t> s) {
        std::size_t cnt = 1;
        for (auto x : s) cnt *= static_cast<std::size_t>(x);
        std::vector<uint16_t> v(cnt);
        for (auto& x : v) x = si::f32_to_bf16(d(rng));
        std::vector<uint8_t> b(cnt * 2);
        std::memcpy(b.data(), v.data(), b.size());
        tws.push_back({n, std::move(s), std::move(b), false});
    };
    auto add_norm = [&](const std::string& n, uint32_t dim) {
        std::vector<float> v(dim, 1.0f);
        std::vector<uint8_t> b(dim * 4);
        std::memcpy(b.data(), v.data(), b.size());
        tws.push_back({n, {dim}, std::move(b), true});
    };

    const uint32_t H = cfg.hidden_size;
    const uint32_t Q = cfg.num_heads * cfg.head_dim;
    const uint32_t KV = cfg.num_kv_heads * cfg.head_dim;
    const uint32_t FF = cfg.intermediate_size;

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
        add_norm(p + "self_attn.q_norm.weight", cfg.head_dim);
        add_norm(p + "self_attn.k_norm.weight", cfg.head_dim);
        add_norm(p + "post_attention_layernorm.weight", H);
        add_bf16(p + "mlp.gate_proj.weight", {FF, H});
        add_bf16(p + "mlp.up_proj.weight", {FF, H});
        add_bf16(p + "mlp.down_proj.weight", {H, FF});
    }

    std::ostringstream hdr;
    hdr << "{";
    uint64_t off = 0;
    for (std::size_t i = 0; i < tws.size(); ++i) {
        if (i > 0) hdr << ",";
        hdr << "\"" << tws[i].name << "\":{\"dtype\":\"" << (tws[i].is_f32 ? "F32" : "BF16")
            << "\",\"shape\":[";
        for (std::size_t j = 0; j < tws[i].shape.size(); ++j) {
            if (j > 0) hdr << ",";
            hdr << tws[i].shape[j];
        }
        hdr << "],\"data_offsets\":[" << off << "," << (off + tws[i].bytes.size()) << "]}";
        off += tws[i].bytes.size();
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
    for (std::size_t i = 0; i < a.size(); ++i) md = std::max(md, std::fabs(a[i] - b[i]));
    return md;
}

} // namespace

int main() {
    si::DeviceRegistry reg;
    SI_CHECK(reg.discover().is_ok());

    si::Device* cpu = reg.find_device("cpu:0");
    si::Device* vk = reg.find_device("vulkan:0");
    SI_CHECK(cpu != nullptr);

    if (!vk) {
        std::cout << "SKIP test_comm_tp (needs >= 2 compute devices; only cpu:0 present)\n";
        return 0;
    }

    // 1. Verify CommGroup all_reduce_sum exactness + latency probe across vulkan:0 + cpu:0!
    {
        si::CommGroup comm({vk, cpu});
        const uint32_t count = 8192;
        std::vector<float> h0(count), h1(count);
        for (uint32_t i = 0; i < count; ++i) {
            h0[i] = static_cast<float>(i % 97) * 0.25f;
            h1[i] = static_cast<float>((i * 3) % 53) * -0.5f;
        }
        auto b0 = *vk->allocate(count * sizeof(float));
        auto b1 = *cpu->allocate(count * sizeof(float));
        SI_CHECK(vk->copy_to_device(*b0, 0, h0.data(), count * 4).is_ok());
        SI_CHECK(cpu->copy_to_device(*b1, 0, h1.data(), count * 4).is_ok());

        SI_CHECK(comm.all_reduce_sum({b0.get(), b1.get()}, count).is_ok());

        std::vector<float> r0(count), r1(count);
        SI_CHECK(vk->copy_from_device(r0.data(), *b0, 0, count * 4).is_ok());
        SI_CHECK(cpu->copy_from_device(r1.data(), *b1, 0, count * 4).is_ok());
        for (uint32_t i = 0; i < count; ++i) {
            const float expected = h0[i] + h1[i];
            SI_CHECK(std::fabs(r0[i] - expected) < 1e-5f);
            SI_CHECK(std::fabs(r1[i] - expected) < 1e-5f);
        }

        auto lat_or = comm.probe_all_reduce_us(4096, 5);
        SI_CHECK(lat_or.is_ok() && *lat_or >= 0.0);
        std::cout << "  [OK] CommGroup all_reduce_sum (vulkan:0 + cpu:0, 4096 f32) latency="
                  << *lat_or << " us\n";
    }

    // 2. Weighted Heterogeneous Tensor Parallelism (Hetero-TP) on 4-layer Qwen3 BF16 model:
    //    Test BOTH 50/50 AND Asymmetric 75/25 splits across Radeon 780M + AVX-512 CPU!
    const fs::path tmp_dir = fs::temp_directory_path() / "smoothinfer_test_comm_tp";
    fs::remove_all(tmp_dir);

    si::ModelConfig cfg{};
    cfg.arch = "qwen3";
    cfg.vocab_size = 64;
    cfg.hidden_size = 64;
    cfg.intermediate_size = 128;
    cfg.num_layers = 4;
    cfg.num_heads = 8;
    cfg.num_kv_heads = 4;
    cfg.head_dim = 16;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 1000000.0f;

    write_dense_safetensors(tmp_dir, cfg);
    auto ar = *si::load_model_archive(tmp_dir.string());

    const std::vector<int32_t> prompt = {1, 7, 15, 22, 4};

    // Oracle: Single-device CPU
    si::PlacementOptions single_opts{};
    single_opts.preserve_device_order = true;
    auto plan_cpu = *si::PlacementPlanner::plan(ar->config, {cpu}, single_opts);
    auto model_cpu = *si::TransformerModel::load(*ar, plan_cpu, 64);
    auto logits_cpu = *model_cpu->forward(prompt, 0);
    auto gen_cpu = *model_cpu->generate(prompt, 6, {.temperature = 0.0f});

    // Test both symmetric (50/50) and asymmetric weighted (75/25) Hetero-TP!
    const std::vector<std::pair<std::string, std::vector<double>>> splits = {
        {"50/50", {0.5, 0.5}},
        {"75/25", {0.75, 0.25}},
    };

    for (const auto& [label, ratios] : splits) {
        si::PlacementOptions tp_opts{};
        tp_opts.preserve_device_order = true;
        tp_opts.enable_hetero_tp = true;
        tp_opts.split_ratios = ratios;

        auto plan_tp = *si::PlacementPlanner::plan(ar->config, {vk, cpu}, tp_opts);
        std::cout << "  [Hetero-TP " << label << "]\n" << plan_tp.summary();
        SI_CHECK(plan_tp.layers[0].tp_shards.size() == 2);
        if (label == "75/25") {
            SI_CHECK(plan_tp.layers[0].tp_shards[0].kv_head_count == 3);
            SI_CHECK(plan_tp.layers[0].tp_shards[1].kv_head_count == 1);
            SI_CHECK(plan_tp.layers[0].tp_shards[0].ffn_count == 96);
            SI_CHECK(plan_tp.layers[0].tp_shards[1].ffn_count == 32);
        }

        auto model_tp = *si::TransformerModel::load(*ar, plan_tp, 64);
        auto logits_tp = *model_tp->forward(prompt, 0);
        SI_CHECK(model_tp->stats().all_reduce_collectives == cfg.num_layers * 2);
        auto gen_tp = *model_tp->generate(prompt, 6, {.temperature = 0.0f});

        const float diff = max_abs_diff(logits_cpu, logits_tp);
        std::cout << "  [Hetero-TP " << label << "] CPU oracle vs (780M+CPU) logit max_diff=" << diff
                  << " all_reduces=" << model_tp->stats().all_reduce_collectives << "\n";
        SI_CHECK(diff < 1e-3f);
        SI_CHECK(gen_tp == gen_cpu);
    }

    fs::remove_all(tmp_dir);
    std::cout << "PASS test_comm_tp\n";
    return 0;
}
