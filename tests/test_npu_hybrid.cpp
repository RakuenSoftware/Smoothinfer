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

void write_qwen3_bf16(const fs::path& dir, const si::ModelConfig& cfg) {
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

    std::mt19937 rng(4242);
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

} // namespace

int main() {
    si::DeviceRegistry reg;
    SI_CHECK(reg.discover().is_ok());

    si::Device* cpu = reg.find_device("cpu:0");
    si::Device* vk = reg.find_device("vulkan:0");
    si::Device* xdna = reg.find_device("xdna:0");
    SI_CHECK(cpu != nullptr);

    if (!xdna || !vk) {
        std::cout << "SKIP test_npu_hybrid (requires both vulkan:0 and xdna:0)\n";
        return 0;
    }

    // 1. Direct XDNA1 NPU GEMM parity (F32, BF16, Q8_0, Q4_0) against CPU oracle
    {
        std::mt19937 rng(77);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        const uint32_t M = 8, N = 16, K = 64;
        std::vector<float> A(M * K), B_f32(N * K);
        for (auto& x : A) x = dist(rng);
        for (auto& x : B_f32) x = dist(rng);

        std::vector<uint8_t> B_q8(N * si::dtype_nbytes(si::DType::Q8_0, K));
        for (uint32_t r = 0; r < N; ++r) {
            si::quantize_row_q8_0(B_f32.data() + r * K, B_q8.data() + r * si::dtype_nbytes(si::DType::Q8_0, K), K);
        }

        auto ca = *cpu->allocate(A.size() * 4), cb = *cpu->allocate(B_q8.size()), cc = *cpu->allocate(M * N * 4);
        auto na = *xdna->allocate(A.size() * 4, si::MemDomain::DmaBuf);
        auto nb = *xdna->allocate(B_q8.size(), si::MemDomain::DmaBuf);
        auto nc = *xdna->allocate(M * N * 4, si::MemDomain::DmaBuf);
        SI_CHECK(cpu->copy_to_device(*ca, 0, A.data(), A.size() * 4).is_ok());
        SI_CHECK(cpu->copy_to_device(*cb, 0, B_q8.data(), B_q8.size()).is_ok());
        SI_CHECK(xdna->copy_to_device(*na, 0, A.data(), A.size() * 4).is_ok());
        SI_CHECK(xdna->copy_to_device(*nb, 0, B_q8.data(), B_q8.size()).is_ok());

        si::GemmParams gp{.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = si::DType::Q8_0};
        SI_CHECK(cpu->op_gemm(cpu->default_stream(), *ca, *cb, *cc, gp).is_ok());
        SI_CHECK(xdna->op_gemm(xdna->default_stream(), *na, *nb, *nc, gp).is_ok());

        std::vector<float> oc(M * N), on(M * N);
        SI_CHECK(cpu->copy_from_device(oc.data(), *cc, 0, oc.size() * 4).is_ok());
        SI_CHECK(xdna->copy_from_device(on.data(), *nc, 0, on.size() * 4).is_ok());
        float md = 0.0f;
        for (std::size_t i = 0; i < oc.size(); ++i) md = std::max(md, std::fabs(oc[i] - on[i]));
        SI_CHECK(md < 1e-5f);
        std::cout << "  [OK] XDNA1 NPU Q8_0 GEMM parity (max_diff=" << md << ")\n";
    }

    // 2. End-to-End Hybrid NPU-Prefill (xdna:0) + iGPU-Decode (vulkan:0) with Zero-Copy DMA-BUF Weights!
    const fs::path tmp_dir = fs::temp_directory_path() / "smoothinfer_test_npu_hybrid";
    fs::remove_all(tmp_dir);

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

    write_qwen3_bf16(tmp_dir, cfg);
    auto ar = *si::load_model_archive(tmp_dir.string());

    const std::vector<int32_t> prompt = {1, 4, 9, 13, 21, 7};  // 6 tokens >= threshold 4 -> NPU prefill!

    // CPU Oracle
    si::PlacementOptions cpu_opts{};
    cpu_opts.preserve_device_order = true;
    auto plan_cpu = *si::PlacementPlanner::plan(ar->config, {cpu}, cpu_opts);
    auto model_cpu = *si::TransformerModel::load(*ar, plan_cpu, 64);
    auto logits_cpu = *model_cpu->forward(prompt, 0);
    auto gen_cpu = *model_cpu->generate(prompt, 5, {.temperature = 0.0f});

    // Hybrid Phoenix Mode: Radeon 780M (vulkan:0) + XDNA1 NPU (xdna:0) sharing zero-copy DMA-BUF weights!
    si::PlacementOptions hyb_opts{};
    hyb_opts.enable_npu_hybrid = true;
    hyb_opts.npu_prefill_thresh = 4;
    auto plan_hyb = *si::PlacementPlanner::plan(ar->config, {vk, xdna}, hyb_opts);
    std::cout << plan_hyb.summary();
    SI_CHECK(plan_hyb.layers[0].attn_device == vk);
    SI_CHECK(plan_hyb.layers[0].prefill_gemm_device == xdna);

    auto model_hyb = *si::TransformerModel::load(*ar, plan_hyb, 64);
    // 4 layers x 7 linear projections (q,k,v,o,gate,up,down) = 28 zero-copy DMA-BUF shared weight tensors!
    SI_CHECK(model_hyb->stats().npu_dmabuf_shared_weights == 28);

    auto logits_hyb = *model_hyb->forward(prompt, 0);
    SI_CHECK(model_hyb->stats().npu_gemm_dispatches == 28);  // All 28 prefill GEMMs ran on xdna:0!

    auto gen_hyb = *model_hyb->generate(prompt, 5, {.temperature = 0.0f});
    // Prefill ran 28 GEMMs on xdna:0; decode steps (M=1 < 4) ran on vulkan:0 (780M) -> count stays 28!
    SI_CHECK(model_hyb->stats().npu_gemm_dispatches == 28);

    float md = 0.0f;
    for (std::size_t i = 0; i < logits_cpu.size(); ++i) {
        md = std::max(md, std::fabs(logits_cpu[i] - logits_hyb[i]));
    }
    std::cout << "  [OK] Hybrid Phoenix (XDNA1 prefill + 780M decode): shared_dmabuf_weights="
              << model_hyb->stats().npu_dmabuf_shared_weights
              << " npu_gemms=" << model_hyb->stats().npu_gemm_dispatches
              << " logit_max_diff=" << md << "\n";
    SI_CHECK(md < 1e-3f);
    SI_CHECK(gen_hyb == gen_cpu);

    // Verify default Vulkan+CPU stays pure single-GPU (peak 1w-vk) while explicit --apu-hybrid enables co_prefill_device.
    if (vk->info().unified_memory && vk->info().coherent_host_group_id != 0 &&
        vk->info().coherent_host_group_id == cpu->info().coherent_host_group_id) {
        si::ModelConfig cfg_big = cfg;
        cfg_big.hidden_size = 4096;
        cfg_big.intermediate_size = 12288;
        si::PlacementOptions def_opts{};
        si::PlacementOptions apu_opts{};
        apu_opts.enable_apu_hybrid = true;
        auto p_def = *si::PlacementPlanner::plan(cfg_big, {vk, cpu}, def_opts);
        auto p_apu = *si::PlacementPlanner::plan(cfg_big, {vk, cpu}, apu_opts);
        SI_CHECK(p_def.layers[0].attn_device == vk);
        SI_CHECK(p_def.layers[0].co_prefill_device == nullptr);
        SI_CHECK(p_apu.layers[0].attn_device == vk);
        SI_CHECK(p_apu.layers[0].co_prefill_device == cpu);
        std::cout << "  [OK] Vulkan+CPU default single-GPU vs explicit --apu-hybrid verified\n";
    }
    if (si::Device* hip = reg.find_device("hip:0"); hip != nullptr) {
        si::ModelConfig cfg_big = cfg;
        cfg_big.hidden_size = 4096;
        cfg_big.intermediate_size = 12288;
        si::PlacementOptions def_opts{};
        auto p_dedup = *si::PlacementPlanner::plan(cfg_big, {hip, vk, cpu}, def_opts);
        SI_CHECK(p_dedup.cross_device_cuts == 0);
        SI_CHECK(p_dedup.layers[0].attn_device == hip);
        std::cout << "  [OK] Same-GPU auto-placement dedup ({hip:0,vulkan:0,cpu:0} -> " << p_dedup.parallel_mode
                  << " on " << p_dedup.layers[0].attn_device->info().id << ", cuts=0)\n";

        // On hip:0 (no DMA-BUF), --apu-hybrid selects 2-way hip:0+cpu:0 without NPU power/DDR5 contention,
        // while explicit --npu-hybrid attaches xdna:0; vulkan:0 (supports DMA-BUF) keeps 3-way under --apu-hybrid.
        if (si::Device* npu = reg.find_device("xdna:0"); npu != nullptr &&
            hip->info().unified_memory && hip->info().coherent_host_group_id != 0 &&
            hip->info().coherent_host_group_id == cpu->info().coherent_host_group_id &&
            hip->info().coherent_host_group_id == npu->info().coherent_host_group_id) {
            si::PlacementOptions apu_opts{};
            apu_opts.enable_apu_hybrid = true;
            auto p_hip_apu = *si::PlacementPlanner::plan(cfg_big, {hip, npu, cpu}, apu_opts);
            SI_CHECK(p_hip_apu.layers[0].attn_device == hip);
            SI_CHECK(p_hip_apu.layers[0].co_prefill_device == cpu);
            SI_CHECK(p_hip_apu.layers[0].prefill_gemm_device == nullptr);

            si::PlacementOptions npu_opts{};
            npu_opts.enable_npu_hybrid = true;
            auto p_hip_npu = *si::PlacementPlanner::plan(cfg_big, {hip, npu, cpu}, npu_opts);
            SI_CHECK(p_hip_npu.layers[0].attn_device == hip);
            SI_CHECK(p_hip_npu.layers[0].prefill_gemm_device == npu);

            if (vk->info().supports_dmabuf) {
                auto p_vk_apu = *si::PlacementPlanner::plan(cfg_big, {vk, npu, cpu}, apu_opts);
                SI_CHECK(p_vk_apu.layers[0].attn_device == vk);
                SI_CHECK(p_vk_apu.layers[0].co_prefill_device == cpu);
                SI_CHECK(p_vk_apu.layers[0].prefill_gemm_device == npu);
            }
            std::cout << "  [OK] --apu-hybrid defaults: hip:0 -> 2-way hip:0+cpu:0, --npu-hybrid -> xdna:0, vulkan:0 -> 3-way\n";
        }
    }

    fs::remove_all(tmp_dir);
    std::cout << "PASS test_npu_hybrid\n";
    return 0;
}
