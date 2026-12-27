#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <vector>

#include "arch/transformer.h"
#include "hal/probe.h"
#include "hal/registry.h"
#include "model/model_config.h"
#include "plan/planner.h"
#include "plan/tuner.h"
#include "runtime/speculative.h"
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

void write_hf_model(const fs::path& dir, const si::ModelConfig& cfg, uint32_t seed) {
    fs::create_directories(dir);
    {
        std::ofstream f(dir / "config.json");
        f << "{"
          << "\"model_type\":\"" << (cfg.is_moe() ? "qwen3_moe" : "qwen3") << "\","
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
          << "\"bos_token_id\":1,\"eos_token_id\":63,\"tie_word_embeddings\":false"
          << "}";
    }

    std::mt19937 rng(seed);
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
        if (!cfg.is_moe()) {
            add_bf16(p + "mlp.gate_proj.weight", {cfg.intermediate_size, H});
            add_bf16(p + "mlp.up_proj.weight", {cfg.intermediate_size, H});
            add_bf16(p + "mlp.down_proj.weight", {H, cfg.intermediate_size});
        } else {
            add_bf16(p + "mlp.gate.weight", {cfg.num_experts, H});
            for (uint32_t e = 0; e < cfg.num_experts; ++e) {
                const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
                add_bf16(ep + "gate_proj.weight", {cfg.moe_intermediate_size, H});
                add_bf16(ep + "up_proj.weight", {cfg.moe_intermediate_size, H});
                add_bf16(ep + "down_proj.weight", {H, cfg.moe_intermediate_size});
            }
        }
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
    const fs::path tmp_dir = fs::temp_directory_path() / "smoothinfer_test_phase5";
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);

    si::DeviceRegistry reg;
    SI_CHECK(reg.discover().is_ok());
    si::Device* cpu = reg.find_device("cpu:0");
    si::Device* vk = reg.find_device("vulkan:0");
    SI_CHECK(cpu != nullptr);

    // 1. Native GPU K-Quant (Q4_K, Q6_K) + OCP FP8_E4M3 + MXFP4 parity (CPU vs Vulkan 780M)!
    {
        std::mt19937 rng(555);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        const uint32_t M = 3, N = 8, K = 256;
        std::vector<float> A(M * K), B_f32(N * K);
        for (auto& x : A) x = dist(rng);
        for (auto& x : B_f32) x = dist(rng);

        std::vector<uint8_t> B_q4k(N * si::dtype_nbytes(si::DType::Q4_K, K));
        std::vector<uint8_t> B_q6k(N * si::dtype_nbytes(si::DType::Q6_K, K));
        std::vector<uint8_t> B_fp8(N * K);
        std::vector<uint8_t> B_mxfp4(N * si::dtype_nbytes(si::DType::MXFP4, K));
        for (uint32_t r = 0; r < N; ++r) {
            si::quantize_row_q4_k(B_f32.data() + r * K, B_q4k.data() + r * si::dtype_nbytes(si::DType::Q4_K, K), K);
            si::quantize_row_q6_k(B_f32.data() + r * K, B_q6k.data() + r * si::dtype_nbytes(si::DType::Q6_K, K), K);
            si::quantize_row_mxfp4(B_f32.data() + r * K, B_mxfp4.data() + r * si::dtype_nbytes(si::DType::MXFP4, K), K);
            for (uint32_t c = 0; c < K; ++c) B_fp8[r * K + c] = si::f32_to_fp8_e4m3(B_f32[r * K + c]);
        }

        struct Case { si::DType dt; const void* ptr; std::size_t bytes; const char* name; };
        std::vector<Case> cases = {
            {si::DType::Q4_K,     B_q4k.data(),   B_q4k.size(),   "Q4_K"},
            {si::DType::Q6_K,     B_q6k.data(),   B_q6k.size(),   "Q6_K"},
            {si::DType::FP8_E4M3, B_fp8.data(),   B_fp8.size(),   "FP8_E4M3"},
            {si::DType::MXFP4,    B_mxfp4.data(), B_mxfp4.size(), "MXFP4"},
        };

        for (const auto& tc : cases) {
            auto ca = *cpu->allocate(A.size() * 4), cb = *cpu->allocate(tc.bytes), cc = *cpu->allocate(M * N * 4);
            SI_CHECK(cpu->copy_to_device(*ca, 0, A.data(), A.size() * 4).is_ok());
            SI_CHECK(cpu->copy_to_device(*cb, 0, tc.ptr, tc.bytes).is_ok());
            si::GemmParams gp{.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = tc.dt};
            SI_CHECK(cpu->op_gemm(cpu->default_stream(), *ca, *cb, *cc, gp).is_ok());
            std::vector<float> oc(M * N);
            SI_CHECK(cpu->copy_from_device(oc.data(), *cc, 0, oc.size() * 4).is_ok());

            if (vk) {
                auto va = *vk->allocate(A.size() * 4), vb = *vk->allocate(tc.bytes), vc = *vk->allocate(M * N * 4);
                SI_CHECK(vk->copy_to_device(*va, 0, A.data(), A.size() * 4).is_ok());
                SI_CHECK(vk->copy_to_device(*vb, 0, tc.ptr, tc.bytes).is_ok());
                SI_CHECK(vk->op_gemm(vk->default_stream(), *va, *vb, *vc, gp).is_ok());
                std::vector<float> ov(M * N);
                SI_CHECK(vk->copy_from_device(ov.data(), *vc, 0, ov.size() * 4).is_ok());

                float md = 0.0f;
                for (std::size_t i = 0; i < oc.size(); ++i) md = std::max(md, std::fabs(oc[i] - ov[i]));
                SI_CHECK(md < 1e-4f);
                std::cout << "  [native GPU quant parity OK] " << tc.name << " gemm(max_diff=" << md << ")";

                // Also verify native quantized op_embedding parity (CPU vs Vulkan)!
                const std::vector<int32_t> tids = {0, 3, 7};
                auto c_ids = *cpu->allocate(tids.size() * 4), c_emb = *cpu->allocate(tids.size() * K * 4);
                auto v_ids = *vk->allocate(tids.size() * 4),  v_emb = *vk->allocate(tids.size() * K * 4);
                SI_CHECK(cpu->copy_to_device(*c_ids, 0, tids.data(), tids.size() * 4).is_ok());
                SI_CHECK(vk->copy_to_device(*v_ids, 0, tids.data(), tids.size() * 4).is_ok());
                si::EmbeddingParams ep{.tokens = 3, .hidden_dim = K, .vocab_size = N, .weight_dtype = tc.dt};
                SI_CHECK(cpu->op_embedding(cpu->default_stream(), *cb, *c_ids, *c_emb, ep).is_ok());
                SI_CHECK(vk->op_embedding(vk->default_stream(), *vb, *v_ids, *v_emb, ep).is_ok());
                std::vector<float> ec(tids.size() * K), ev(tids.size() * K);
                SI_CHECK(cpu->copy_from_device(ec.data(), *c_emb, 0, ec.size() * 4).is_ok());
                SI_CHECK(vk->copy_from_device(ev.data(), *v_emb, 0, ev.size() * 4).is_ok());
                float emd = 0.0f;
                for (std::size_t i = 0; i < ec.size(); ++i) emd = std::max(emd, std::fabs(ec[i] - ev[i]));
                SI_CHECK(emd < 1e-4f);
                std::cout << " emb(max_diff=" << emd << ")\n";
            }
        }
    }

    // 2. Persistent device profile cache round-trip
    {
        si::ProbeOptions po{};
        po.use_cache = true;
        po.force_reprobe = true;
        po.cache_path = (tmp_dir / "profiles.json").string();
        po.bw_probe_bytes = 512 * 1024;
        po.gemm_probe_dim = 64;
        po.iterations = 2;
        si::probe_all_devices({cpu}, po);
        const double measured_bw = cpu->info().bw_read_gbps;
        SI_CHECK(measured_bw > 0.0);
        SI_CHECK(fs::exists(po.cache_path));

        // Reset in-memory profile & reload from cache without re-probing!
        cpu->mutable_info().bw_read_gbps = 0.0;
        po.force_reprobe = false;
        si::probe_all_devices({cpu}, po);
        SI_CHECK(std::fabs(cpu->info().bw_read_gbps - measured_bw) < 0.05);
        std::cout << "  [OK] Persistent device profile cache verified (" << measured_bw << " GB/s)\n";
    }

    // 3. Online StageTuner imbalance detection & layer cut shift
    {
        si::StageTuner tuner(2, 0.5);
        tuner.record_stage_ms(0, 18.0);
        tuner.record_stage_ms(1, 8.0);
        SI_CHECK(tuner.imbalance_ratio() > 0.5);
        auto rebal = tuner.recommend_rebalance({16, 16}, 0.15);
        SI_CHECK(rebal.has_value());
        SI_CHECK((*rebal)[0] == 15 && (*rebal)[1] == 17);
        std::cout << "  [OK] StageTuner rebalance: {16,16} -> {" << (*rebal)[0] << "," << (*rebal)[1] << "}\n";
    }

    // 4. Live Dynamic MoE Hot-Expert Promotion (cpu:0 -> vulkan:0) with exact logit parity!
    if (vk) {
        si::ModelConfig mcfg{};
        mcfg.arch = "qwen3moe";
        mcfg.vocab_size = 64;
        mcfg.hidden_size = 32;
        mcfg.intermediate_size = 64;
        mcfg.moe_intermediate_size = 64;
        mcfg.num_layers = 2;
        mcfg.num_heads = 4;
        mcfg.num_kv_heads = 2;
        mcfg.head_dim = 8;
        mcfg.num_experts = 4;
        mcfg.num_experts_per_tok = 2;
        write_hf_model(tmp_dir / "moe", mcfg, 707);

        auto ar = *si::load_model_archive((tmp_dir / "moe").string());
        si::PlacementOptions popts{};
        popts.preserve_device_order = true;
        popts.split_ratios = {0.5, 0.5};
        popts.enable_hybrid_moe = true;
        auto plan = *si::PlacementPlanner::plan(ar->config, {vk, cpu}, popts);
        auto model = *si::TransformerModel::load(*ar, plan, 64);

        const std::vector<int32_t> prompt = {1, 5, 11, 20};
        auto logits_before = *model->forward(prompt, 0);

        // Artificially heat up a CPU-resident expert (expert 3) and trigger live promotion onto vulkan:0!
        SI_CHECK(model->plan().layers[0].expert_devices[3] == cpu);
        model->mutable_moe_heat().record_hit(0, 3, 50.0f);
        auto swaps_or = model->promote_hot_experts(vk, 1.25f);
        SI_CHECK(swaps_or.is_ok() && *swaps_or >= 1);
        SI_CHECK(model->plan().layers[0].expert_devices[3] == vk);
        SI_CHECK(model->stats().moe_expert_promotions >= 1);

        // Verify exact logit parity after live cross-device expert migration!
        model->reset_kv();
        auto logits_after = *model->forward(prompt, 0);
        float md = 0.0f;
        for (std::size_t i = 0; i < logits_before.size(); ++i) {
            md = std::max(md, std::fabs(logits_before[i] - logits_after[i]));
        }
        SI_CHECK(md < 1e-4f);
        std::cout << "  [OK] Live MoE hot-expert promotion (cpu:0 -> vulkan:0) parity max_diff=" << md << "\n";
    }

    // 5. Heterogeneous Speculative Decoding: Target on vulkan:0 + Draft on cpu:0!
    {
        si::ModelConfig tcfg{};
        tcfg.arch = "qwen3";
        tcfg.vocab_size = 64;
        tcfg.hidden_size = 32;
        tcfg.intermediate_size = 64;
        tcfg.num_layers = 4;
        tcfg.num_heads = 4;
        tcfg.num_kv_heads = 2;
        tcfg.head_dim = 8;
        write_hf_model(tmp_dir / "target", tcfg, 808);

        // Case A: Exact-match draft (same weights on cpu:0) -> 100% acceptance!
        // Case B: Mismatched draft (different seed 909 on cpu:0) -> exercises rejection + KV rollback!
        write_hf_model(tmp_dir / "draft_diff", tcfg, 909);

        auto t_ar = *si::load_model_archive((tmp_dir / "target").string());
        auto d_ar = *si::load_model_archive((tmp_dir / "draft_diff").string());

        si::Device* target_dev = vk ? vk : cpu;
        si::PlacementOptions topts{}; topts.preserve_device_order = true;
        auto t_plan = *si::PlacementPlanner::plan(t_ar->config, {target_dev}, topts);
        auto d_plan = *si::PlacementPlanner::plan(t_ar->config, {cpu}, topts);

        auto target_ref = *si::TransformerModel::load(*t_ar, t_plan, 64);
        const std::vector<int32_t> prompt = {1, 3, 7, 14};
        auto expected_tokens = *target_ref->generate(prompt, 12, {.temperature = 0.0f});

        // Case A: High-acceptance draft on cpu:0 + target on vulkan:0
        {
            auto target_m = *si::TransformerModel::load(*t_ar, t_plan, 64);
            auto draft_m  = *si::TransformerModel::load(*t_ar, d_plan, 64);
            si::SpeculativeDecoder spec(*target_m, *draft_m, 4);
            auto got = *spec.generate(prompt, 12);
            SI_CHECK(got == expected_tokens);
            SI_CHECK(spec.stats().acceptance_rate() > 0.99);
            SI_CHECK(spec.stats().bonus_tokens >= 2);
            SI_CHECK(spec.stats().prompt_tokens == prompt.size());
            SI_CHECK(spec.stats().prefill_ms > 0.0);
            SI_CHECK(spec.stats().decode_ms > 0.0);
            std::cout << "  [OK] Speculative decode (match draft on cpu:0 + target on "
                      << target_dev->info().id << "): accept=" << (spec.stats().acceptance_rate() * 100.0)
                      << "% bonus=" << spec.stats().bonus_tokens << "\n";
        }

        // Case B: Divergent draft on cpu:0 -> tests rejection + exact KV cache rollback!
        {
            auto target_m = *si::TransformerModel::load(*t_ar, t_plan, 64);
            auto draft_m  = *si::TransformerModel::load(*d_ar, d_plan, 64);
            si::SpeculativeDecoder spec(*target_m, *draft_m, 3);
            auto got = *spec.generate(prompt, 12);
            SI_CHECK(got == expected_tokens);
            std::cout << "  [OK] Speculative decode (divergent draft rollback): exact 12/12 token match!\n";
        }
    }

    fs::remove_all(tmp_dir);
    std::cout << "PASS test_phase5_runtime\n";
    return 0;
}
