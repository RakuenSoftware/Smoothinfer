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
    si::Device* hip0 = reg.find_device("hip:0");
    si::Device* hip1 = reg.find_device("hip:1");
    SI_CHECK(cpu != nullptr);

    // 0. Dual-GPU HIP P2P AllReduce (128-bit NT/UC + single-atomic checksum + RTT preload) & host-mapped Argmax parity
    if (hip0 && hip1) {
        si::CommGroup hip_comm({hip0, hip1});
        // 0a. Multi-size sequential all_reduce_sum stress (validates single_q4, multi-iter, slot parity & s_red_rx)
        const uint32_t sizes[] = {2048u, 3072u, 6656u, 16384u};
        for (uint32_t rep = 0u; rep < 3u; ++rep) {
            for (uint32_t cnt : sizes) {
                std::vector<float> a(cnt), b(cnt);
                for (uint32_t i = 0u; i < cnt; ++i) {
                    a[i] = static_cast<float>((static_cast<int>(i + rep * 17u) % 61) - 30) * 0.125f;
                    b[i] = static_cast<float>((static_cast<int>(i * 5u + rep * 13u) % 53) - 26) * 0.25f;
                }
                auto ba = *hip0->allocate(cnt * sizeof(float));
                auto bb = *hip1->allocate(cnt * sizeof(float));
                SI_CHECK(hip0->copy_to_device(*ba, 0, a.data(), cnt * sizeof(float)).is_ok());
                SI_CHECK(hip1->copy_to_device(*bb, 0, b.data(), cnt * sizeof(float)).is_ok());
                SI_CHECK(hip_comm.all_reduce_sum({ba.get(), bb.get()}, cnt).is_ok());
                std::vector<float> ra(cnt), rb(cnt);
                SI_CHECK(hip0->copy_from_device(ra.data(), *ba, 0, cnt * sizeof(float)).is_ok());
                SI_CHECK(hip1->copy_from_device(rb.data(), *bb, 0, cnt * sizeof(float)).is_ok());
                float md0 = 0.0f, md1 = 0.0f;
                for (uint32_t i = 0u; i < cnt; ++i) {
                    const float exp_v = a[i] + b[i];
                    md0 = std::max(md0, std::fabs(ra[i] - exp_v));
                    md1 = std::max(md1, std::fabs(rb[i] - exp_v));
                }
                SI_CHECK(md0 < 0.05f && md1 < 0.05f);
            }
        }

        // 0b. Fused P2P AllReduce + PostNorm + Residual Add + PreNorm (Muse H=6656, RTT preload!)
        {
            const uint32_t cols = 6656u;
            std::vector<float> x0(cols), x1(cols), h_in(cols), wp(cols), wn(cols);
            for (uint32_t i = 0u; i < cols; ++i) {
                x0[i]   = std::sin(static_cast<float>(i) * 0.013f) * 1.2f;
                x1[i]   = std::cos(static_cast<float>(i) * 0.017f) * 0.8f;
                h_in[i] = std::sin(static_cast<float>(i) * 0.029f + 0.5f) * 0.7f;
                wp[i]   = 0.1f * std::cos(static_cast<float>(i) * 0.011f);
                wn[i]   = 0.1f * std::sin(static_cast<float>(i) * 0.019f);
            }
            const float eps = 1e-6f;
            std::vector<float> sum_v(cols), ref_h(cols), ref_y(cols);
            double ss0 = 0.0;
            for (uint32_t i = 0u; i < cols; ++i) { sum_v[i] = x0[i] + x1[i]; ss0 += double(sum_v[i]) * sum_v[i]; }
            const float inv0 = 1.0f / std::sqrt(static_cast<float>(ss0 / cols) + eps);
            double ss1 = 0.0;
            for (uint32_t i = 0u; i < cols; ++i) {
                ref_h[i] = h_in[i] + (sum_v[i] * inv0) * (1.0f + wp[i]);
                ss1 += double(ref_h[i]) * ref_h[i];
            }
            const float inv1 = 1.0f / std::sqrt(static_cast<float>(ss1 / cols) + eps);
            for (uint32_t i = 0u; i < cols; ++i) ref_y[i] = (ref_h[i] * inv1) * (1.0f + wn[i]);

            auto bx0 = *hip0->allocate(cols * 4), bx1 = *hip1->allocate(cols * 4);
            auto bh0 = *hip0->allocate(cols * 4), bh1 = *hip1->allocate(cols * 4);
            auto bwp0 = *hip0->allocate(cols * 4), bwp1 = *hip1->allocate(cols * 4);
            auto bwn0 = *hip0->allocate(cols * 4), bwn1 = *hip1->allocate(cols * 4);
            auto bho0 = *hip0->allocate(cols * 4), bho1 = *hip1->allocate(cols * 4);
            auto byo0 = *hip0->allocate(cols * 4), byo1 = *hip1->allocate(cols * 4);
            SI_CHECK(hip0->copy_to_device(*bx0, 0, x0.data(), cols * 4).is_ok());
            SI_CHECK(hip1->copy_to_device(*bx1, 0, x1.data(), cols * 4).is_ok());
            SI_CHECK(hip0->copy_to_device(*bh0, 0, h_in.data(), cols * 4).is_ok());
            SI_CHECK(hip1->copy_to_device(*bh1, 0, h_in.data(), cols * 4).is_ok());
            SI_CHECK(hip0->copy_to_device(*bwp0, 0, wp.data(), cols * 4).is_ok());
            SI_CHECK(hip1->copy_to_device(*bwp1, 0, wp.data(), cols * 4).is_ok());
            SI_CHECK(hip0->copy_to_device(*bwn0, 0, wn.data(), cols * 4).is_ok());
            SI_CHECK(hip1->copy_to_device(*bwn1, 0, wn.data(), cols * 4).is_ok());
            SI_CHECK(hip0->op_allreduce_postnorm_add_prenorm_peer_pair(
                *hip1, *bx0, *bx1, *bh0, *bh1, *bwp0, *bwp1, *bwn0, *bwn1,
                *bho0, *bho1, *byo0, *byo1, 1u, cols, eps, eps, true, true).is_ok());
            std::vector<float> ho0(cols), ho1(cols), yo0(cols), yo1(cols);
            SI_CHECK(hip0->copy_from_device(ho0.data(), *bho0, 0, cols * 4).is_ok());
            SI_CHECK(hip1->copy_from_device(ho1.data(), *bho1, 0, cols * 4).is_ok());
            SI_CHECK(hip0->copy_from_device(yo0.data(), *byo0, 0, cols * 4).is_ok());
            SI_CHECK(hip1->copy_from_device(yo1.data(), *byo1, 0, cols * 4).is_ok());
            SI_CHECK(max_abs_diff(ho0, ref_h) < 0.02f && max_abs_diff(ho1, ref_h) < 0.02f);
            SI_CHECK(max_abs_diff(yo0, ref_y) < 0.02f && max_abs_diff(yo1, ref_y) < 0.02f);
        }

        // 0c. Direct host-mapped op_argmax_batch_launch + read across 2 distinct back-to-back batches (no stale values!)
        {
            const uint32_t cols = 32768u;
            const uint32_t rows = 4u;
            std::vector<float> logits(rows * cols, -5.0f);
            const int32_t want_idx1[4] = {17, 16384, 32767, 4099};
            const float   want_val1[4] = {12.5f, 9.25f, 18.75f, 7.5f};
            for (uint32_t r = 0u; r < rows; ++r) logits[r * cols + want_idx1[r]] = want_val1[r];
            auto bl0 = *hip0->allocate(rows * cols * sizeof(float));
            SI_CHECK(hip0->copy_to_device(*bl0, 0, logits.data(), logits.size() * sizeof(float)).is_ok());
            SI_CHECK(hip0->op_argmax_batch_launch(hip0->default_stream(), *bl0, rows, cols).is_ok());
            int32_t ids[4] = {}; float vals[4] = {};
            SI_CHECK(hip0->op_argmax_batch_read(hip0->default_stream(), rows, ids, vals).is_ok());
            for (uint32_t r = 0u; r < rows; ++r) {
                SI_CHECK(ids[r] == want_idx1[r]);
                SI_CHECK(std::fabs(vals[r] - want_val1[r]) < 1e-5f);
            }
            // Second batch with different winners ensures direct host-mapped buffer updates cleanly
            std::fill(logits.begin(), logits.end(), -10.0f);
            const int32_t want_idx2[4] = {30001, 5, 8192, 22222};
            const float   want_val2[4] = {3.25f, 21.0f, 4.5f, 11.75f};
            for (uint32_t r = 0u; r < rows; ++r) logits[r * cols + want_idx2[r]] = want_val2[r];
            SI_CHECK(hip0->copy_to_device(*bl0, 0, logits.data(), logits.size() * sizeof(float)).is_ok());
            SI_CHECK(hip0->op_argmax_batch_launch(hip0->default_stream(), *bl0, rows, cols).is_ok());
            SI_CHECK(hip0->op_argmax_batch_read(hip0->default_stream(), rows, ids, vals).is_ok());
            for (uint32_t r = 0u; r < rows; ++r) {
                SI_CHECK(ids[r] == want_idx2[r]);
                SI_CHECK(std::fabs(vals[r] - want_val2[r]) < 1e-5f);
            }
        }
        std::cout << "  [OK] Dual-GPU HIP P2P AllReduce (128b NT/UC + postnorm_add_prenorm) & host-mapped argmax_batch\n";
    }

    if (!vk) {
        if (hip0 && hip1) {
            std::cout << "PASS test_comm_tp (HIP dual-GPU P2P verified; vulkan:0 skipped)\n";
            return 0;
        }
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
