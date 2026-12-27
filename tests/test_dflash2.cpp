#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

#include "arch/dflash2.h"
#include "arch/transformer.h"
#include "model/safetensors.h"
#include "hal/registry.h"
#include "plan/planner.h"
#include "smoothinfer/quant.h"

namespace {

int g_fails = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #cond << "\n";  \
            ++g_fails;                                                                   \
        }                                                                                \
    } while (0)

uint16_t f32_to_bf16(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(float));
    return static_cast<uint16_t>(u >> 16u);
}

void test_config_parse() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "si_test_dflash2_cfg";
    fs::create_directories(dir);
    {
        std::ofstream ofs(dir / "config.json");
        ofs << R"({
  "architectures": ["DFlash2DraftModel"],
  "hidden_size": 6656,
  "intermediate_size": 19968,
  "num_hidden_layers": 5,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "head_dim": 128,
  "rms_norm_eps": 1e-5,
  "rope_parameters": { "rope_theta": 500000.0 },
  "vocab_size": 202048,
  "sliding_window": 2048,
  "is_causal": false,
  "dflash_config": {
    "block_size": 16,
    "mask_token_id": 201818,
    "target_layer_ids": [1, 13, 25, 37, 49],
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 16
  }
})";
    }
    CHECK(si::DFlash2Drafter::is_dflash2_checkpoint(dir.string()));
    auto cfg_or = si::DFlash2Drafter::parse_config(dir.string());
    CHECK(cfg_or.is_ok());
    if (cfg_or) {
        CHECK(cfg_or->num_layers == 5u);
        CHECK(cfg_or->hidden_size == 6656u);
        CHECK(cfg_or->intermediate_size == 19968u);
        CHECK(cfg_or->num_heads == 32u);
        CHECK(cfg_or->num_kv_heads == 8u);
        CHECK(cfg_or->head_dim == 128u);
        CHECK(cfg_or->vocab_size == 202048u);
        CHECK(cfg_or->block_size == 16u);
        CHECK(cfg_or->draft_steps() == 15u);
        CHECK(cfg_or->mask_token_id == 201818);
        CHECK(cfg_or->conv_ng() == 416u);
        CHECK(cfg_or->conv_coef_dim() == 1664u);
        CHECK(cfg_or->target_layer_ids.size() == 5u);
        CHECK(cfg_or->target_layer_ids[0] == 1u);
        CHECK(cfg_or->target_layer_ids[4] == 49u);
    }
    auto est_nvfp4  = si::DFlash2Drafter::estimate_vram_bytes(dir.string(), si::DFlash2WeightMode::Nvfp4);
    auto est_mlp    = si::DFlash2Drafter::estimate_vram_bytes(dir.string(), si::DFlash2WeightMode::Nf2Mlp);
    auto est_mlpfc  = si::DFlash2Drafter::estimate_vram_bytes(dir.string(), si::DFlash2WeightMode::Nf2MlpFc);
    auto est_all    = si::DFlash2Drafter::estimate_vram_bytes(dir.string(), si::DFlash2WeightMode::Nf2All);
    CHECK(est_nvfp4.is_ok() && *est_nvfp4 > (1200ull << 20) && *est_nvfp4 < (1800ull << 20));
    CHECK(est_mlp.is_ok() && est_mlpfc.is_ok() && est_all.is_ok());
    CHECK(*est_all < *est_mlpfc && *est_mlpfc < *est_mlp && *est_mlp < *est_nvfp4);
    fs::remove_all(dir);
}

void test_conv_block_masking() {
    // 2 blocks of block_size=4 (8 rows), hidden=8, group_size=4 (NG=2), taps=2, coef_pitch=8
    constexpr uint32_t R = 8, H = 8, G = 4, NG = 2, TAPS = 2, BLK = 4;
    std::vector<float> x(R * H, 1.0f);
    for (uint32_t t = 0; t < R; ++t) {
        for (uint32_t c = 0; c < H; ++c) x[t * H + c] = static_cast<float>(t + 1);
    }
    std::vector<float> coef(R * (2 * TAPS * NG), 0.0f);
    for (uint32_t t = 0; t < R; ++t) {
        // Prepare slice [0..3]: tap0 g0=0.5, g1=1.0; tap1 g0=0.25, g1=0.75
        coef[t * 8 + 0] = 0.5f;
        coef[t * 8 + 1] = 1.0f;
        coef[t * 8 + 2] = 0.25f;
        coef[t * 8 + 3] = 0.75f;
    }
    std::vector<float> base(2 * TAPS * H, 0.0f);
    for (uint32_t c = 0; c < H; ++c) {
        base[0 * H + c] = 1.0f;
        base[1 * H + c] = 2.0f;
    }
    std::vector<float> out(R * H, 0.0f);
    si::dflash2_conv_cpu(x.data(), coef.data(), base.data(), out.data(),
                         R, H, 8, 0, 0, TAPS, G, BLK);

    // Row 0 (blk_pos=0): tap 1 masked! out[0, 0] = (1.0 + 0.5) * 1 = 1.5; out[0, 4] = (1.0 + 1.0) * 1 = 2.0
    CHECK(std::fabs(out[0 * H + 0] - 1.5f) < 1e-5f);
    CHECK(std::fabs(out[0 * H + 4] - 2.0f) < 1e-5f);
    // Row 1 (blk_pos=1): tap 1 active! out[1, 0] = 1.5 * 2 + (2.0 + 0.25) * 1 = 5.25
    CHECK(std::fabs(out[1 * H + 0] - 5.25f) < 1e-5f);
    // Row 4 (blk_pos=0, start of block 2): tap 1 MUST be masked (no bleed from row 3)!
    // out[4, 0] = (1.0 + 0.5) * 5 = 7.5
    CHECK(std::fabs(out[4 * H + 0] - 7.5f) < 1e-5f);
    // Row 5 (blk_pos=1): out[5, 0] = 1.5 * 6 + 2.25 * 5 = 20.25
    CHECK(std::fabs(out[5 * H + 0] - 20.25f) < 1e-5f);
}

void test_selector_greedy_walk() {
    // 2 steps, top_k=3, rank=4, vocab=6
    constexpr uint32_t STEPS = 2, K = 3, R = 4, V = 6;
    // pred[tok]: anchor=1 -> [1, 1, 0, 0]; tok 3 -> [0, 0, 2, 2]
    std::vector<uint16_t> pred(V * R, f32_to_bf16(0.0f));
    std::vector<uint16_t> succ(V * R, f32_to_bf16(0.0f));
    pred[1 * R + 0] = f32_to_bf16(1.0f); pred[1 * R + 1] = f32_to_bf16(1.0f);
    pred[3 * R + 2] = f32_to_bf16(2.0f); pred[3 * R + 3] = f32_to_bf16(2.0f);
    // succ[2] = [0,0,0,0], succ[3] = [3,3,0,0], succ[4] = [0,0,5,5]
    succ[3 * R + 0] = f32_to_bf16(3.0f); succ[3 * R + 1] = f32_to_bf16(3.0f);
    succ[4 * R + 2] = f32_to_bf16(5.0f); succ[4 * R + 3] = f32_to_bf16(5.0f);

    std::vector<float> hp(STEPS * R, 1.0f);
    // Step 0 candidates: [2, 3, -1] with unary [5.0, 1.0, 0.0]
    //   cand 2: score = 5.0 + 0 = 5.0
    //   cand 3: score = 1.0 + (1*1*3 + 1*1*3) = 7.0 -> wins! (becomes pid for step 1!)
    // Step 1 candidates: [2, 4, 5] with unary [10.0, 0.5, 20.5]
    //   cand 2: score = 10.0 + 0 = 10.0
    //   cand 4: score = 0.5 + (2*1*5 + 2*1*5) = 20.5 (ties with cand 5 -> lower index cand 4 wins!)
    //   cand 5: score = 20.5 + 0 = 20.5
    const int32_t cand[STEPS * K] = {2, 3, -1, 2, 4, 5};
    const float unary[STEPS * K]  = {5.0f, 1.0f, 0.0f, 10.0f, 0.5f, 20.5f};
    int32_t out[STEPS] = {-1, -1};
    si::dflash2_select_cpu(cand, unary, hp.data(), /*anchor=*/1,
                           pred.data(), succ.data(), out, STEPS, K, R, V);
    CHECK(out[0] == 3);
    CHECK(out[1] == 4);
}

class MockPlanDevice final : public si::Device {
public:
    explicit MockPlanDevice(si::DeviceInfo di) : info_(std::move(di)) {}
    const si::DeviceInfo& info() const noexcept override { return info_; }
    si::DeviceInfo& mutable_info() noexcept override { return info_; }
    uint64_t query_free_mem_bytes() const noexcept override { return info_.mem_avail_bytes; }
    si::StatusOr<si::BufferPtr> allocate(std::size_t, si::MemDomain) override {
        return si::Status::unimplemented("mock");
    }
    si::Status copy_to_device(si::Buffer&, std::size_t, const void*, std::size_t) override {
        return si::Status::unimplemented("mock");
    }
    si::Status copy_from_device(void*, const si::Buffer&, std::size_t, std::size_t) override {
        return si::Status::unimplemented("mock");
    }
    si::Stream& default_stream() noexcept override { return *reinterpret_cast<si::Stream*>(0x1); }
    si::Status synchronize() override { return si::Status::ok(); }
private:
    si::DeviceInfo info_;
};

void test_planner_cuda_compact_nvfp4() {
    // Muse-Glimmer-1.5-30B-NVFP4 shape: 52 layers, H=6656, FF=19968, qd=4096, kvd=256, separate_attn_gate=true.
    // ModelOpt sets weight_bytes_per_param = 0.625 (BlockNVFP4), while CUDA compacts to 0.5625 (planar+swizzled).
    si::ModelConfig cfg{};
    cfg.arch = "museglimmer";
    cfg.num_layers = 52;
    cfg.hidden_size = 6656;
    cfg.intermediate_size = 19968;
    cfg.num_heads = 32;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 128;
    cfg.vocab_size = 202048;
    cfg.separate_attn_gate = true;
    cfg.weight_bytes_per_param = 0.625f;

    si::DeviceInfo cpu_info{};
    cpu_info.id = "cpu:0";
    cpu_info.backend_name = "cpu";
    cpu_info.kind = si::DeviceKind::Cpu;
    cpu_info.mem_total_bytes = 64ULL << 30;
    cpu_info.mem_avail_bytes = 60ULL << 30;
    cpu_info.bw_read_gbps = 50.0;
    cpu_info.supported_ops = si::OpBit::CoreM0;

    si::DeviceInfo cuda_info{};
    cuda_info.id = "cuda:0";
    cuda_info.backend_name = "cuda";
    cuda_info.kind = si::DeviceKind::DiscreteGpu;
    cuda_info.mem_total_bytes = 16ULL << 30;
    cuda_info.mem_avail_bytes = static_cast<uint64_t>(15.3 * 1024.0 * 1024.0 * 1024.0);
    cuda_info.bw_read_gbps = 930.0;
    cuda_info.supported_ops = si::OpBit::CoreM0;

    si::DeviceInfo vk_info = cuda_info;
    vk_info.id = "vulkan:0";
    vk_info.backend_name = "vulkan";

    MockPlanDevice cpu(cpu_info);
    MockPlanDevice cuda(cuda_info);
    MockPlanDevice vk(vk_info);

    // CUDA compacts NVFP4 -> 0.5625 B/param -> all 52 layers + lm_head fit 100% on cuda:0 (0 cuts!)
    auto p_cuda = si::PlacementPlanner::plan(cfg, {&cuda, &cpu});
    CHECK(p_cuda.is_ok());
    if (p_cuda) {
        CHECK(p_cuda->cross_device_cuts == 0u);
        CHECK(p_cuda->lm_head_device == &cuda);
        for (const auto& lp : p_cuda->layers) CHECK(lp.attn_device == &cuda);
    }

    // Vulkan keeps BlockNVFP4 -> 0.625 B/param -> spills overflow layers onto cpu:0
    auto p_vk = si::PlacementPlanner::plan(cfg, {&vk, &cpu});
    CHECK(p_vk.is_ok());
    if (p_vk) {
        CHECK(p_vk->cross_device_cuts > 0u);
    }
}

void test_dflash_attn_gpu_parity() {
    si::DeviceRegistry reg;
    if (!reg.discover().is_ok()) return;
    std::vector<si::Device*> devs;
    if (auto* d = reg.find_device("cuda:0")) devs.push_back(d);
    if (auto* d = reg.find_device("hip:0")) devs.push_back(d);
    if (auto* d = reg.find_device("cpu:0")) devs.push_back(d);
    for (si::Device* gpu : devs) {

    constexpr uint32_t R = 16, NH = 32, NKV = 8, HD = 128, WIN = 256;
    const uint32_t gqa = NH / NKV;
    const uint32_t kv_dim = NKV * HD;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

    std::vector<float> q(R * NH * HD);
    std::vector<float> blk_k(R * kv_dim), blk_v(R * kv_dim);
    std::vector<uint16_t> ctx_k(WIN * kv_dim), ctx_v(WIN * kv_dim);
    for (std::size_t i = 0; i < q.size(); ++i) q[i] = std::sin(static_cast<float>(i) * 0.053f) * 0.6f;
    for (std::size_t i = 0; i < blk_k.size(); ++i) {
        blk_k[i] = std::cos(static_cast<float>(i) * 0.071f) * 0.6f;
        blk_v[i] = std::sin(static_cast<float>(i) * 0.089f) * 0.6f;
    }
    for (std::size_t i = 0; i < ctx_k.size(); ++i) {
        ctx_k[i] = si::f32_to_f16(std::cos(static_cast<float>(i) * 0.037f) * 0.6f);
        ctx_v[i] = si::f32_to_f16(std::sin(static_cast<float>(i) * 0.041f) * 0.6f);
    }

    auto qb = *gpu->allocate(q.size() * sizeof(float));
    auto bkb = *gpu->allocate(blk_k.size() * sizeof(float));
    auto bvb = *gpu->allocate(blk_v.size() * sizeof(float));
    auto ckb = *gpu->allocate(ctx_k.size() * sizeof(uint16_t));
    auto cvb = *gpu->allocate(ctx_v.size() * sizeof(uint16_t));
    auto ob = *gpu->allocate(q.size() * sizeof(float));
    CHECK(gpu->copy_to_device(*qb, 0, q.data(), qb->size_bytes()).is_ok());
    CHECK(gpu->copy_to_device(*bkb, 0, blk_k.data(), bkb->size_bytes()).is_ok());
    CHECK(gpu->copy_to_device(*bvb, 0, blk_v.data(), bvb->size_bytes()).is_ok());
    CHECK(gpu->copy_to_device(*ckb, 0, ctx_k.data(), ckb->size_bytes()).is_ok());
    CHECK(gpu->copy_to_device(*cvb, 0, ctx_v.data(), cvb->size_bytes()).is_ok());

    // Test both single-split (n_ctx=24) and Split-K wrapped ring (ctx=[100..380), q_pos=380, win=256)!
    struct Case { uint32_t cs, ce, qp; };
    for (Case tc : {Case{0, 24, 24}, Case{100, 380, 380}}) {
        CHECK(gpu->op_dflash_attn(gpu->default_stream(), *qb, *ckb, *cvb, *bkb, *bvb, *ob,
                                  R, tc.cs, tc.ce, tc.qp, WIN, NH, NKV, HD, scale).is_ok());
        CHECK(gpu->synchronize().is_ok());
        std::vector<float> got(q.size());
        CHECK(gpu->copy_from_device(got.data(), *ob, 0, ob->size_bytes()).is_ok());

        // Exact CPU F32 reference
        float max_diff = 0.0f;
        for (uint32_t qi = 0; qi < R; ++qi) {
            const uint32_t q_pos = tc.qp + qi;
            const uint32_t win_lo = (q_pos + 1u > WIN) ? (q_pos + 1u - WIN) : 0u;
            const uint32_t p_lo = std::max(win_lo, tc.cs);
            const uint32_t n_ctx = (tc.ce > p_lo) ? (tc.ce - p_lo) : 0u;
            for (uint32_t h = 0; h < NH; ++h) {
                const uint32_t kvh = h / gqa;
                const float* qp_row = q.data() + (qi * NH + h) * HD;
                std::vector<float> scores(n_ctx + R);
                float smax = -1e30f;
                for (uint32_t i = 0; i < n_ctx; ++i) {
                    const uint32_t slot = (p_lo + i) % WIN;
                    const uint16_t* kp = ctx_k.data() + slot * kv_dim + kvh * HD;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < HD; ++d) dot += qp_row[d] * si::f16_to_f32(kp[d]);
                    scores[i] = dot * scale;
                    smax = std::max(smax, scores[i]);
                }
                for (uint32_t j = 0; j < R; ++j) {
                    const float* kp = blk_k.data() + j * kv_dim + kvh * HD;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < HD; ++d) dot += qp_row[d] * kp[d];
                    scores[n_ctx + j] = dot * scale;
                    smax = std::max(smax, scores[n_ctx + j]);
                }
                float lsum = 0.0f;
                for (float& sv : scores) { sv = std::exp(sv - smax); lsum += sv; }
                for (uint32_t d = 0; d < HD; ++d) {
                    float acc = 0.0f;
                    for (uint32_t i = 0; i < n_ctx; ++i) {
                        const uint32_t slot = (p_lo + i) % WIN;
                        acc += scores[i] * si::f16_to_f32(ctx_v[slot * kv_dim + kvh * HD + d]);
                    }
                    for (uint32_t j = 0; j < R; ++j) {
                        acc += scores[n_ctx + j] * blk_v[j * kv_dim + kvh * HD + d];
                    }
                    const float ref = acc / lsum;
                    const float g = got[(qi * NH + h) * HD + d];
                    max_diff = std::max(max_diff, std::fabs(ref - g));
                }
            }
        }
        std::printf("  [DFlash2-Attn %s ctx=%u..%u] cpu_vs_dev_diff=%.6f\n",
                    gpu->info().id.c_str(), tc.cs, tc.ce, max_diff);
        CHECK(max_diff < 2e-3f);
    }
    } // for gpu
}

void test_dflash2_ops_and_museglimmer_parity() {
    si::DeviceRegistry reg;
    if (!reg.discover().is_ok()) return;
    si::Device* cpu = reg.find_device("cpu:0");
    si::Device* gpu = reg.find_device("hip:0");
    if (!gpu) gpu = reg.find_device("cuda:0");
    if (!cpu || !gpu) return;

    auto run_vec_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
        float md = 0.0f;
        for (std::size_t i = 0; i < a.size(); ++i) md = std::max(md, std::fabs(a[i] - b[i]));
        return md;
    };

    // 1) op_dflash_tap_copy + op_dflash_conv + op_dflash_conv_add_rmsnorm + op_dflash_kv_store
    {
        constexpr uint32_t R = 16, H = 256, TAPS = 4, GS = 16, BLK = 16, NTAPS = 3;
        const uint32_t ng = H / GS;
        const uint32_t pitch = 2u * TAPS * ng;
        std::vector<float> res(20 * H), coef(R * pitch), base(2 * TAPS * H), x_res(R * H), nw(H);
        for (std::size_t i = 0; i < res.size(); ++i) res[i] = std::sin(static_cast<float>(i) * 0.031f) * 0.5f;
        for (std::size_t i = 0; i < coef.size(); ++i) coef[i] = std::cos(static_cast<float>(i) * 0.073f) * 0.2f;
        for (std::size_t i = 0; i < base.size(); ++i) base[i] = std::sin(static_cast<float>(i) * 0.059f) * 0.25f;
        for (std::size_t i = 0; i < x_res.size(); ++i) x_res[i] = std::cos(static_cast<float>(i) * 0.017f) * 0.4f;
        for (std::size_t i = 0; i < nw.size(); ++i) nw[i] = 0.8f + 0.3f * std::sin(static_cast<float>(i) * 0.11f);

        auto c_res = *cpu->allocate(res.size() * 4), g_res = *gpu->allocate(res.size() * 4);
        auto c_tap = *cpu->allocate(R * NTAPS * H * 4), g_tap = *gpu->allocate(R * NTAPS * H * 4);
        auto c_cf = *cpu->allocate(coef.size() * 4), g_cf = *gpu->allocate(coef.size() * 4);
        auto c_bk = *cpu->allocate(base.size() * 4), g_bk = *gpu->allocate(base.size() * 4);
        auto c_out = *cpu->allocate(R * H * 4), g_out = *gpu->allocate(R * H * 4);
        auto c_xr = *cpu->allocate(x_res.size() * 4), g_xr = *gpu->allocate(x_res.size() * 4);
        auto c_nw = *cpu->allocate(nw.size() * 4), g_nw = *gpu->allocate(nw.size() * 4);
        auto c_yn = *cpu->allocate(R * H * 4), g_yn = *gpu->allocate(R * H * 4);
        std::vector<float> zeros(R * NTAPS * H, 0.0f);
        CHECK(cpu->copy_to_device(*c_tap, 0, zeros.data(), zeros.size() * 4).is_ok());
        CHECK(gpu->copy_to_device(*g_tap, 0, zeros.data(), zeros.size() * 4).is_ok());
        CHECK(cpu->copy_to_device(*c_res, 0, res.data(), res.size() * 4).is_ok());
        CHECK(gpu->copy_to_device(*g_res, 0, res.data(), res.size() * 4).is_ok());
        CHECK(cpu->copy_to_device(*c_cf, 0, coef.data(), coef.size() * 4).is_ok());
        CHECK(gpu->copy_to_device(*g_cf, 0, coef.data(), coef.size() * 4).is_ok());
        CHECK(cpu->copy_to_device(*c_bk, 0, base.data(), base.size() * 4).is_ok());
        CHECK(gpu->copy_to_device(*g_bk, 0, base.data(), base.size() * 4).is_ok());
        CHECK(cpu->copy_to_device(*c_xr, 0, x_res.data(), x_res.size() * 4).is_ok());
        CHECK(gpu->copy_to_device(*g_xr, 0, x_res.data(), x_res.size() * 4).is_ok());
        CHECK(cpu->copy_to_device(*c_nw, 0, nw.data(), nw.size() * 4).is_ok());
        CHECK(gpu->copy_to_device(*g_nw, 0, nw.data(), nw.size() * 4).is_ok());

        CHECK(cpu->op_dflash_tap_copy(cpu->default_stream(), *c_res, *c_tap, 4, R, H, 1, NTAPS).is_ok());
        CHECK(gpu->op_dflash_tap_copy(gpu->default_stream(), *g_res, *g_tap, 4, R, H, 1, NTAPS).is_ok());
        CHECK(cpu->op_dflash_conv(cpu->default_stream(), *c_res, *c_cf, *c_bk, *c_out, R, H, pitch, 0, 0, TAPS, GS, BLK).is_ok());
        CHECK(gpu->op_dflash_conv(gpu->default_stream(), *g_res, *g_cf, *g_bk, *g_out, R, H, pitch, 0, 0, TAPS, GS, BLK).is_ok());
        CHECK(cpu->op_dflash_conv_add_rmsnorm(cpu->default_stream(), *c_out, *c_cf, *c_bk, *c_xr, *c_nw, *c_yn,
                                              R, H, pitch, TAPS * ng, TAPS, TAPS, GS, BLK, 1e-6f).is_ok());
        CHECK(gpu->op_dflash_conv_add_rmsnorm(gpu->default_stream(), *g_out, *g_cf, *g_bk, *g_xr, *g_nw, *g_yn,
                                              R, H, pitch, TAPS * ng, TAPS, TAPS, GS, BLK, 1e-6f).is_ok());
        CHECK(gpu->synchronize().is_ok());

        std::vector<float> ct(R * NTAPS * H), gt(R * NTAPS * H), co(R * H), go(R * H), cx(R * H), gx(R * H), cy(R * H), gy(R * H);
        CHECK(cpu->copy_from_device(ct.data(), *c_tap, 0, ct.size() * 4).is_ok());
        CHECK(gpu->copy_from_device(gt.data(), *g_tap, 0, gt.size() * 4).is_ok());
        CHECK(cpu->copy_from_device(co.data(), *c_out, 0, co.size() * 4).is_ok());
        CHECK(gpu->copy_from_device(go.data(), *g_out, 0, go.size() * 4).is_ok());
        CHECK(cpu->copy_from_device(cx.data(), *c_xr, 0, cx.size() * 4).is_ok());
        CHECK(gpu->copy_from_device(gx.data(), *g_xr, 0, gx.size() * 4).is_ok());
        CHECK(cpu->copy_from_device(cy.data(), *c_yn, 0, cy.size() * 4).is_ok());
        CHECK(gpu->copy_from_device(gy.data(), *g_yn, 0, gy.size() * 4).is_ok());
        const float dt = run_vec_diff(ct, gt), dc = run_vec_diff(co, go), dx = run_vec_diff(cx, gx), dy = run_vec_diff(cy, gy);
        std::printf("  [DFlash2-Conv/Tap %s] tap=%.6f conv=%.6f xres=%.6f ynorm=%.6f\n",
                    gpu->info().id.c_str(), dt, dc, dx, dy);
        CHECK(dt < 1e-6f && dc < 1e-5f && dx < 1e-5f && dy < 1e-5f);
    }

    // 2) op_row_topk parity (cols=5000, k=16, rows=8)
    {
        constexpr uint32_t R = 8, C = 5000, K = 16;
        std::vector<float> logits(R * C);
        for (std::size_t i = 0; i < logits.size(); ++i) logits[i] = std::sin(static_cast<float>(i) * 0.173f) * 4.0f;
        auto cl = *cpu->allocate(logits.size() * 4), gl = *gpu->allocate(logits.size() * 4);
        auto ci = *cpu->allocate(R * K * 4), gi = *gpu->allocate(R * K * 4);
        auto cv = *cpu->allocate(R * K * 4), gv = *gpu->allocate(R * K * 4);
        CHECK(cpu->copy_to_device(*cl, 0, logits.data(), logits.size() * 4).is_ok());
        CHECK(gpu->copy_to_device(*gl, 0, logits.data(), logits.size() * 4).is_ok());
        CHECK(cpu->op_row_topk(cpu->default_stream(), *cl, *ci, *cv, R, C, K).is_ok());
        CHECK(gpu->op_row_topk(gpu->default_stream(), *gl, *gi, *gv, R, C, K).is_ok());
        CHECK(gpu->synchronize().is_ok());
        std::vector<int32_t> cid(R * K), gid(R * K);
        std::vector<float> cval(R * K), gval(R * K);
        CHECK(cpu->copy_from_device(cid.data(), *ci, 0, cid.size() * 4).is_ok());
        CHECK(gpu->copy_from_device(gid.data(), *gi, 0, gid.size() * 4).is_ok());
        CHECK(cpu->copy_from_device(cval.data(), *cv, 0, cval.size() * 4).is_ok());
        CHECK(gpu->copy_from_device(gval.data(), *gv, 0, gval.size() * 4).is_ok());
        CHECK(cid == gid);
        CHECK(run_vec_diff(cval, gval) < 1e-6f);
        std::printf("  [DFlash2-RowTopK %s] exact_ids=%d val_diff=%.6f\n",
                    gpu->info().id.c_str(), int(cid == gid), run_vec_diff(cval, gval));
    }

    // 3) op_gemm_nf2g32 (M=1,4,16) + op_fused_gate_up_silu_nf2g32 (M=16) parity
    {
        constexpr uint32_t N = 133, K = 256, NG = K / 32u, NT = (N + 7u) / 8u;
        const std::size_t qs_bytes = static_cast<std::size_t>(NT) * NG * 8u * 8u;
        const std::size_t sc_bytes = static_cast<std::size_t>(NT) * NG * 8u * 2u;
        const std::size_t sc_off = (qs_bytes + 15u) & ~std::size_t(15u);
        std::vector<uint8_t> wg(sc_off + sc_bytes), wu(sc_off + sc_bytes);
        for (std::size_t i = 0; i < qs_bytes; ++i) {
            wg[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
            wu[i] = static_cast<uint8_t>((i * 41u + 7u) & 0xFFu);
        }
        auto* sg = reinterpret_cast<uint16_t*>(wg.data() + sc_off);
        auto* su = reinterpret_cast<uint16_t*>(wu.data() + sc_off);
        for (std::size_t i = 0; i < NT * NG * 8u; ++i) {
            sg[i] = si::f32_to_f16(0.05f + 0.03f * std::sin(static_cast<float>(i) * 0.13f));
            su[i] = si::f32_to_f16(0.05f + 0.03f * std::cos(static_cast<float>(i) * 0.17f));
        }
        auto c_wg = *cpu->allocate(wg.size()), g_wg = *gpu->allocate(wg.size());
        auto c_wu = *cpu->allocate(wu.size()), g_wu = *gpu->allocate(wu.size());
        CHECK(cpu->copy_to_device(*c_wg, 0, wg.data(), wg.size()).is_ok());
        CHECK(gpu->copy_to_device(*g_wg, 0, wg.data(), wg.size()).is_ok());
        CHECK(cpu->copy_to_device(*c_wu, 0, wu.data(), wu.size()).is_ok());
        CHECK(gpu->copy_to_device(*g_wu, 0, wu.data(), wu.size()).is_ok());

        for (uint32_t M : {1u, 4u, 16u, 37u, 131u}) {
            std::vector<float> a(M * K);
            for (std::size_t i = 0; i < a.size(); ++i) a[i] = std::sin(static_cast<float>(i) * 0.067f) * 0.7f;
            auto ca = *cpu->allocate(a.size() * 4), ga = *gpu->allocate(a.size() * 4);
            auto cc = *cpu->allocate(M * N * 4), gc = *gpu->allocate(M * N * 4);
            CHECK(cpu->copy_to_device(*ca, 0, a.data(), a.size() * 4).is_ok());
            CHECK(gpu->copy_to_device(*ga, 0, a.data(), a.size() * 4).is_ok());
            CHECK(cpu->op_gemm_nf2g32(cpu->default_stream(), *ca, *c_wg, *cc, M, N, K, sc_off, 1.0f).is_ok());
            CHECK(gpu->op_gemm_nf2g32(gpu->default_stream(), *ga, *g_wg, *gc, M, N, K, sc_off, 1.0f).is_ok());
            CHECK(gpu->synchronize().is_ok());
            std::vector<float> co(M * N), go(M * N);
            CHECK(cpu->copy_from_device(co.data(), *cc, 0, co.size() * 4).is_ok());
            CHECK(gpu->copy_from_device(go.data(), *gc, 0, go.size() * 4).is_ok());
            const float md = run_vec_diff(co, go);
            std::printf("  [DFlash2-NF2G32 %s M=%u] max_diff=%.6f\n", gpu->info().id.c_str(), M, md);
            CHECK(md < 5e-3f);
            if (M == 16u) {
                CHECK(cpu->op_fused_gate_up_silu_nf2g32(cpu->default_stream(), *ca, *c_wg, sc_off, *c_wu, sc_off, *cc, M, N, K).is_ok());
                CHECK(gpu->op_fused_gate_up_silu_nf2g32(gpu->default_stream(), *ga, *g_wg, sc_off, *g_wu, sc_off, *gc, M, N, K).is_ok());
                CHECK(gpu->synchronize().is_ok());
                CHECK(cpu->copy_from_device(co.data(), *cc, 0, co.size() * 4).is_ok());
                CHECK(gpu->copy_from_device(go.data(), *gc, 0, go.size() * 4).is_ok());
                const float mdf = run_vec_diff(co, go);
                std::printf("  [DFlash2-FusedGU-NF2G32 %s M=16] max_diff=%.6f\n", gpu->info().id.c_str(), mdf);
                CHECK(mdf < 5e-3f);
            }
        }
    }

    // 4) op_postnorm_add_rmsnorm parity (Muse Glimmer post_add_one=true, next_add_one=false & Gemma4 false/false)
    {
        constexpr uint32_t R = 6, C = 512;
        std::vector<float> a(R * C), b(R * C), wp(C), wn(C);
        for (std::size_t i = 0; i < a.size(); ++i) {
            a[i] = std::sin(static_cast<float>(i) * 0.041f);
            b[i] = std::cos(static_cast<float>(i) * 0.053f);
        }
        for (uint32_t c = 0; c < C; ++c) {
            wp[c] = 0.2f * std::sin(static_cast<float>(c) * 0.07f);
            wn[c] = 0.9f + 0.1f * std::cos(static_cast<float>(c) * 0.11f);
        }
        auto ca = *cpu->allocate(a.size() * 4), ga = *gpu->allocate(a.size() * 4);
        auto cb = *cpu->allocate(b.size() * 4), gb = *gpu->allocate(b.size() * 4);
        auto cwp = *cpu->allocate(C * 4), gwp = *gpu->allocate(C * 4);
        auto cwn = *cpu->allocate(C * 4), gwn = *gpu->allocate(C * 4);
        auto ch = *cpu->allocate(a.size() * 4), gh = *gpu->allocate(a.size() * 4);
        auto cy = *cpu->allocate(a.size() * 4), gy = *gpu->allocate(a.size() * 4);
        CHECK(cpu->copy_to_device(*ca, 0, a.data(), a.size() * 4).is_ok());
        CHECK(gpu->copy_to_device(*ga, 0, a.data(), a.size() * 4).is_ok());
        CHECK(cpu->copy_to_device(*cb, 0, b.data(), b.size() * 4).is_ok());
        CHECK(gpu->copy_to_device(*gb, 0, b.data(), b.size() * 4).is_ok());
        CHECK(cpu->copy_to_device(*cwp, 0, wp.data(), C * 4).is_ok());
        CHECK(gpu->copy_to_device(*gwp, 0, wp.data(), C * 4).is_ok());
        CHECK(cpu->copy_to_device(*cwn, 0, wn.data(), C * 4).is_ok());
        CHECK(gpu->copy_to_device(*gwn, 0, wn.data(), C * 4).is_ok());
        for (bool p1 : {true, false}) {
            CHECK(cpu->op_postnorm_add_rmsnorm(cpu->default_stream(), *ca, *cb, *cwp, *cwn, *ch, *cy, R, C, 1e-8f, p1, 1e-6f, false).is_ok());
            CHECK(gpu->op_postnorm_add_rmsnorm(gpu->default_stream(), *ga, *gb, *gwp, *gwn, *gh, *gy, R, C, 1e-8f, p1, 1e-6f, false).is_ok());
            CHECK(gpu->synchronize().is_ok());
            std::vector<float> cho(R * C), gho(R * C), cyo(R * C), gyo(R * C);
            CHECK(cpu->copy_from_device(cho.data(), *ch, 0, cho.size() * 4).is_ok());
            CHECK(gpu->copy_from_device(gho.data(), *gh, 0, gho.size() * 4).is_ok());
            CHECK(cpu->copy_from_device(cyo.data(), *cy, 0, cyo.size() * 4).is_ok());
            CHECK(gpu->copy_from_device(gyo.data(), *gy, 0, gyo.size() * 4).is_ok());
            const float dh = run_vec_diff(cho, gho), dy = run_vec_diff(cyo, gyo);
            std::printf("  [PostNormAddRMSNorm %s add1=%d] h=%.6f y=%.6f\n", gpu->info().id.c_str(), int(p1), dh, dy);
            CHECK(dh < 1e-5f && dy < 1e-5f);
        }
    }

    // 5) DFlash2 verify CUDA graph capture/replay parity:
    //    Pre-warmed BF16 cuBLAS TC GEMM (M=16, N=1024) + multi-token QK-norm/RoPE/KV-store (F16)
    //    + split-K GQA attention + tap copy + batched argmax replayed across multiple dynamic positions.
    if (gpu->supports_decode_graph()) {
        constexpr uint32_t B = 16u, NH = 4u, NKV = 2u, HD = 128u, N_LM = 1024u, K_DIM = NH * HD;
        constexpr uint32_t MAX_SEQ = 96u, N_TAPS = 2u;
        constexpr uint32_t kSlot = 1u;

        std::vector<float> q_in(B * NH * HD), k_in(B * NKV * HD), v_in(B * NKV * HD);
        std::vector<float> qw(HD, 1.0f), kw(HD, 1.0f);
        std::vector<uint16_t> lm_bf16(static_cast<std::size_t>(N_LM) * K_DIM);
        for (std::size_t i = 0; i < q_in.size(); ++i) q_in[i] = 0.25f * std::sin(static_cast<float>(i) * 0.037f);
        for (std::size_t i = 0; i < k_in.size(); ++i) k_in[i] = 0.25f * std::cos(static_cast<float>(i) * 0.043f);
        for (std::size_t i = 0; i < v_in.size(); ++i) v_in[i] = 0.25f * std::sin(static_cast<float>(i) * 0.029f + 0.5f);
        for (uint32_t d = 0; d < HD; ++d) {
            qw[d] = 0.9f + 0.1f * std::cos(static_cast<float>(d) * 0.07f);
            kw[d] = 0.9f + 0.1f * std::sin(static_cast<float>(d) * 0.09f);
        }
        for (std::size_t i = 0; i < lm_bf16.size(); ++i) {
            lm_bf16[i] = f32_to_bf16(0.08f * std::sin(static_cast<float>(i) * 0.013f));
        }

        const std::size_t kv_words = static_cast<std::size_t>(MAX_SEQ) * NKV * (HD / 2u);
        auto gq0 = *gpu->allocate(q_in.size() * 4), gk0 = *gpu->allocate(k_in.size() * 4), gv0 = *gpu->allocate(v_in.size() * 4);
        auto gq_w = *gpu->allocate(HD * 4), gk_w = *gpu->allocate(HD * 4);
        auto g_kcache = *gpu->allocate(kv_words * 4), g_vcache = *gpu->allocate(kv_words * 4);
        auto g_kcache_ref = *gpu->allocate(kv_words * 4), g_vcache_ref = *gpu->allocate(kv_words * 4);
        auto g_aout = *gpu->allocate(q_in.size() * 4), g_tap = *gpu->allocate(static_cast<std::size_t>(B) * N_TAPS * K_DIM * 4);
        auto g_lm = *gpu->allocate(lm_bf16.size() * 2), g_logits = *gpu->allocate(static_cast<std::size_t>(B) * N_LM * 4);
        CHECK(gpu->copy_to_device(*gq_w, 0, qw.data(), HD * 4).is_ok());
        CHECK(gpu->copy_to_device(*gk_w, 0, kw.data(), HD * 4).is_ok());
        CHECK(gpu->copy_to_device(*g_lm, 0, lm_bf16.data(), lm_bf16.size() * 2).is_ok());

        std::vector<uint32_t> z_kv(kv_words, 0u);
        CHECK(gpu->copy_to_device(*g_kcache, 0, z_kv.data(), kv_words * 4).is_ok());
        CHECK(gpu->copy_to_device(*g_vcache, 0, z_kv.data(), kv_words * 4).is_ok());
        CHECK(gpu->copy_to_device(*g_kcache_ref, 0, z_kv.data(), kv_words * 4).is_ok());
        CHECK(gpu->copy_to_device(*g_vcache_ref, 0, z_kv.data(), kv_words * 4).is_ok());

        auto run_body = [&](si::Buffer& kc, si::Buffer& vc, uint32_t pos_off) {
            si::Stream& s = gpu->default_stream();
            si::QkNormRopeParams qp{};
            qp.tokens = B; qp.n_q_heads = NH; qp.n_kv_heads = NKV; qp.head_dim = HD;
            qp.pos_offset = pos_off; qp.theta = 10000.0f; qp.eps = 1e-6f; qp.neox_style = true;
            CHECK(gpu->op_qk_norm_rope_kv_store(s, *gq0, *gk0, *gv0, gq_w.get(), gk_w.get(), kc, vc, qp, si::KVDType::F16).is_ok());
            si::AttentionParams ap{};
            ap.seq_q = B; ap.seq_kv = pos_off + B; ap.n_heads = NH; ap.n_kv_heads = NKV; ap.head_dim = HD;
            ap.pos_offset = pos_off; ap.causal = true; ap.kv_dtype = si::KVDType::F16;
            CHECK(gpu->op_attention(s, *gq0, kc, vc, *g_aout, ap).is_ok());
            CHECK(gpu->op_dflash_tap_copy(s, *g_aout, *g_tap, 0u, B, K_DIM, 1u, N_TAPS).is_ok());
            si::GemmParams gp{};
            gp.M = B; gp.N = N_LM; gp.K = K_DIM; gp.trans_b = true; gp.b_dtype = si::DType::BF16;
            CHECK(gpu->op_gemm(s, *g_aout, *g_lm, *g_logits, gp).is_ok());
            CHECK(gpu->op_argmax_batch_launch(s, *g_logits, B, N_LM).is_ok());
        };

        // Warmup at pos=0 so cuBLAS/splitK scratch buffers are pre-allocated before capture.
        CHECK(gpu->copy_to_device(*gq0, 0, q_in.data(), q_in.size() * 4).is_ok());
        CHECK(gpu->copy_to_device(*gk0, 0, k_in.data(), k_in.size() * 4).is_ok());
        CHECK(gpu->copy_to_device(*gv0, 0, v_in.data(), v_in.size() * 4).is_ok());
        run_body(*g_kcache, *g_vcache, 0u);
        CHECK(gpu->copy_to_device(*gq0, 0, q_in.data(), q_in.size() * 4).is_ok());
        run_body(*g_kcache_ref, *g_vcache_ref, 0u);
        CHECK(gpu->synchronize().is_ok());

        // Capture graph at pos=16.
        gpu->invalidate_decode_graph(kSlot);
        CHECK(gpu->begin_decode_graph_capture(16u, kSlot).is_ok());
        run_body(*g_kcache, *g_vcache, 16u);
        CHECK(gpu->end_decode_graph_capture(kSlot).is_ok());

        // Replay graph at two distinct dynamic positions (16 and 32) and compare against eager execution.
        float worst_logit_diff = 0.0f;
        float worst_tap_diff = 0.0f;
        bool all_argmax_exact = true;
        for (uint32_t pos_step : {16u, 32u}) {
            CHECK(gpu->copy_to_device(*gq0, 0, q_in.data(), q_in.size() * 4).is_ok());
            CHECK(gpu->copy_to_device(*gk0, 0, k_in.data(), k_in.size() * 4).is_ok());
            CHECK(gpu->copy_to_device(*gv0, 0, v_in.data(), v_in.size() * 4).is_ok());
            CHECK(gpu->launch_decode_graph(pos_step, kSlot).is_ok());
            std::vector<int32_t> arg_graph(B, -1);
            CHECK(gpu->read_argmax_results(gpu->default_stream(), arg_graph.data(), B).is_ok());
            std::vector<float> log_graph(static_cast<std::size_t>(B) * N_LM);
            std::vector<float> tap_graph(static_cast<std::size_t>(B) * N_TAPS * K_DIM);
            CHECK(gpu->copy_from_device(log_graph.data(), *g_logits, 0, log_graph.size() * 4).is_ok());
            CHECK(gpu->copy_from_device(tap_graph.data(), *g_tap, 0, tap_graph.size() * 4).is_ok());

            CHECK(gpu->copy_to_device(*gq0, 0, q_in.data(), q_in.size() * 4).is_ok());
            CHECK(gpu->copy_to_device(*gk0, 0, k_in.data(), k_in.size() * 4).is_ok());
            CHECK(gpu->copy_to_device(*gv0, 0, v_in.data(), v_in.size() * 4).is_ok());
            run_body(*g_kcache_ref, *g_vcache_ref, pos_step);
            std::vector<int32_t> arg_ref(B, -2);
            CHECK(gpu->read_argmax_results(gpu->default_stream(), arg_ref.data(), B).is_ok());
            std::vector<float> log_ref(static_cast<std::size_t>(B) * N_LM);
            std::vector<float> tap_ref(static_cast<std::size_t>(B) * N_TAPS * K_DIM);
            CHECK(gpu->copy_from_device(log_ref.data(), *g_logits, 0, log_ref.size() * 4).is_ok());
            CHECK(gpu->copy_from_device(tap_ref.data(), *g_tap, 0, tap_ref.size() * 4).is_ok());

            worst_logit_diff = std::max(worst_logit_diff, run_vec_diff(log_ref, log_graph));
            worst_tap_diff = std::max(worst_tap_diff, run_vec_diff(tap_ref, tap_graph));
            for (uint32_t t = 0u; t < B; ++t) {
                if (arg_graph[t] != arg_ref[t]) all_argmax_exact = false;
            }
        }
        gpu->invalidate_decode_graph(kSlot);
        std::printf("  [DFlash2-VerifyGraph %s B=%u] logit_diff=%.6f tap_diff=%.6f argmax_exact=%d\n",
                    gpu->info().id.c_str(), B, worst_logit_diff, worst_tap_diff, int(all_argmax_exact));
        CHECK(worst_logit_diff < 5e-4f);
        CHECK(worst_tap_diff < 5e-4f);
        CHECK(all_argmax_exact);
    }
}


void test_museglimmer_e2e_gpu_parity() {
    si::DeviceRegistry reg;
    if (!reg.discover().is_ok()) return;
    si::Device* cpu = reg.find_device("cpu:0");
    std::vector<si::Device*> gpus;
    if (auto* d = reg.find_device("hip:0")) gpus.push_back(d);
    if (auto* d = reg.find_device("cuda:0")) gpus.push_back(d);
    if (auto* d = reg.find_device("vulkan:0")) gpus.push_back(d);
    if (!cpu || gpus.empty()) return;

    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "si_test_museglimmer_e2e";
    fs::create_directories(dir);

    constexpr uint32_t V = 64, H = 128, FF = 256, NH = 4, NKV = 2, HD = 32, NL = 2;
    {
        std::ofstream f(dir / "config.json");
        f << R"({
  "model_type": "muse_glimmer",
  "vocab_size": 64,
  "hidden_size": 128,
  "intermediate_size": 256,
  "num_hidden_layers": 2,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "head_dim": 32,
  "max_position_embeddings": 128,
  "rms_norm_eps": 1e-6,
  "post_norm_eps": 1e-8,
  "qk_scale_factor": 3.87,
  "output_multiplier": 0.196116,
  "final_logit_softcapping": 30.0,
  "sliding_window": 32,
  "sliding_window_pattern": 2,
  "layer_rope_theta": [10000.0, 0.0],
  "tie_word_embeddings": false
})";
    }

    // Build single safetensors file with F32 norms + F16 linear/embedding weights
    struct Entry { std::string name; std::string dtype; std::vector<uint64_t> shape; std::vector<uint8_t> bytes; };
    std::vector<Entry> ents;
    auto add_f32 = [&](const std::string& name, std::vector<uint64_t> shape, float base, float amp) {
        uint64_t n = 1; for (auto s : shape) n *= s;
        std::vector<uint8_t> b(n * 4);
        auto* fp = reinterpret_cast<float*>(b.data());
        for (uint64_t i = 0; i < n; ++i) fp[i] = base + amp * std::sin(static_cast<float>(i + ents.size() * 13) * 0.17f);
        ents.push_back({name, "F32", std::move(shape), std::move(b)});
    };
    auto add_f16 = [&](const std::string& name, std::vector<uint64_t> shape, float amp) {
        uint64_t n = 1; for (auto s : shape) n *= s;
        std::vector<uint8_t> b(n * 2);
        auto* hp = reinterpret_cast<uint16_t*>(b.data());
        for (uint64_t i = 0; i < n; ++i) hp[i] = si::f32_to_f16(amp * std::sin(static_cast<float>(i + ents.size() * 29) * 0.091f));
        ents.push_back({name, "F16", std::move(shape), std::move(b)});
    };

    add_f16("model.embed_tokens.weight", {V, H}, 0.4f);
    add_f32("model.norm.weight", {H}, 1.0f, 0.05f);
    add_f16("lm_head.weight", {V, H}, 0.15f);
    for (uint32_t l = 0; l < NL; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        add_f32(p + "input_layernorm.weight", {H}, 0.05f, 0.05f);
        add_f32(p + "post_attention_layernorm.weight", {H}, 0.05f, 0.05f);
        add_f32(p + "pre_feedforward_layernorm.weight", {H}, 0.05f, 0.05f);
        add_f32(p + "post_feedforward_layernorm.weight", {H}, 0.05f, 0.05f);
        add_f16(p + "self_attn.q_proj.weight", {NH * HD, H}, 0.12f);
        add_f16(p + "self_attn.gate_proj.weight", {NH * HD, H}, 0.12f);
        add_f16(p + "self_attn.k_proj.weight", {NKV * HD, H}, 0.12f);
        add_f16(p + "self_attn.v_proj.weight", {NKV * HD, H}, 0.12f);
        add_f16(p + "self_attn.o_proj.weight", {H, NH * HD}, 0.12f);
        add_f16(p + "mlp.gate_proj.weight", {FF, H}, 0.10f);
        add_f16(p + "mlp.up_proj.weight", {FF, H}, 0.10f);
        add_f16(p + "mlp.down_proj.weight", {H, FF}, 0.10f);
    }

    std::string hdr = "{";
    uint64_t off = 0;
    for (std::size_t i = 0; i < ents.size(); ++i) {
        if (i) hdr += ",";
        hdr += "\"" + ents[i].name + "\":{\"dtype\":\"" + ents[i].dtype + "\",\"shape\":[";
        for (std::size_t j = 0; j < ents[i].shape.size(); ++j) {
            if (j) hdr += ",";
            hdr += std::to_string(ents[i].shape[j]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + ents[i].bytes.size()) + "]}";
        off += ents[i].bytes.size();
    }
    hdr += "}";
    while (hdr.size() % 8 != 0) hdr.push_back(' ');
    {
        std::ofstream sf(dir / "model.safetensors", std::ios::binary);
        uint64_t hl = hdr.size();
        sf.write(reinterpret_cast<const char*>(&hl), 8);
        sf.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        for (const auto& e : ents) sf.write(reinterpret_cast<const char*>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
    }

    auto ar_or = si::load_safetensors(dir.string());
    CHECK(ar_or.is_ok());
    if (!ar_or) { fs::remove_all(dir); return; }
    const auto& cfg = (*ar_or)->config;
    CHECK(cfg.arch == "museglimmer");
    CHECK(cfg.embed_norm && cfg.weightless_qk_norm && cfg.separate_attn_gate);

    auto pl_cpu = si::PlacementPlanner::plan(cfg, {cpu}, {});
    CHECK(pl_cpu.is_ok());
    auto m_cpu = si::TransformerModel::load(**ar_or, *pl_cpu, 64, si::KVDType::F16);
    CHECK(m_cpu.is_ok());
    const std::vector<int32_t> prompt = {1, 5, 11, 17, 23, 31};
    auto lc = m_cpu ? (*m_cpu)->forward(prompt, 0) : si::StatusOr<std::vector<float>>(si::Status::invalid_argument(""));
    auto dc = m_cpu ? (*m_cpu)->forward(std::vector<int32_t>{42}, static_cast<uint32_t>(prompt.size())) : si::StatusOr<std::vector<float>>(si::Status::invalid_argument(""));
    CHECK(lc.is_ok() && dc.is_ok());
    for (si::Device* gpu : gpus) {
        auto pl_gpu = si::PlacementPlanner::plan(cfg, {gpu}, {});
        CHECK(pl_gpu.is_ok());
        auto m_gpu = si::TransformerModel::load(**ar_or, *pl_gpu, 64, si::KVDType::F16);
        CHECK(m_gpu.is_ok());
        if (lc && dc && m_gpu) {
            auto lg = (*m_gpu)->forward(prompt, 0);
            auto dg = (*m_gpu)->forward(std::vector<int32_t>{42}, static_cast<uint32_t>(prompt.size()));
            CHECK(lg.is_ok() && dg.is_ok());
            float md_pref = 0.0f, md_dec = 0.0f;
            if (lg) for (std::size_t i = 0; i < lc->size(); ++i) md_pref = std::max(md_pref, std::fabs((*lc)[i] - (*lg)[i]));
            if (dg) for (std::size_t i = 0; i < dc->size(); ++i) md_dec = std::max(md_dec, std::fabs((*dc)[i] - (*dg)[i]));
            std::printf("  [MuseGlimmer-E2E %s vs cpu:0] prefill_diff=%.6f decode_diff=%.6f\n",
                        gpu->info().id.c_str(), md_pref, md_dec);
            CHECK(md_pref < 5e-3f && md_dec < 5e-3f);
        }
    }
    fs::remove_all(dir);
}

} // namespace


void test_planner_gemma4_31b_exact_sizing() {
    // Gemma 4 31B Dense NVFP4 shape: 60 layers, H=5376, FF=21504, nh=32, vocab=262144.
    // 50 sliding layers (hd=256, kv=16) + 10 global layers (hd=512, kv=4, k_eq_v=true).
    si::ModelConfig cfg{};
    cfg.arch = "gemma4";
    cfg.num_layers = 60;
    cfg.hidden_size = 5376;
    cfg.intermediate_size = 21504;
    cfg.num_heads = 32;
    cfg.num_kv_heads = 16;
    cfg.head_dim = 512; // global head_dim
    cfg.vocab_size = 262144;
    cfg.sliding_window = 1024;
    cfg.sliding_window_pattern = 6;
    cfg.attn_k_eq_v = true;
    cfg.weight_bytes_per_param = 0.625f;
    cfg.layer_head_dim.resize(60, 256);
    cfg.layer_kv_heads.resize(60, 16);
    cfg.layer_is_full_attn.resize(60, 0);
    for (uint32_t l = 5; l < 60; l += 6) {
        cfg.layer_head_dim[l] = 512;
        cfg.layer_kv_heads[l] = 4;
        cfg.layer_is_full_attn[l] = 1;
    }

    si::DeviceInfo cpu_info{};
    cpu_info.id = "cpu:0";
    cpu_info.backend_name = "cpu";
    cpu_info.kind = si::DeviceKind::Cpu;
    cpu_info.mem_total_bytes = 72ULL << 30;
    cpu_info.mem_avail_bytes = 64ULL << 30;
    cpu_info.bw_read_gbps = 50.0;
    cpu_info.supported_ops = si::OpBit::CoreM0;

    si::DeviceInfo cuda_info{};
    cuda_info.id = "cuda:0";
    cuda_info.backend_name = "cuda";
    cuda_info.kind = si::DeviceKind::DiscreteGpu;
    cuda_info.mem_total_bytes = 16ULL << 30;
    cuda_info.mem_avail_bytes = static_cast<uint64_t>(15.6 * 1024.0 * 1024.0 * 1024.0);
    cuda_info.bw_read_gbps = 930.0;
    cuda_info.supported_ops = si::OpBit::CoreM0;

    MockPlanDevice cpu(cpu_info);
    MockPlanDevice cuda(cuda_info);

    auto p31 = si::PlacementPlanner::plan(cfg, {&cuda, &cpu});
    CHECK(p31.is_ok());
    if (p31) {
        uint32_t gpu_layers = 0;
        for (const auto& lp : p31->layers) {
            if (lp.attn_device == &cuda) ++gpu_layers;
        }
        // Exact sliding+global sizing keeps >= 50 of 60 layers in 15.6 GiB CUDA VRAM (vs ~44 with global hd=512).
        CHECK(gpu_layers >= 50u);
    }

    // Gemma 4 E4B (42 layers, H=2560, FF=10240, 18 shared-KV layers + PLE=256) fits 100% in 15.6 GiB CUDA VRAM.
    si::ModelConfig cfg_e4b{};
    cfg_e4b.arch = "gemma4";
    cfg_e4b.num_layers = 42;
    cfg_e4b.hidden_size = 2560;
    cfg_e4b.intermediate_size = 10240;
    cfg_e4b.num_heads = 8;
    cfg_e4b.num_kv_heads = 2;
    cfg_e4b.head_dim = 512;
    cfg_e4b.vocab_size = 262144;
    cfg_e4b.num_kv_shared_layers = 18;
    cfg_e4b.gemma4_ple_dim = 256;
    cfg_e4b.weight_bytes_per_param = 0.625f;
    cfg_e4b.layer_kv_source.resize(42);
    for (uint32_t l = 0; l < 42; ++l) cfg_e4b.layer_kv_source[l] = (l < 24) ? l : (l - 18);
    auto pe4 = si::PlacementPlanner::plan(cfg_e4b, {&cuda, &cpu});
    CHECK(pe4.is_ok());
    if (pe4) {
        CHECK(pe4->cross_device_cuts == 0u);
        CHECK(pe4->layers.size() == 42u && pe4->layers.back().attn_device == &cuda);
    }

    // Desktop dGPU + iGPU + CPU (RTX 5080 + Intel UHD 770 Xe-LP + i7-14700K):
    // 1) Fit-in-dGPU model stays 100% on cuda:0 (must NOT split onto slow iGPU).
    // 2) Oversized dense model packs cuda:0 first, spilling overflow to faster of {iGPU, CPU}.
    // 3) Dual dGPU + iGPU + CPU splits across the two dGPUs only (excludes slow iGPU).
    {
        si::DeviceInfo igpu_fast{};
        igpu_fast.id = "vulkan:0";
        igpu_fast.backend_name = "vulkan";
        igpu_fast.arch = "xe_lp";
        igpu_fast.kind = si::DeviceKind::IntegratedGpu;
        igpu_fast.mem_total_bytes = 36ULL << 30;
        igpu_fast.mem_avail_bytes = 36ULL << 30;
        igpu_fast.bw_read_gbps = 65.0; // faster than 50 GB/s CPU
        igpu_fast.unified_memory = true;
        igpu_fast.supported_ops = si::OpBit::CoreM0;
        MockPlanDevice igpu_f(igpu_fast);

        si::DeviceInfo igpu_slow = igpu_fast;
        igpu_slow.bw_read_gbps = 40.0; // slower than 50 GB/s CPU
        MockPlanDevice igpu_s(igpu_slow);

        // (1) Fit-in-dGPU model stays 100% on RTX 5080
        auto p_fit = si::PlacementPlanner::plan(cfg_e4b, {&cuda, &igpu_f, &cpu});
        CHECK(p_fit.is_ok());
        if (p_fit) {
            CHECK(p_fit->cross_device_cuts == 0u);
            CHECK(p_fit->active_devices.size() == 1u && p_fit->active_devices[0] == &cuda);
        }

        // (2a) Oversized dense spills overflow to faster iGPU (65 > 50 GB/s)
        auto p_igpu = si::PlacementPlanner::plan(cfg, {&cuda, &igpu_f, &cpu});
        CHECK(p_igpu.is_ok());
        if (p_igpu) {
            uint32_t n_cuda = 0, n_igpu = 0;
            for (const auto& lp : p_igpu->layers) {
                if (lp.attn_device == &cuda) ++n_cuda;
                else if (lp.attn_device == &igpu_f) ++n_igpu;
            }
            CHECK(n_cuda >= 50u && n_igpu > 0u && (n_cuda + n_igpu) == cfg.num_layers);
        }

        // (2b) Oversized dense spills overflow to faster CPU when iGPU is slower (40 < 50 GB/s)
        auto p_cpu = si::PlacementPlanner::plan(cfg, {&cuda, &igpu_s, &cpu});
        CHECK(p_cpu.is_ok());
        if (p_cpu) {
            uint32_t n_cuda = 0, n_cpu = 0;
            for (const auto& lp : p_cpu->layers) {
                if (lp.attn_device == &cuda) ++n_cuda;
                else if (lp.attn_device == &cpu) ++n_cpu;
            }
            CHECK(n_cuda >= 50u && n_cpu > 0u && (n_cuda + n_cpu) == cfg.num_layers);
        }

        // (2c) Unprobed (--inspect / --no-probe) Intel UHD 770 (xe_lp) + CPU must spill to cpu:0 & keep lm_head on cuda:0
        si::DeviceInfo igpu_unprobed = igpu_fast;
        igpu_unprobed.bw_read_gbps = 0.0;
        si::DeviceInfo cpu_unprobed = cpu_info;
        cpu_unprobed.bw_read_gbps = 0.0;
        MockPlanDevice igpu_u(igpu_unprobed), cpu_u(cpu_unprobed);
        auto p_unprobed = si::PlacementPlanner::plan(cfg, {&cuda, &igpu_u, &cpu_u});
        CHECK(p_unprobed.is_ok());
        if (p_unprobed) {
            uint32_t n_cuda = 0, n_cpu = 0;
            for (const auto& lp : p_unprobed->layers) {
                if (lp.attn_device == &cuda) ++n_cuda;
                else if (lp.attn_device == &cpu_u) ++n_cpu;
            }
            CHECK(n_cuda >= 50u && n_cpu > 0u && (n_cuda + n_cpu) == cfg.num_layers);
            CHECK(p_unprobed->lm_head_device == &cuda);
        }

        // (2d) Inverted APU hybrid (i7-14700K CPU > UHD 770 xe_lp) selects cpu:0 primary + vulkan:0 co-prefill,
        // while AMD APU (780M > Zen 4) stays vulkan:0 primary + cpu:0 co-prefill.
        {
            si::DeviceInfo cpu_g1 = cpu_info;
            cpu_g1.coherent_host_group_id = 1u;
            cpu_g1.bw_read_gbps = 115.0;
            si::DeviceInfo uhd_g1 = igpu_fast;
            uhd_g1.coherent_host_group_id = 1u;
            uhd_g1.bw_read_gbps = 17.0;
            MockPlanDevice c_intel(cpu_g1), g_uhd(uhd_g1);
            si::PlacementOptions apu_opts{};
            apu_opts.enable_apu_hybrid = true;
            auto p_inv = si::PlacementPlanner::plan(cfg_e4b, {&g_uhd, &c_intel}, apu_opts);
            CHECK(p_inv.is_ok());
            if (p_inv) {
                CHECK(p_inv->parallel_mode == "single");
                CHECK(p_inv->layers.front().attn_device == &c_intel);
                CHECK(p_inv->layers.front().co_prefill_device == nullptr);
            }
            si::DeviceInfo cpu_zen4 = cpu_g1; cpu_zen4.bw_read_gbps = 42.0;
            si::DeviceInfo r780m = uhd_g1; r780m.arch = "gfx1103"; r780m.bw_read_gbps = 71.0;
            MockPlanDevice c_amd(cpu_zen4), g_780m(r780m);
            auto p_amd = si::PlacementPlanner::plan(cfg_e4b, {&g_780m, &c_amd}, apu_opts);
            CHECK(p_amd.is_ok());
            if (p_amd) {
                CHECK(p_amd->parallel_mode == "apu_hybrid");
                CHECK(p_amd->layers.front().attn_device == &g_780m);
                CHECK(p_amd->layers.front().co_prefill_device == &c_amd);
            }
        }

        // (3) Dual dGPU + iGPU + CPU splits across dGPUs only
        si::DeviceInfo cuda1_info = cuda_info;
        cuda1_info.id = "cuda:1";
        cuda1_info.device_index = 1;
        MockPlanDevice cuda1(cuda1_info);
        auto p_2dgpu = si::PlacementPlanner::plan(cfg_e4b, {&cuda, &cuda1, &igpu_f, &cpu});
        CHECK(p_2dgpu.is_ok());
        if (p_2dgpu) {
            for (const auto& lp : p_2dgpu->layers) {
                CHECK(lp.attn_device == &cuda || lp.attn_device == &cuda1);
            }
        }
    }

    // HIP 24 GiB dense spill (Gemma 4 31B Q8_0: 29 GiB layers + 1.4 GiB lm_head + F16 KV cache)
    // must reserve per-layer KV + HIP staging headroom so layer uploads never OOM (<= 41 GPU layers).
    si::DeviceInfo hip_info = cuda_info;
    hip_info.id = "hip:0";
    hip_info.backend_name = "hip";
    hip_info.mem_total_bytes = 24ULL << 30;
    hip_info.mem_avail_bytes = static_cast<uint64_t>(23.5 * 1024.0 * 1024.0 * 1024.0);
    MockPlanDevice hip(hip_info);
    si::ModelConfig cfg_q8 = cfg;
    cfg_q8.weight_bytes_per_param = 1.0625f;
    cfg_q8.total_layer_bytes = static_cast<uint64_t>(29.0 * 1024.0 * 1024.0 * 1024.0);
    cfg_q8.lm_head_bytes = static_cast<uint64_t>(1.4 * 1024.0 * 1024.0 * 1024.0);
    auto p31_hip = si::PlacementPlanner::plan(cfg_q8, {&hip, &cpu});
    CHECK(p31_hip.is_ok());
    if (p31_hip) {
        uint32_t gpu_layers = 0;
        for (const auto& lp : p31_hip->layers) {
            if (lp.attn_device == &hip) ++gpu_layers;
        }
        CHECK(gpu_layers >= 36u && gpu_layers <= 41u);
        CHECK(p31_hip->lm_head_device == &hip);
    }
}

void test_planner_multigen_and_skus() {
    si::ModelConfig cfg{};
    cfg.arch = "llama";
    cfg.num_layers = 32;
    cfg.hidden_size = 4096;
    cfg.intermediate_size = 14336;
    cfg.num_heads = 32;
    cfg.num_kv_heads = 8;
    cfg.head_dim = 128;
    cfg.vocab_size = 128256;
    cfg.weight_bytes_per_param = 0.5625f;
    cfg.total_layer_bytes = static_cast<uint64_t>(10.0 * 1024.0 * 1024.0 * 1024.0);
    cfg.lm_head_bytes = static_cast<uint64_t>(0.6 * 1024.0 * 1024.0 * 1024.0);

    si::DeviceInfo cpu_info{};
    cpu_info.id = "cpu:0";
    cpu_info.backend_name = "cpu";
    cpu_info.kind = si::DeviceKind::Cpu;
    cpu_info.supported_ops = si::OpBit::CoreM0;
    cpu_info.mem_total_bytes = 64ULL << 30;
    cpu_info.mem_avail_bytes = 60ULL << 30;
    cpu_info.bw_read_gbps = 60.0;
    MockPlanDevice cpu(cpu_info);

    // (1) Intel Arc Alchemist discrete GPU (xe_hpg, unprobed bw=0) + Xe-LP iGPU + CPU:
    //     Alchemist dGPU must be selected as primary (NOT bypassed like xe_lp iGPU).
    si::DeviceInfo arc_info{};
    arc_info.id = "vulkan:0";
    arc_info.backend_name = "vulkan";
    arc_info.arch = "xe_hpg";
    arc_info.kind = si::DeviceKind::DiscreteGpu;
    arc_info.supported_ops = si::OpBit::CoreM0;
    arc_info.mem_total_bytes = 16ULL << 30;
    arc_info.mem_avail_bytes = 15ULL << 30;
    MockPlanDevice arc_a770(arc_info);

    si::DeviceInfo xelp_info{};
    xelp_info.id = "vulkan:1";
    xelp_info.backend_name = "vulkan";
    xelp_info.arch = "xe_lp";
    xelp_info.kind = si::DeviceKind::IntegratedGpu;
    xelp_info.supported_ops = si::OpBit::CoreM0;
    xelp_info.unified_memory = true;
    xelp_info.mem_total_bytes = 32ULL << 30;
    xelp_info.mem_avail_bytes = 32ULL << 30;
    MockPlanDevice xelp(xelp_info);

    auto p_arc = si::PlacementPlanner::plan(cfg, {&arc_a770, &xelp, &cpu});
    CHECK(p_arc.is_ok());
    if (p_arc) {
        CHECK(p_arc->layers.front().attn_device == &arc_a770);
        CHECK(p_arc->lm_head_device == &arc_a770);
    }

    // (2) AMD Vega-20 (gfx906, 16 GiB HBM2, unprobed bw=0) + CPU: full model fits on Vega-20.
    si::DeviceInfo vega_info{};
    vega_info.id = "hip:0";
    vega_info.backend_name = "hip";
    vega_info.arch = "gfx906";
    vega_info.kind = si::DeviceKind::DiscreteGpu;
    vega_info.supported_ops = si::OpBit::CoreM0;
    vega_info.mem_total_bytes = 16ULL << 30;
    vega_info.mem_avail_bytes = 15ULL << 30;
    MockPlanDevice vega20(vega_info);
    auto p_vega = si::PlacementPlanner::plan(cfg, {&vega20, &cpu});
    CHECK(p_vega.is_ok());
    if (p_vega) {
        CHECK(p_vega->layers.front().attn_device == &vega20);
        CHECK(p_vega->layers.back().attn_device == &vega20);
        CHECK(p_vega->lm_head_device == &vega20);
    }

    // (3) NVIDIA Pascal (sm_61, 8 GiB GTX 1070) & small Blackwell (sm_120, 8 GiB RTX 5060) spill cleanly to CPU,
    //     while large Blackwell (sm_120, 32 GiB RTX 5090 / sm_100, 192 GiB B200) holds full model on GPU.
    for (const char* arch : {"sm_61", "sm_120"}) {
        si::DeviceInfo g8{};
        g8.id = "cuda:0";
        g8.backend_name = "cuda";
        g8.arch = arch;
        g8.kind = si::DeviceKind::DiscreteGpu;
        g8.supported_ops = si::OpBit::CoreM0;
        g8.mem_total_bytes = 8ULL << 30;
        g8.mem_avail_bytes = static_cast<uint64_t>(7.5 * 1024.0 * 1024.0 * 1024.0);
        MockPlanDevice dev8(g8);
        auto p8 = si::PlacementPlanner::plan(cfg, {&dev8, &cpu});
        CHECK(p8.is_ok());
        if (p8) {
            uint32_t gpu_l = 0, cpu_l = 0;
            for (const auto& lp : p8->layers) {
                if (lp.attn_device == &dev8) ++gpu_l;
                else if (lp.attn_device == &cpu) ++cpu_l;
            }
            CHECK(gpu_l > 0u && cpu_l > 0u);
            CHECK(p8->lm_head_device == &dev8);
        }
    }
    for (const auto& [arch, gib] : std::vector<std::pair<const char*, uint64_t>>{{"sm_120", 32ULL}, {"sm_100", 192ULL}}) {
        si::DeviceInfo gb{};
        gb.id = "cuda:0";
        gb.backend_name = "cuda";
        gb.arch = arch;
        gb.kind = si::DeviceKind::DiscreteGpu;
        gb.supported_ops = si::OpBit::CoreM0;
        gb.mem_total_bytes = gib << 30;
        gb.mem_avail_bytes = (gib - 2ULL) << 30;
        MockPlanDevice devb(gb);
        auto pb = si::PlacementPlanner::plan(cfg, {&devb, &cpu});
        CHECK(pb.is_ok());
        if (pb) {
            CHECK(pb->layers.front().attn_device == &devb);
            CHECK(pb->layers.back().attn_device == &devb);
            CHECK(pb->lm_head_device == &devb);
        }
    }
}

int main() {
    test_config_parse();
    test_conv_block_masking();
    test_selector_greedy_walk();
    test_planner_cuda_compact_nvfp4();
    test_planner_gemma4_31b_exact_sizing();
    test_planner_multigen_and_skus();
    test_dflash_attn_gpu_parity();
    test_dflash2_ops_and_museglimmer_parity();
    test_museglimmer_e2e_gpu_parity();
    if (g_fails > 0) {
        std::cerr << "test_dflash2: " << g_fails << " failures\n";
        return 1;
    }
    std::cout << "test_dflash2 PASSED\n";
    return 0;
}
