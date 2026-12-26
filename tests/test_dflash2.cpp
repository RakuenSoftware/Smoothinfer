#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

#include "arch/dflash2.h"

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

} // namespace

int main() {
    test_config_parse();
    test_conv_block_masking();
    test_selector_greedy_walk();
    if (g_fails > 0) {
        std::cerr << "test_dflash2: " << g_fails << " failures\n";
        return 1;
    }
    std::cout << "test_dflash2 PASSED\n";
    return 0;
}
