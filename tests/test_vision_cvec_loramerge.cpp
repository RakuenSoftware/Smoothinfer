#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "arch/transformer.h"
#include "hal/registry.h"
#include "model/model_config.h"
#include "plan/planner.h"
#include "runtime/cvec.h"
#include "runtime/lora.h"
#include "runtime/vision.h"

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        g_fail++;
    }
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9f;
    float mx = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
    return mx;
}

struct SyntheticArchive {
    si::ModelArchive ar;
    std::vector<std::vector<float>> storage;

    void add_f32(const std::string& name, std::vector<int64_t> shape, float scale, uint32_t seed, float offset = 0.0f) {
        int64_t numel = 1;
        for (int64_t d : shape) numel *= d;
        storage.emplace_back(static_cast<std::size_t>(numel));
        auto& v = storage.back();
        for (std::size_t i = 0; i < v.size(); ++i) {
            v[i] = offset + std::sin(static_cast<float>(i * 11 + seed * 5 + 3) * 0.13f) * scale;
        }
        si::WeightTensor t;
        t.name = name;
        t.dtype = si::DType::F32;
        t.shape = std::move(shape);
        t.data = v.data();
        t.nbytes = v.size() * sizeof(float);
        ar.tensors[name] = t;
    }
};

std::unique_ptr<SyntheticArchive> make_tiny_llm() {
    auto d = std::make_unique<SyntheticArchive>();
    auto& c = d->ar.config;
    c.arch = "llama";
    c.num_layers = 2;
    c.hidden_size = 64;
    c.intermediate_size = 128;
    c.num_heads = 4;
    c.num_kv_heads = 2;
    c.head_dim = 16;
    c.vocab_size = 64;
    c.max_seq_len = 256;
    c.rms_norm_eps = 1e-5f;
    c.rope_theta = 10000.0f;
    c.bos_token_id = 1;
    c.eos_token_id = 2;

    const uint32_t H = c.hidden_size, FF = c.intermediate_size, KV = c.num_kv_heads * c.head_dim;
    d->add_f32("token_embd.weight", {c.vocab_size, H}, 0.25f, 1);
    d->add_f32("output_norm.weight", {H}, 0.05f, 2, 1.0f);
    d->add_f32("output.weight", {c.vocab_size, H}, 0.2f, 3);
    for (uint32_t l = 0; l < c.num_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        d->add_f32(p + "attn_norm.weight", {H}, 0.05f, 10 + l, 1.0f);
        d->add_f32(p + "attn_q.weight", {H, H}, 0.12f, 20 + l);
        d->add_f32(p + "attn_k.weight", {KV, H}, 0.12f, 30 + l);
        d->add_f32(p + "attn_v.weight", {KV, H}, 0.12f, 40 + l);
        d->add_f32(p + "attn_output.weight", {H, H}, 0.12f, 50 + l);
        d->add_f32(p + "ffn_norm.weight", {H}, 0.05f, 60 + l, 1.0f);
        d->add_f32(p + "ffn_gate.weight", {FF, H}, 0.10f, 70 + l);
        d->add_f32(p + "ffn_up.weight", {FF, H}, 0.10f, 80 + l);
        d->add_f32(p + "ffn_down.weight", {H, FF}, 0.10f, 90 + l);
    }
    return d;
}

std::unique_ptr<SyntheticArchive> make_tiny_mmproj(si::VisionConfig& vcfg) {
    vcfg = {};
    vcfg.image_size = 16;
    vcfg.patch_size = 8;  // 2x2 = 4 visual patch tokens
    vcfg.num_channels = 3;
    vcfg.hidden_size = 32;
    vcfg.intermediate_size = 64;
    vcfg.num_layers = 2;
    vcfg.num_heads = 4;
    vcfg.projection_dim = 64;  // Matches tiny LLM hidden_size!
    vcfg.has_class_embedding = true;

    auto d = std::make_unique<SyntheticArchive>();
    const uint32_t H = vcfg.hidden_size, FF = vcfg.intermediate_size, P = vcfg.patch_size;
    d->add_f32("v.patch_embd.weight", {H, 3, P, P}, 0.15f, 101);
    d->add_f32("v.patch_embd.bias", {H}, 0.05f, 102);
    d->add_f32("v.class_embd", {H}, 0.1f, 103);
    d->add_f32("v.position_embd.weight", {vcfg.num_tokens(), H}, 0.05f, 104);
    d->add_f32("v.post_ln.weight", {H}, 0.05f, 105, 1.0f);
    d->add_f32("v.post_ln.bias", {H}, 0.02f, 106);
    for (uint32_t l = 0; l < vcfg.num_layers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        d->add_f32(p + "ln1.weight", {H}, 0.05f, 110 + l, 1.0f);
        d->add_f32(p + "ln1.bias", {H}, 0.01f, 120 + l);
        d->add_f32(p + "attn_q.weight", {H, H}, 0.12f, 130 + l);
        d->add_f32(p + "attn_k.weight", {H, H}, 0.12f, 140 + l);
        d->add_f32(p + "attn_v.weight", {H, H}, 0.12f, 150 + l);
        d->add_f32(p + "attn_out.weight", {H, H}, 0.12f, 160 + l);
        d->add_f32(p + "ln2.weight", {H}, 0.05f, 170 + l, 1.0f);
        d->add_f32(p + "ln2.bias", {H}, 0.01f, 180 + l);
        d->add_f32(p + "ffn_up.weight", {FF, H}, 0.10f, 190 + l);
        d->add_f32(p + "ffn_down.weight", {H, FF}, 0.10f, 200 + l);
    }
    d->add_f32("mm.0.weight", {vcfg.projection_dim, H}, 0.15f, 210);
    d->add_f32("mm.0.bias", {vcfg.projection_dim}, 0.02f, 211);
    d->add_f32("mm.2.weight", {vcfg.projection_dim, vcfg.projection_dim}, 0.15f, 212);
    d->add_f32("mm.2.bias", {vcfg.projection_dim}, 0.02f, 213);
    return d;
}

} // namespace

int main() {
    si::DeviceRegistry reg;
    check(reg.discover().is_ok(), "DeviceRegistry::discover");
    si::Device* cpu = reg.find_device("cpu:0");
    si::Device* vk = reg.find_device("vulkan:0");
    si::Device* cuda = reg.find_device("cuda:0");
    si::Device* hip = reg.find_device("hip:0");
    si::Device* xpu = reg.find_device("xpu:1") ? reg.find_device("xpu:1") : reg.find_device("xpu:0");
    si::Device* dev = cuda ? cuda : (hip ? hip : (vk ? vk : (xpu ? xpu : cpu)));
    check(cpu != nullptr && dev != nullptr, "devices present");

    auto llm_data = make_tiny_llm();
    auto plan = si::PlacementPlanner::plan(llm_data->ar.config, {dev});
    check(static_cast<bool>(plan), "plan ok");
    auto model_or = si::TransformerModel::load(llm_data->ar, *plan, 128, si::KVDType::F32);
    check(static_cast<bool>(model_or), "model load ok");
    auto& model = **model_or;

    const std::vector<int32_t> prompt = {1, 5, 11, 17, 23};

    // Baseline logits (no LoRA, no cvec)
    model.reset_kv();
    auto base_logits = model.forward(prompt, 0);
    check(static_cast<bool>(base_logits), "baseline forward ok");

    // 1. Control Vectors: exact Project (orthogonal ablation) & Add modes + CLI spec parser
    {
        auto sp1 = si::parse_cvec_spec("/tmp/refusal.gguf:1.25:project");
        check(static_cast<bool>(sp1) && sp1->path == "/tmp/refusal.gguf" &&
              std::fabs(sp1->scale - 1.25f) < 1e-6f && sp1->mode == si::CvecMode::Project,
              "parse_cvec_spec project");
        auto sp2 = si::parse_cvec_spec("/tmp/cheerful.gguf:0.5:add");
        check(static_cast<bool>(sp2) && sp2->mode == si::CvecMode::Add, "parse_cvec_spec add");

        // Exact orthogonality check on Project mode (s = 1.0 -> (h' . v) == 0)
        auto cv_proj = si::ControlVector::create("test_proj", 64, 1.0f, si::CvecMode::Project);
        std::vector<float> dir(64);
        for (uint32_t d = 0; d < 64; ++d) dir[d] = std::cos(static_cast<float>(d) * 0.37f);
        cv_proj->set_layer_direction(0, dir);

        std::vector<float> h_vec(64);
        for (uint32_t d = 0; d < 64; ++d) h_vec[d] = std::sin(static_cast<float>(d) * 0.21f);
        cv_proj->apply_inplace(0, h_vec.data(), 1);
        float dot_after = 0.0f;
        for (uint32_t d = 0; d < 64; ++d) dot_after += h_vec[d] * dir[d];
        check(std::fabs(dot_after) < 1e-5f, "ControlVector Project eliminates component along direction");

        // Verify ControlVector Add mode exact shift
        auto cv_add = si::ControlVector::create("test_add", 64, 0.5f, si::CvecMode::Add);
        cv_add->set_layer_direction(1, dir);
        std::vector<float> h_add(64, 1.0f);
        cv_add->apply_inplace(1, h_add.data(), 1);
        check(std::fabs(h_add[0] - (1.0f + 0.5f * dir[0])) < 1e-6f, "ControlVector Add shifts hidden state");

        // Verify live model steering changes logits and clear_control_vectors restores bit-exact baseline!
        model.attach_control_vector(cv_proj);
        model.reset_kv();
        auto steered_logits = model.forward(prompt, 0);
        check(static_cast<bool>(steered_logits), "steered forward ok");
        const float steer_diff = max_abs_diff(*base_logits, *steered_logits);
        check(steer_diff > 1e-3f, "ControlVector noticeably steers model logits");

        model.clear_control_vectors();
        model.reset_kv();
        auto restored_logits = model.forward(prompt, 0);
        check(max_abs_diff(*base_logits, *restored_logits) < 1e-5f,
              "clear_control_vectors restores exact baseline logits");
        std::printf("  [ControlVector] project_orth_err=%.7f steer_logit_delta=%.5f restored_diff=%.6f\n",
                    std::fabs(dot_after), steer_diff, max_abs_diff(*base_logits, *restored_logits));
    }

    // 2. Permanent LoRA Weight Merging vs Hot-Swap Runtime LoRA Exact Parity + Unmerge Restoration!
    {
        auto lora = si::LoraAdapter::create_empty("test_merge_lora", 2.0f);
        const uint32_t H = 64, R = 4, FF = 128;
        auto make_pair = [](uint32_t out_d, uint32_t in_d, uint32_t rank, float scale, uint32_t seed) {
            si::LoraAdapter::HostPair hp{};
            hp.rank = rank; hp.in_dim = in_d; hp.out_dim = out_d; hp.scale = scale;
            hp.a_f32.resize(static_cast<std::size_t>(rank) * in_d);
            hp.b_f32.resize(static_cast<std::size_t>(out_d) * rank);
            for (std::size_t i = 0; i < hp.a_f32.size(); ++i)
                hp.a_f32[i] = std::sin(static_cast<float>(i + seed * 17) * 0.19f) * 0.15f;
            for (std::size_t i = 0; i < hp.b_f32.size(); ++i)
                hp.b_f32[i] = std::cos(static_cast<float>(i + seed * 29) * 0.23f) * 0.15f;
            return hp;
        };
        lora->add_host_pair("layers.0.q_proj", make_pair(H, H, R, 1.5f, 1));
        lora->add_host_pair("layers.0.o_proj", make_pair(H, H, R, 1.5f, 2));
        lora->add_host_pair("layers.1.gate_proj", make_pair(FF, H, R, 1.5f, 3));
        lora->add_host_pair("layers.1.down_proj", make_pair(H, FF, R, 1.5f, 4));

        // Runtime hot-swap LoRA logits
        model.attach_lora("test_merge_lora", lora);
        check(model.set_active_lora("test_merge_lora").is_ok(), "set_active_lora");
        model.reset_kv();
        auto runtime_lora_logits = model.forward(prompt, 0);
        check(static_cast<bool>(runtime_lora_logits), "runtime LoRA forward ok");
        const float lora_effect = max_abs_diff(*base_logits, *runtime_lora_logits);
        check(lora_effect > 1e-3f, "LoRA noticeably modifies logits");

        // Permanently merge LoRA into base weights (active_lora cleared -> 0 runtime GEMM overhead!)
        check(model.merge_lora(*lora).is_ok(), "merge_lora ok");
        check(model.has_merged_lora() && !model.active_lora(), "merged state active, runtime LoRA cleared");
        model.reset_kv();
        auto merged_logits = model.forward(prompt, 0);
        check(static_cast<bool>(merged_logits), "merged LoRA forward ok");
        const float merge_vs_runtime_diff = max_abs_diff(*runtime_lora_logits, *merged_logits);
        check(merge_vs_runtime_diff < 1e-4f, "Permanent merged LoRA matches runtime LoRA parity");

        // Unmerge restores pristine original weights bit-for-bit!
        check(model.unmerge_lora().is_ok(), "unmerge_lora ok");
        check(!model.has_merged_lora(), "merged state cleared");
        model.reset_kv();
        auto unmerged_logits = model.forward(prompt, 0);
        const float unmerge_diff = max_abs_diff(*base_logits, *unmerged_logits);
        check(unmerge_diff < 1e-5f, "unmerge_lora restores exact baseline logits");
        std::printf("  [LoRA Merge on %s] effect=%.5f merge_vs_runtime_diff=%.6f unmerge_diff=%.6f\n",
                    dev->info().id.c_str(), lora_effect, merge_vs_runtime_diff, unmerge_diff);
    }

    // 3. Multimodal Vision Encoder (PPM load + bilinear resize + ViT + 2-layer MLP + spliced LLM forward!)
    {
        // Write a tiny 24x20 P6 PPM image to /tmp and read it back
        const std::string ppm_path = "/tmp/si_test_vision.ppm";
        {
            std::ofstream f(ppm_path, std::ios::binary);
            f << "P6\n24 20\n255\n";
            for (uint32_t y = 0; y < 20; ++y) {
                for (uint32_t x = 0; x < 24; ++x) {
                    const uint8_t r = static_cast<uint8_t>((x * 10) & 255);
                    const uint8_t g = static_cast<uint8_t>((y * 12) & 255);
                    const uint8_t b = static_cast<uint8_t>(((x + y) * 7) & 255);
                    f.put(static_cast<char>(r));
                    f.put(static_cast<char>(g));
                    f.put(static_cast<char>(b));
                }
            }
        }
        auto img_or = si::RgbImage::load_ppm(ppm_path);
        check(static_cast<bool>(img_or) && img_or->width == 24 && img_or->height == 20, "RgbImage::load_ppm");

        si::VisionConfig vcfg{};
        auto mm_data = make_tiny_mmproj(vcfg);
        auto venc_or = si::VisionEncoder::load_from_archive(mm_data->ar, vcfg, *dev);
        check(static_cast<bool>(venc_or), "VisionEncoder::load_from_archive");

        uint32_t vis_tokens = 0;
        auto vis_emb = (*venc_or)->encode(*img_or, &vis_tokens);
        check(static_cast<bool>(vis_emb), "VisionEncoder::encode");
        check(vis_tokens == 4 && vis_emb->size() == 4 * 64, "VisionEncoder produced [4, 64] embeddings");

        // Splice [BOS text_emb | 4 visual patch embeddings | prompt text_emb] and run LLM prefill + decode!
        const int32_t bos = 1;
        auto bos_emb = model.lookup_embeddings(std::span<const int32_t>(&bos, 1));
        auto txt_emb = model.lookup_embeddings(prompt);
        check(static_cast<bool>(bos_emb) && static_cast<bool>(txt_emb), "lookup_embeddings");

        std::vector<float> spliced;
        spliced.insert(spliced.end(), bos_emb->begin(), bos_emb->end());
        spliced.insert(spliced.end(), vis_emb->begin(), vis_emb->end());
        spliced.insert(spliced.end(), txt_emb->begin(), txt_emb->end());
        const uint32_t total_pre = 1 + vis_tokens + static_cast<uint32_t>(prompt.size());

        model.reset_kv();
        auto mm_logits = model.forward_embeddings(spliced, 0);
        check(static_cast<bool>(mm_logits) && mm_logits->size() == 64, "forward_embeddings prefill ok");
        check(model.kv_cache().seq_len() == total_pre, "KV cache advanced by text+vision tokens");

        // Follow up with standard autoregressive text decode step at pos = total_pre!
        const int32_t next_tok = 7;
        auto dec_logits = model.forward(std::span<const int32_t>(&next_tok, 1), total_pre);
        check(static_cast<bool>(dec_logits) && dec_logits->size() == 64, "post-vision text decode ok");
        check(model.kv_cache().seq_len() == total_pre + 1, "KV cache advanced after decode");

        // Ensure different image produces different LLM logits!
        si::RgbImage alt_img = *img_or;
        for (float& px : alt_img.rgb) px = 1.0f - px;
        auto alt_vis = (*venc_or)->encode(alt_img, &vis_tokens);
        std::vector<float> alt_spliced;
        alt_spliced.insert(alt_spliced.end(), bos_emb->begin(), bos_emb->end());
        alt_spliced.insert(alt_spliced.end(), alt_vis->begin(), alt_vis->end());
        alt_spliced.insert(alt_spliced.end(), txt_emb->begin(), txt_emb->end());
        model.reset_kv();
        auto alt_logits = model.forward_embeddings(alt_spliced, 0);
        const float vis_sensitivity = max_abs_diff(*mm_logits, *alt_logits);
        check(vis_sensitivity > 1e-3f, "LLM logits respond to visual input changes");
        std::printf("  [Vision mmproj on %s] vis_tokens=%u spliced_seq=%u image_logit_delta=%.5f\n",
                    dev->info().id.c_str(), vis_tokens, total_pre, vis_sensitivity);
    }

    if (g_fail == 0) {
        std::printf("[PASS] test_vision_cvec_loramerge (VisionEncoder + ControlVector + LoRA Merge)\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_vision_cvec_loramerge had %d failures\n", g_fail);
    return 1;
}
