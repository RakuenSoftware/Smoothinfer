#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "arch/transformer.h"
#include "core/json.h"
#include "hal/registry.h"
#include "model/chat_template.h"
#include "model/model_config.h"
#include "plan/planner.h"
#include "runtime/scheduler.h"
#include "server/api.h"
#include "server/http.h"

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

struct CapturedResponse final : public si::HttpResponseWriter {
    int status = 0;
    std::string content_type;
    std::string body;
    bool is_sse = false;

    bool send_response(int status_code, std::string_view ct, std::string_view b) override {
        status = status_code;
        content_type = std::string(ct);
        body = std::string(b);
        return true;
    }
    bool begin_sse(int status_code) override {
        status = status_code;
        is_sse = true;
        content_type = "text/event-stream";
        return true;
    }
    bool write_sse(std::string_view data) override {
        body.append(data);
        return true;
    }
};

struct TensorRec {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<float> data;
};

void write_safetensors_dir(const fs::path& dir,
                           const std::string& config_json,
                           const std::string& tokenizer_json,
                           const std::string& tokenizer_config_json,
                           const std::vector<TensorRec>& recs) {
    fs::remove_all(dir);
    fs::create_directories(dir);
    {
        std::ofstream f(dir / "config.json");
        f << config_json;
    }
    if (!tokenizer_json.empty()) {
        std::ofstream f(dir / "tokenizer.json");
        f << tokenizer_json;
    }
    if (!tokenizer_config_json.empty()) {
        std::ofstream f(dir / "tokenizer_config.json");
        f << tokenizer_config_json;
    }

    std::ostringstream hdr;
    hdr << "{";
    uint64_t offset = 0;
    for (std::size_t i = 0; i < recs.size(); ++i) {
        const auto& r = recs[i];
        const uint64_t sz = r.data.size() * sizeof(float);
        if (i > 0) hdr << ",";
        hdr << "\"" << r.name << "\":{\"dtype\":\"F32\",\"shape\":[";
        for (std::size_t d = 0; d < r.shape.size(); ++d) {
            if (d > 0) hdr << ",";
            hdr << r.shape[d];
        }
        hdr << "],\"data_offsets\":[" << offset << "," << (offset + sz) << "]}";
        offset += sz;
    }
    hdr << "}";
    const std::string hdr_s = hdr.str();
    const uint64_t hdr_len = hdr_s.size();

    std::ofstream sf(dir / "model.safetensors", std::ios::binary);
    sf.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    sf.write(hdr_s.data(), static_cast<std::streamsize>(hdr_s.size()));
    for (const auto& r : recs) {
        sf.write(reinterpret_cast<const char*>(r.data.data()),
                 static_cast<std::streamsize>(r.data.size() * sizeof(float)));
    }
}

std::vector<float> rand_vec(std::mt19937& rng, std::size_t n, float lo = -0.25f, float hi = 0.25f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

// ============================================================================
// 1. Gemma 2/3 End-to-End Parity (GeGLU + 1+w RMSNorm + Embed Scale +
//    Sliding Window + Attn/Final Softcapping + Post-Norms + QK-Norm)
// ============================================================================
int test_gemma_cpu_vs_vulkan(si::Device* cpu, si::Device* vk) {
    const fs::path dir = fs::temp_directory_path() / "si_test_gemma3";
    const uint32_t V = 48, H = 32, FF = 64, L = 2, NH = 4, NKVH = 2, HD = 8;

    const std::string cfg_json = R"({
        "model_type": "gemma2",
        "vocab_size": 48,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "sliding_window": 2,
        "sliding_window_pattern": 2,
        "attn_logit_softcapping": 30.0,
        "final_logit_softcapping": 12.0,
        "tie_word_embeddings": true
    })";

    std::mt19937 rng(701);
    std::vector<TensorRec> recs;
    recs.push_back({"model.embed_tokens.weight", {V, H}, rand_vec(rng, V * H, -0.3f, 0.3f)});
    recs.push_back({"model.norm.weight", {H}, rand_vec(rng, H, -0.1f, 0.1f)});
    for (uint32_t l = 0; l < L; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        recs.push_back({p + "input_layernorm.weight", {H}, rand_vec(rng, H, -0.1f, 0.1f)});
        recs.push_back({p + "self_attn.q_proj.weight", {NH * HD, H}, rand_vec(rng, NH * HD * H)});
        recs.push_back({p + "self_attn.k_proj.weight", {NKVH * HD, H}, rand_vec(rng, NKVH * HD * H)});
        recs.push_back({p + "self_attn.v_proj.weight", {NKVH * HD, H}, rand_vec(rng, NKVH * HD * H)});
        recs.push_back({p + "self_attn.o_proj.weight", {H, NH * HD}, rand_vec(rng, H * NH * HD)});
        recs.push_back({p + "self_attn.q_norm.weight", {HD}, rand_vec(rng, HD, -0.1f, 0.1f)});
        recs.push_back({p + "self_attn.k_norm.weight", {HD}, rand_vec(rng, HD, -0.1f, 0.1f)});
        recs.push_back({p + "post_attention_layernorm.weight", {H}, rand_vec(rng, H, -0.1f, 0.1f)});
        recs.push_back({p + "pre_feedforward_layernorm.weight", {H}, rand_vec(rng, H, -0.1f, 0.1f)});
        recs.push_back({p + "post_feedforward_layernorm.weight", {H}, rand_vec(rng, H, -0.1f, 0.1f)});
        recs.push_back({p + "mlp.gate_proj.weight", {FF, H}, rand_vec(rng, FF * H)});
        recs.push_back({p + "mlp.up_proj.weight", {FF, H}, rand_vec(rng, FF * H)});
        recs.push_back({p + "mlp.down_proj.weight", {H, FF}, rand_vec(rng, H * FF)});
    }
    write_safetensors_dir(dir, cfg_json, "", "", recs);

    auto ar_or = si::load_model_archive(dir.string());
    SI_CHECK(static_cast<bool>(ar_or));
    const auto& cfg = (*ar_or)->config;
    SI_CHECK(cfg.arch == "gemma2");
    SI_CHECK(cfg.use_gelu);
    SI_CHECK(cfg.rms_norm_add_one);
    SI_CHECK(std::fabs(cfg.embedding_scale - std::sqrt(32.0f)) < 1e-4f);
    SI_CHECK(cfg.sliding_window == 2);
    SI_CHECK(cfg.attn_logit_softcapping == 30.0f);
    SI_CHECK(cfg.final_logit_softcapping == 12.0f);

    si::PlacementOptions po{};
    po.preserve_device_order = true;
    auto cpu_plan = si::PlacementPlanner::plan(cfg, {cpu}, po);
    SI_CHECK(static_cast<bool>(cpu_plan));
    auto cpu_m = si::TransformerModel::load(**ar_or, *cpu_plan, 64);
    SI_CHECK(static_cast<bool>(cpu_m));

    const std::vector<int32_t> prompt = {1, 5, 11, 17, 23, 29};
    auto cpu_pre = (*cpu_m)->forward(prompt, 0);
    SI_CHECK(static_cast<bool>(cpu_pre));
    int32_t dec_tok[1] = {7};
    auto cpu_dec = (*cpu_m)->forward(dec_tok, static_cast<uint32_t>(prompt.size()));
    SI_CHECK(static_cast<bool>(cpu_dec));

    // Final logit softcap must strictly bound every logit to [-12, +12].
    for (float v : *cpu_dec) {
        SI_CHECK(std::isfinite(v));
        SI_CHECK(std::fabs(v) <= 12.0001f);
    }

    if (vk) {
        auto vk_plan = si::PlacementPlanner::plan(cfg, {vk}, po);
        SI_CHECK(static_cast<bool>(vk_plan));
        auto vk_m = si::TransformerModel::load(**ar_or, *vk_plan, 64);
        SI_CHECK(static_cast<bool>(vk_m));
        auto vk_pre = (*vk_m)->forward(prompt, 0);
        SI_CHECK(static_cast<bool>(vk_pre));
        auto vk_dec = (*vk_m)->forward(dec_tok, static_cast<uint32_t>(prompt.size()));
        SI_CHECK(static_cast<bool>(vk_dec));

        const float d_pre = max_abs_diff(*cpu_pre, *vk_pre);
        const float d_dec = max_abs_diff(*cpu_dec, *vk_dec);
        std::cout << "  [Gemma2/3 CPU vs Vulkan] prefill_diff=" << d_pre
                  << " decode_diff=" << d_dec << "\n";
        SI_CHECK(d_pre < 1e-4f);
        SI_CHECK(d_dec < 1e-4f);
    }

    fs::remove_all(dir);
    return 0;
}

// ============================================================================
// 2. Mistral Sliding-Window Masking Proof + CPU vs Vulkan Parity
// ============================================================================
int test_mistral_sliding_window(si::Device* cpu, si::Device* vk) {
    const fs::path dir = fs::temp_directory_path() / "si_test_mistral_swa";
    const uint32_t V = 32, H = 32, FF = 64, NH = 4, NKVH = 2, HD = 8;

    const std::string cfg_json = R"({
        "model_type": "mistral",
        "vocab_size": 32,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "sliding_window": 2,
        "tie_word_embeddings": true
    })";

    std::mt19937 rng(702);
    std::vector<TensorRec> recs;
    recs.push_back({"model.embed_tokens.weight", {V, H}, rand_vec(rng, V * H, -0.4f, 0.4f)});
    recs.push_back({"model.norm.weight", {H}, std::vector<float>(H, 1.0f)});
    const std::string p = "model.layers.0.";
    recs.push_back({p + "input_layernorm.weight", {H}, std::vector<float>(H, 1.0f)});
    recs.push_back({p + "self_attn.q_proj.weight", {NH * HD, H}, rand_vec(rng, NH * HD * H)});
    recs.push_back({p + "self_attn.k_proj.weight", {NKVH * HD, H}, rand_vec(rng, NKVH * HD * H)});
    recs.push_back({p + "self_attn.v_proj.weight", {NKVH * HD, H}, rand_vec(rng, NKVH * HD * H)});
    recs.push_back({p + "self_attn.o_proj.weight", {H, NH * HD}, rand_vec(rng, H * NH * HD)});
    recs.push_back({p + "post_attention_layernorm.weight", {H}, std::vector<float>(H, 1.0f)});
    recs.push_back({p + "mlp.gate_proj.weight", {FF, H}, rand_vec(rng, FF * H)});
    recs.push_back({p + "mlp.up_proj.weight", {FF, H}, rand_vec(rng, FF * H)});
    recs.push_back({p + "mlp.down_proj.weight", {H, FF}, rand_vec(rng, H * FF)});
    write_safetensors_dir(dir, cfg_json, "", "", recs);

    auto ar_or = si::load_model_archive(dir.string());
    SI_CHECK(static_cast<bool>(ar_or));
    SI_CHECK((*ar_or)->config.arch == "mistral");
    SI_CHECK((*ar_or)->config.sliding_window == 2);

    si::PlacementOptions po{};
    po.preserve_device_order = true;
    auto cpu_plan = si::PlacementPlanner::plan((*ar_or)->config, {cpu}, po);
    SI_CHECK(static_cast<bool>(cpu_plan));
    auto cpu_m = si::TransformerModel::load(**ar_or, *cpu_plan, 64);
    SI_CHECK(static_cast<bool>(cpu_m));

    // With 1 layer and sliding_window=2, token at index 4 attends ONLY to indices {3, 4},
    // so changing token 0 (outside the window) MUST produce identical logits!
    const std::vector<int32_t> seq_a = {1, 4, 8, 12, 16};
    const std::vector<int32_t> seq_b = {29, 4, 8, 12, 16};
    auto la = (*cpu_m)->forward(seq_a, 0);
    SI_CHECK(static_cast<bool>(la));
    (*cpu_m)->reset_kv();
    auto lb = (*cpu_m)->forward(seq_b, 0);
    SI_CHECK(static_cast<bool>(lb));
    const float swa_invariance = max_abs_diff(*la, *lb);
    std::cout << "  [Mistral SWA] out-of-window token invariance diff=" << swa_invariance << "\n";
    SI_CHECK(swa_invariance < 1e-6f);

    if (vk) {
        auto vk_plan = si::PlacementPlanner::plan((*ar_or)->config, {vk}, po);
        SI_CHECK(static_cast<bool>(vk_plan));
        auto vk_m = si::TransformerModel::load(**ar_or, *vk_plan, 64);
        SI_CHECK(static_cast<bool>(vk_m));
        auto vla = (*vk_m)->forward(seq_a, 0);
        SI_CHECK(static_cast<bool>(vla));
        (*vk_m)->reset_kv();
        auto vlb = (*vk_m)->forward(seq_b, 0);
        SI_CHECK(static_cast<bool>(vlb));
        SI_CHECK(max_abs_diff(*vla, *vlb) < 1e-6f);
        const float vk_diff = max_abs_diff(*la, *vla);
        std::cout << "  [Mistral SWA CPU vs Vulkan] diff=" << vk_diff << "\n";
        SI_CHECK(vk_diff < 1e-4f);
    }

    fs::remove_all(dir);
    return 0;
}

// ============================================================================
// 3. DeepSeek MLA End-to-End Parity (CPU vs Vulkan 780M)
// ============================================================================
int test_deepseek_mla_cpu_vs_vulkan(si::Device* cpu, si::Device* vk) {
    const fs::path dir = fs::temp_directory_path() / "si_test_deepseek_mla";
    const uint32_t V = 48, H = 32, FF = 64, L = 2, NH = 4;
    const uint32_t QL = 16, KVL = 16, NOPE = 8, ROPE = 8, VD = 8;
    const uint32_t QKD = NOPE + ROPE;  // 16

    const std::string cfg_json = R"({
        "model_type": "deepseek_v3",
        "vocab_size": 48,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "q_lora_rank": 16,
        "kv_lora_rank": 16,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 8,
        "v_head_dim": 8,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": true
    })";

    std::mt19937 rng(703);
    std::vector<TensorRec> recs;
    recs.push_back({"model.embed_tokens.weight", {V, H}, rand_vec(rng, V * H, -0.3f, 0.3f)});
    recs.push_back({"model.norm.weight", {H}, std::vector<float>(H, 1.0f)});
    for (uint32_t l = 0; l < L; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        recs.push_back({p + "input_layernorm.weight", {H}, std::vector<float>(H, 1.0f)});
        recs.push_back({p + "self_attn.q_a_proj.weight", {QL, H}, rand_vec(rng, QL * H)});
        recs.push_back({p + "self_attn.q_a_layernorm.weight", {QL}, std::vector<float>(QL, 1.0f)});
        recs.push_back({p + "self_attn.q_b_proj.weight", {NH * QKD, QL}, rand_vec(rng, NH * QKD * QL)});
        recs.push_back({p + "self_attn.kv_a_proj_with_mqa.weight", {KVL + ROPE, H}, rand_vec(rng, (KVL + ROPE) * H)});
        recs.push_back({p + "self_attn.kv_a_layernorm.weight", {KVL}, std::vector<float>(KVL, 1.0f)});
        recs.push_back({p + "self_attn.kv_b_proj.weight", {NH * (NOPE + VD), KVL}, rand_vec(rng, NH * (NOPE + VD) * KVL)});
        recs.push_back({p + "self_attn.o_proj.weight", {H, NH * VD}, rand_vec(rng, H * NH * VD)});
        recs.push_back({p + "post_attention_layernorm.weight", {H}, std::vector<float>(H, 1.0f)});
        recs.push_back({p + "mlp.gate_proj.weight", {FF, H}, rand_vec(rng, FF * H)});
        recs.push_back({p + "mlp.up_proj.weight", {FF, H}, rand_vec(rng, FF * H)});
        recs.push_back({p + "mlp.down_proj.weight", {H, FF}, rand_vec(rng, H * FF)});
    }
    write_safetensors_dir(dir, cfg_json, "", "", recs);

    auto ar_or = si::load_model_archive(dir.string());
    SI_CHECK(static_cast<bool>(ar_or));
    SI_CHECK((*ar_or)->config.is_mla());
    SI_CHECK((*ar_or)->config.kv_lora_rank == 16);

    si::PlacementOptions po{};
    po.preserve_device_order = true;
    auto cpu_plan = si::PlacementPlanner::plan((*ar_or)->config, {cpu}, po);
    SI_CHECK(static_cast<bool>(cpu_plan));
    auto cpu_m = si::TransformerModel::load(**ar_or, *cpu_plan, 64);
    SI_CHECK(static_cast<bool>(cpu_m));

    const std::vector<int32_t> prompt = {2, 6, 10, 14};
    auto cpu_pre = (*cpu_m)->forward(prompt, 0);
    SI_CHECK(static_cast<bool>(cpu_pre));
    int32_t tok[1] = {18};
    auto cpu_dec = (*cpu_m)->forward(tok, static_cast<uint32_t>(prompt.size()));
    SI_CHECK(static_cast<bool>(cpu_dec));

    if (vk) {
        auto vk_plan = si::PlacementPlanner::plan((*ar_or)->config, {vk}, po);
        SI_CHECK(static_cast<bool>(vk_plan));
        auto vk_m = si::TransformerModel::load(**ar_or, *vk_plan, 64);
        SI_CHECK(static_cast<bool>(vk_m));
        auto vk_pre = (*vk_m)->forward(prompt, 0);
        SI_CHECK(static_cast<bool>(vk_pre));
        auto vk_dec = (*vk_m)->forward(tok, static_cast<uint32_t>(prompt.size()));
        SI_CHECK(static_cast<bool>(vk_dec));

        const float d_pre = max_abs_diff(*cpu_pre, *vk_pre);
        const float d_dec = max_abs_diff(*cpu_dec, *vk_dec);
        std::cout << "  [DeepSeek MLA CPU vs Vulkan] prefill_diff=" << d_pre
                  << " decode_diff=" << d_dec << "\n";
        SI_CHECK(d_pre < 1e-4f);
        SI_CHECK(d_dec < 1e-4f);
    }

    fs::remove_all(dir);
    return 0;
}

// ============================================================================
// 4. Jinja2 Chat Template Renderer Verification
// ============================================================================
int test_chat_templates() {
    const std::vector<si::ChatMessage> msgs = {
        {"system", "You are concise."},
        {"user", "  Hi there!  "},
    };

    // Llama-3 style Jinja template with loop.first, bos_token, add_generation_prompt
    const std::string llama3_tmpl =
        "{%- for message in messages -%}"
        "{%- if loop.first -%}{{ bos_token }}{%- endif -%}"
        "<|start_header_id|>{{ message['role'] }}<|end_header_id|>\n\n"
        "{{ message['content'] | trim }}<|eot_id|>"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
        "{% endif %}";

    auto r1 = si::ChatTemplateRenderer::render(llama3_tmpl, "llama", msgs, true, "<|begin_of_text|>", "<|eot_id|>");
    const std::string expected_l3 =
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nYou are concise.<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\nHi there!<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n";
    SI_CHECK(r1.prompt == expected_l3);
    SI_CHECK(!r1.stop_sequences.empty() && r1.stop_sequences[0] == "<|eot_id|>");

    // Gemma preset fallback
    auto r2 = si::ChatTemplateRenderer::render("", "gemma3", msgs, true);
    SI_CHECK(r2.prompt.find("<start_of_turn>user\nYou are concise.\n\n  Hi there!  <end_of_turn>\n") != std::string::npos);
    SI_CHECK(r2.prompt.ends_with("<start_of_turn>model\n"));
    SI_CHECK(!r2.stop_sequences.empty() && r2.stop_sequences[0] == "<end_of_turn>");

    // Gemma 4 preset fallback (<|turn>system\n<|think|>\n...<turn|>\n) & stop inference
    auto r_g4 = si::ChatTemplateRenderer::render("", "gemma4", msgs, true, "<bos>");
    SI_CHECK(r_g4.prompt.find("<bos><|turn>system\n<|think|>\nYou are concise.<turn|>\n<|turn>user\n  Hi there!  <turn|>\n") != std::string::npos);
    SI_CHECK(r_g4.prompt.ends_with("<|turn>model\n"));
    SI_CHECK(!r_g4.stop_sequences.empty() && r_g4.stop_sequences[0] == "<turn|>");

    // Jinja stop inference for Gemma 4 (<turn|>) and Inkling 2 (<|content_model_end_sampling|>)
    auto r_g4_j = si::ChatTemplateRenderer::render(
        "{% for m in messages %}<|turn>{{ m['role'] }}\n{{ m['content'] }}<turn|>\n{% endfor %}<|turn>model\n",
        "gemma4", msgs, true);
    SI_CHECK(std::find(r_g4_j.stop_sequences.begin(), r_g4_j.stop_sequences.end(), "<turn|>") != r_g4_j.stop_sequences.end());

    // Mistral preset fallback
    auto r3 = si::ChatTemplateRenderer::render("", "mistral", msgs, true, "<s>");
    SI_CHECK(r3.prompt == "<s>[INST] You are concise.\n\n  Hi there!   [/INST]");

    // Qwen4 preset fallback (prefilled <think> with starts_in_thinking = true)
    auto r_q4 = si::ChatTemplateRenderer::render("", "qwen4exp", msgs, true);
    SI_CHECK(r_q4.prompt.ends_with("<|im_start|>assistant\n<think>"));
    SI_CHECK(r_q4.starts_in_thinking);
    SI_CHECK(!r_q4.stop_sequences.empty() && r_q4.stop_sequences[0] == "<|im_end|>");

    // Llama 3.1 Jinja template regression: `not tools is defined`, `tools = none`,
    // `tools_in_user_message and not tools is none`, `messages[1:]`, and `messages | length`.
    // Must NOT inject tool-calling instructions when no tools are defined!
    const std::string llama31_tmpl =
        "{{- bos_token }}"
        "{%- if not tools_in_user_message is defined %}{%- set tools_in_user_message = true %}{%- endif %}"
        "{%- if not tools is defined %}{%- set tools = none %}{%- endif %}"
        "{%- if messages[0]['role'] == 'system' %}{%- set system_message = messages[0]['content']|trim %}{%- set messages = messages[1:] %}{%- else %}{%- set system_message = \"\" %}{%- endif %}"
        "{{- \"<|start_header_id|>system<|end_header_id|>\\n\\n\" }}"
        "{%- if builtin_tools is defined or tools is not none %}{{- \"Environment: ipython\\n\" }}{%- endif %}"
        "{{- system_message }}{{- \"<|eot_id|>\" }}"
        "{%- if tools_in_user_message and not tools is none %}"
        "{%- if messages | length != 0 %}{{- \"Given the following functions\" }}{%- endif %}"
        "{%- endif %}"
        "{%- for message in messages %}"
        "{{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n' + message['content'] | trim + '<|eot_id|>' }}"
        "{%- endfor %}"
        "{%- if add_generation_prompt %}{{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}{%- endif %}";
    auto r_l31 = si::ChatTemplateRenderer::render(llama31_tmpl, "llama", msgs, true, "<|begin_of_text|>", "<|eot_id|>");
    SI_CHECK(r_l31.prompt.find("Given the following functions") == std::string::npos);
    SI_CHECK(r_l31.prompt.find("Environment: ipython") == std::string::npos);
    SI_CHECK(r_l31.prompt == expected_l3);

    // Muse Glimmer 1.5 preset: system recipients + reasoning strength + user turn + assistant header
    auto r_muse = si::ChatTemplateRenderer::render("", "museglimmer", msgs, true);
    SI_CHECK(r_muse.prompt.find("<|begin_of_text|><|start|>system<|message|>") == 0);
    SI_CHECK(r_muse.prompt.find("Reasoning strength: 512.") != std::string::npos);
    SI_CHECK(r_muse.prompt.find("# Valid recipients: \"self\", \"commentary\", \"user\".") != std::string::npos);
    SI_CHECK(r_muse.prompt.find("<|start|>user<|message|>  Hi there!  <|eot|>") != std::string::npos);
    SI_CHECK(r_muse.prompt.ends_with("<|start|>assistant"));
    SI_CHECK(!r_muse.stop_sequences.empty() && r_muse.stop_sequences[0] == "<|eot|>");

    std::cout << "  [ChatTemplateRenderer] Llama-3/3.1 Jinja, MuseGlimmer, Gemma3, Gemma4, and Mistral templates verified\n";
    return 0;
}

// ============================================================================
// 5. OpenAI + Anthropic Tool Calling, Streaming Thinking, and JSON Mode
// ============================================================================
std::unique_ptr<si::TransformerModel> build_deterministic_chain_model(
    si::Device* dev,
    const fs::path& dir,
    const std::vector<std::string>& emitted_pieces,
    const std::string& chat_template = "") {
    const uint32_t V = 32, H = 32, FF = 32, NH = 4, NKVH = 4, HD = 8;
    const std::string cfg_json = R"({
        "model_type": "qwen3",
        "vocab_size": 32,
        "hidden_size": 32,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 8,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "tie_word_embeddings": false
    })";

    // Build tokenizer vocab: tokens 0..9 basic, 10..(10+N-1) = emitted_pieces
    std::ostringstream tok;
    tok << R"({"model":{"type":"Unigram","vocab":[["<unk>",0],["<bos>",0],["<eos>",0],["a",-1],["b",-1],["c",-1],["d",-1],["e",-1],["f",-1],["g",-1])";
    for (uint32_t i = 10; i < V; ++i) {
        std::string piece = (i - 10 < emitted_pieces.size()) ? emitted_pieces[i - 10] : ("t" + std::to_string(i));
        tok << ",[\"";
        for (char c : piece) {
            if (c == '\\') tok << "\\\\";
            else if (c == '"') tok << "\\\"";
            else if (c == '\n') tok << "\\n";
            else tok << c;
        }
        tok << "\",-1]";
    }
    tok << "]}}";

    std::string tc_json;
    if (!chat_template.empty()) {
        std::ostringstream tc;
        tc << "{\"chat_template\":\"";
        for (char c : chat_template) {
            if (c == '\\') tc << "\\\\";
            else if (c == '"') tc << "\\\"";
            else if (c == '\n') tc << "\\n";
            else tc << c;
        }
        tc << "\"}";
        tc_json = tc.str();
    }

    // One-hot embeddings & zero transformer layer weights => residual stream is exact e_t!
    std::vector<float> emb(V * H, 0.0f);
    for (uint32_t t = 0; t < V; ++t) emb[t * H + t] = 1.0f;

    // LM head transitions: any prompt token -> 10, 10 -> 11 -> ... -> (10+N-1) -> 2 (EOS)
    std::vector<float> head(V * H, 0.0f);
    const uint32_t chain_len = static_cast<uint32_t>(emitted_pieces.size());
    for (uint32_t t = 0; t < V; ++t) {
        if (t < 10 || t >= 10 + chain_len) {
            head[10 * H + t] = 10.0f;
        }
    }
    for (uint32_t i = 0; i < chain_len; ++i) {
        const uint32_t cur = 10 + i;
        const uint32_t nxt = (i + 1 < chain_len) ? (cur + 1) : 2u;  // EOS
        head[nxt * H + cur] = 10.0f;
    }

    std::vector<TensorRec> recs;
    recs.push_back({"model.embed_tokens.weight", {V, H}, emb});
    recs.push_back({"model.norm.weight", {H}, std::vector<float>(H, 1.0f)});
    recs.push_back({"lm_head.weight", {V, H}, head});
    const std::string p = "model.layers.0.";
    recs.push_back({p + "input_layernorm.weight", {H}, std::vector<float>(H, 1.0f)});
    recs.push_back({p + "self_attn.q_proj.weight", {NH * HD, H}, std::vector<float>(NH * HD * H, 0.0f)});
    recs.push_back({p + "self_attn.k_proj.weight", {NKVH * HD, H}, std::vector<float>(NKVH * HD * H, 0.0f)});
    recs.push_back({p + "self_attn.v_proj.weight", {NKVH * HD, H}, std::vector<float>(NKVH * HD * H, 0.0f)});
    recs.push_back({p + "self_attn.o_proj.weight", {H, NH * HD}, std::vector<float>(H * NH * HD, 0.0f)});
    recs.push_back({p + "post_attention_layernorm.weight", {H}, std::vector<float>(H, 1.0f)});
    recs.push_back({p + "mlp.gate_proj.weight", {FF, H}, std::vector<float>(FF * H, 0.0f)});
    recs.push_back({p + "mlp.up_proj.weight", {FF, H}, std::vector<float>(FF * H, 0.0f)});
    recs.push_back({p + "mlp.down_proj.weight", {H, FF}, std::vector<float>(H * FF, 0.0f)});

    write_safetensors_dir(dir, cfg_json, tok.str(), tc_json, recs);
    auto ar_or = si::load_model_archive(dir.string());
    if (!ar_or) return nullptr;
    si::PlacementOptions po{};
    po.preserve_device_order = true;
    auto plan_or = si::PlacementPlanner::plan((*ar_or)->config, {dev}, po);
    if (!plan_or) return nullptr;
    auto m_or = si::TransformerModel::load(**ar_or, *plan_or, 1024);
    if (!m_or) return nullptr;
    return std::move(*m_or);
}

int test_api_tools_thinking_json(const si::DeviceRegistry& reg, si::Device* cpu) {
    const fs::path dir_tool   = fs::temp_directory_path() / "si_test_api_tool_chain";
    const fs::path dir_json   = fs::temp_directory_path() / "si_test_api_json_chain";
    const fs::path dir_gemma4 = fs::temp_directory_path() / "si_test_api_gemma4_chain";
    const fs::path dir_muse   = fs::temp_directory_path() / "si_test_api_muse_chain";
    const fs::path dir_qwen4  = fs::temp_directory_path() / "si_test_api_qwen4_chain";

    // Intentionally split <think>, </think>, <tool_call>, </tool_call> across token boundaries!
    auto tool_model = build_deterministic_chain_model(cpu, dir_tool, {
        "<thi",
        "nk>plan step</th",
        "ink>Hello ",
        "<tool_",
        "call>{\"name\":\"get_weather\",",
        "\"arguments\":{\"city\":\"Tokyo\"}}",
        "</tool_",
        "call>",
    });
    SI_CHECK(tool_model != nullptr);

    auto json_model = build_deterministic_chain_model(cpu, dir_json, {
        "```json\n",
        "{\"ok\":true,\"val\":42}",
        "\n```",
    });
    SI_CHECK(json_model != nullptr);

    // Gemma 4 <|channel>thought\n...<channel|> split across arbitrary token boundaries
    auto gemma4_model = build_deterministic_chain_model(cpu, dir_gemma4, {
        "<|chan",
        "nel>thought",
        "\n17*23=391",
        "<chan",
        "nel|>The answer is 391.",
    });
    SI_CHECK(gemma4_model != nullptr);

    // Muse Glimmer to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>... split across boundaries
    auto muse_model = build_deterministic_chain_model(cpu, dir_muse, {
        " to=se",
        "lf<|message|>17*23",
        "=391<|eo",
        "m|><|start|>assis",
        "tant to=user<|message|>391",
    });
    SI_CHECK(muse_model != nullptr);

    // Prefilled-<think> template (Qwen4 style): output starts inside thinking until </think>
    const std::string prefill_think_tmpl =
        "{%- for message in messages -%}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{%- endfor -%}"
        "{%- if add_generation_prompt -%}<|im_start|>assistant\n<think>{%- endif -%}";
    auto qwen4_model = build_deterministic_chain_model(cpu, dir_qwen4, {
        "step 1: 340+51",
        "</th",
        "ink>391",
    }, prefill_think_tmpl);
    SI_CHECK(qwen4_model != nullptr);

    // Split Gemma 4 (<|channel>thought ... <channel|>) & Inkling 2 (<|content_thought|> ... <|content_text|>) tags
    const fs::path dir_g4_think = fs::temp_directory_path() / "si_test_api_g4_think_chain";
    auto g4_think_model = build_deterministic_chain_model(cpu, dir_g4_think, {
        "<|chan",
        "nel>thou",
        "ght\n17*24=408<chan",
        "nel|>408",
    });
    SI_CHECK(g4_think_model != nullptr);

    const fs::path dir_ink_think = fs::temp_directory_path() / "si_test_api_ink_think_chain";
    auto ink_think_model = build_deterministic_chain_model(cpu, dir_ink_think, {
        "<|content_",
        "thought|>ink step<|content_",
        "text|>final 408",
    });
    SI_CHECK(ink_think_model != nullptr);

    const fs::path dir_muse_think = fs::temp_directory_path() / "si_test_api_muse_think_chain";
    auto muse_think_model = build_deterministic_chain_model(cpu, dir_muse_think, {
        " to",
        "=self<|mes",
        "sage|>muse step 408<|eo",
        "m|><|start|>assistant to=us",
        "er<|message|>408",
    });
    SI_CHECK(muse_think_model != nullptr);

    const fs::path dir_muse_direct = fs::temp_directory_path() / "si_test_api_muse_direct_chain";
    auto muse_direct_model = build_deterministic_chain_model(cpu, dir_muse_direct, {
        " to=user",
        "<|message|>Direct 408",
    });
    SI_CHECK(muse_direct_model != nullptr);

    const fs::path dir_harm_think = fs::temp_directory_path() / "si_test_api_harm_think_chain";
    auto harm_think_model = build_deterministic_chain_model(cpu, dir_harm_think, {
        "<|chan",
        "nel|>analysis<|message|>harm step<|e",
        "nd|><|start|>assistant<|channel|>final<|message|>harm 408",
    });
    SI_CHECK(harm_think_model != nullptr);

    si::FleetScheduler sched;
    SI_CHECK(static_cast<bool>(sched.add_model("tool-model", "chat", std::move(tool_model))));
    SI_CHECK(static_cast<bool>(sched.add_model("json-model", "chat", std::move(json_model))));
    SI_CHECK(static_cast<bool>(sched.add_model("gemma4-model", "chat", std::move(gemma4_model))));
    SI_CHECK(static_cast<bool>(sched.add_model("muse-model", "chat", std::move(muse_model))));
    SI_CHECK(static_cast<bool>(sched.add_model("qwen4-model", "chat", std::move(qwen4_model))));
    SI_CHECK(static_cast<bool>(sched.add_model("g4-think-model", "chat", std::move(g4_think_model))));
    SI_CHECK(static_cast<bool>(sched.add_model("ink-think-model", "chat", std::move(ink_think_model))));
    SI_CHECK(static_cast<bool>(sched.add_model("muse-think-model", "chat", std::move(muse_think_model))));
    SI_CHECK(static_cast<bool>(sched.add_model("muse-direct-model", "chat", std::move(muse_direct_model))));
    SI_CHECK(static_cast<bool>(sched.add_model("harm-think-model", "chat", std::move(harm_think_model))));
    si::ApiRouter router(reg, sched);

    // 1. OpenAI batch JSON with tools + thinking
    {
        si::HttpRequest req;
        req.method = "POST";
        req.path = "/v1/chat/completions";
        req.body = R"({
            "model": "tool-model",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
            "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object"}}}]
        })";
        CapturedResponse res;
        router.handle(req, res);
        SI_CHECK(res.status == 200);
        auto j = si::parse_json(res.body);
        SI_CHECK(static_cast<bool>(j));
        const auto& choice = j->find("choices")->as_array()[0];
        SI_CHECK(choice.find("finish_reason")->as_string() == "tool_calls");
        const auto* msg = choice.find("message");
        SI_CHECK(msg->find("content")->as_string() == "Hello ");
        SI_CHECK(msg->find("reasoning_content")->as_string() == "plan step");
        const auto& tcs = msg->find("tool_calls")->as_array();
        SI_CHECK(tcs.size() == 1);
        const auto* fn = tcs[0].find("function");
        SI_CHECK(fn->find("name")->as_string() == "get_weather");
        SI_CHECK(fn->find("arguments")->as_string() == R"({"city":"Tokyo"})");
    }

    // 2. OpenAI SSE streaming with split <think> and <tool_call> tags
    {
        si::HttpRequest req;
        req.method = "POST";
        req.path = "/v1/chat/completions";
        req.body = R"({"model":"tool-model","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"Hi"}]})";
        CapturedResponse res;
        router.handle(req, res);
        SI_CHECK(res.status == 200 && res.is_sse);
        SI_CHECK(res.body.find(R"("reasoning_content":"plan step")") != std::string::npos);
        SI_CHECK(res.body.find(R"("content":"Hello ")") != std::string::npos);
        SI_CHECK(res.body.find(R"("name":"get_weather")") != std::string::npos);
        SI_CHECK(res.body.find(R"("finish_reason":"tool_calls")") != std::string::npos);
        SI_CHECK(res.body.find("data: [DONE]") != std::string::npos);
    }

    // 3. Anthropic batch JSON with thinking + text + tool_use
    {
        si::HttpRequest req;
        req.method = "POST";
        req.path = "/v1/messages";
        req.body = R"({
            "model": "tool-model",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
            "tools": [{"name": "get_weather", "description": "Get weather", "input_schema": {"type": "object"}}]
        })";
        CapturedResponse res;
        router.handle(req, res);
        SI_CHECK(res.status == 200);
        auto j = si::parse_json(res.body);
        SI_CHECK(static_cast<bool>(j));
        SI_CHECK(j->find("stop_reason")->as_string() == "tool_use");
        const auto& blocks = j->find("content")->as_array();
        SI_CHECK(blocks.size() == 3);
        SI_CHECK(blocks[0].find("type")->as_string() == "thinking");
        SI_CHECK(blocks[0].find("thinking")->as_string() == "plan step");
        SI_CHECK(blocks[1].find("type")->as_string() == "text");
        SI_CHECK(blocks[1].find("text")->as_string() == "Hello ");
        SI_CHECK(blocks[2].find("type")->as_string() == "tool_use");
        SI_CHECK(blocks[2].find("name")->as_string() == "get_weather");
        SI_CHECK(blocks[2].find("input")->find("city")->as_string() == "Tokyo");
    }

    // 4. Anthropic SSE streaming with thinking_delta + text_delta + input_json_delta
    {
        si::HttpRequest req;
        req.method = "POST";
        req.path = "/v1/messages";
        req.body = R"({"model":"tool-model","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"Hi"}]})";
        CapturedResponse res;
        router.handle(req, res);
        SI_CHECK(res.status == 200 && res.is_sse);
        SI_CHECK(res.body.find(R"("type":"thinking_delta","thinking":"plan step")") != std::string::npos);
        SI_CHECK(res.body.find(R"("type":"text_delta","text":"Hello ")") != std::string::npos);
        SI_CHECK(res.body.find(R"("type":"tool_use")") != std::string::npos);
        SI_CHECK(res.body.find(R"("type":"input_json_delta","partial_json":"{\"city\":\"Tokyo\"}")") != std::string::npos);
        SI_CHECK(res.body.find(R"("stop_reason":"tool_use")") != std::string::npos);
    }

    // 4b. Gemma 4 <|channel>thought...<channel|> & Inkling 2 <|content_thought|>...<|content_text|> (batch + SSE)
    {
        si::HttpRequest req;
        req.method = "POST";
        req.path = "/v1/chat/completions";
        req.body = R"({"model":"g4-think-model","max_tokens":16,"messages":[{"role":"user","content":"17*24"}]})";
        CapturedResponse res;
        router.handle(req, res);
        SI_CHECK(res.status == 200);
        auto j = si::parse_json(res.body);
        SI_CHECK(static_cast<bool>(j));
        const auto* msg = j->find("choices")->as_array()[0].find("message");
        SI_CHECK(msg->find("reasoning_content")->as_string() == "17*24=408");
        SI_CHECK(msg->find("content")->as_string() == "408");
    }
    {
        si::HttpRequest req;
        req.method = "POST";
        req.path = "/v1/chat/completions";
        req.body = R"({"model":"g4-think-model","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"17*24"}]})";
        CapturedResponse res;
        router.handle(req, res);
        SI_CHECK(res.status == 200 && res.is_sse);
        SI_CHECK(res.body.find(R"("reasoning_content":"17*24=408")") != std::string::npos);
        SI_CHECK(res.body.find(R"("content":"408")") != std::string::npos);
    }
    {
        si::HttpRequest req;
        req.method = "POST";
        req.path = "/v1/chat/completions";
        req.body = R"({"model":"ink-think-model","max_tokens":16,"messages":[{"role":"user","content":"17*24"}]})";
        CapturedResponse res;
        router.handle(req, res);
        SI_CHECK(res.status == 200);
        auto j = si::parse_json(res.body);
        SI_CHECK(static_cast<bool>(j));
        const auto* msg = j->find("choices")->as_array()[0].find("message");
        SI_CHECK(msg->find("reasoning_content")->as_string() == "ink step");
        SI_CHECK(msg->find("content")->as_string() == "final 408");
    }

    // 4c. Muse Glimmer 1.5 (to=self<|message|>...<|eom|> + to=user<|message|>) & Harmony (batch + SSE)
    {
        si::HttpRequest req;
        req.method = "POST";
        req.path = "/v1/chat/completions";
        req.body = R"({"model":"muse-think-model","max_tokens":16,"messages":[{"role":"user","content":"17*24"}]})";
        CapturedResponse res;
        router.handle(req, res);
        SI_CHECK(res.status == 200);
        auto j = si::parse_json(res.body);
        SI_CHECK(static_cast<bool>(j));
        const auto* msg = j->find("choices")->as_array()[0].find("message");
        SI_CHECK(msg->find("reasoning_content")->as_string() == "muse step 408");
        SI_CHECK(msg->find("content")->as_string() == "408");
    }
    {
        si::HttpRequest req;
        req.method = "POST";
        req.path = "/v1/chat/completions";
        req.body = R"({"model":"muse-think-model","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"17*24"}]})";
        CapturedResponse res;
        router.handle(req, res);
        SI_CHECK(res.status == 200 && res.is_sse);
        SI_CHECK(res.body.find(R"("reasoning_content":"muse step 408")") != std::string::npos);
        SI_CHECK(res.body.find(R"("content":"408")") != std::string::npos);
        SI_CHECK(res.body.find("to=user") == std::string::npos);
        SI_CHECK(res.body.find("to=self") == std::string::npos);
    }
    {
        si::HttpRequest req;
        req.method = "POST";
        req.path = "/v1/chat/completions";
        req.body = R"({"model":"muse-direct-model","max_tokens":16,"messages":[{"role":"user","content":"17*24"}]})";
        CapturedResponse res;
        router.handle(req, res);
        SI_CHECK(res.status == 200);
        auto j = si::parse_json(res.body);
        SI_CHECK(static_cast<bool>(j));
        const auto* msg = j->find("choices")->as_array()[0].find("message");
        SI_CHECK(msg->find("content")->as_string() == "Direct 408");
        SI_CHECK(msg->find("reasoning_content") == nullptr);
    }
    {
        si::HttpRequest req;
        req.method = "POST";
        req.path = "/v1/chat/completions";
        req.body = R"({"model":"harm-think-model","max_tokens":16,"messages":[{"role":"user","content":"17*24"}]})";
        CapturedResponse res;
        router.handle(req, res);
        SI_CHECK(res.status == 200);
        auto j = si::parse_json(res.body);
        SI_CHECK(static_cast<bool>(j));
        const auto* msg = j->find("choices")->as_array()[0].find("message");
        SI_CHECK(msg->find("reasoning_content")->as_string() == "harm step");
        SI_CHECK(msg->find("content")->as_string() == "harm 408");
    }

    // 5. OpenAI response_format json_object fence stripping
    {
        si::HttpRequest req;
        req.method = "POST";
        req.path = "/v1/chat/completions";
        req.body = R"({
            "model": "json-model",
            "max_tokens": 16,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": "Return json"}]
        })";
        CapturedResponse res;
        router.handle(req, res);
        SI_CHECK(res.status == 200);
        auto j = si::parse_json(res.body);
        SI_CHECK(static_cast<bool>(j));
        const std::string content = j->find("choices")->as_array()[0].find("message")->find("content")->as_string();
        auto parsed_inner = si::parse_json(content);
        SI_CHECK(static_cast<bool>(parsed_inner));
        SI_CHECK(parsed_inner->find("ok")->as_bool() == true);
        SI_CHECK(parsed_inner->find("val")->as_int() == 42);
    }

    // 6. Gemma 4 <|channel>thought, Muse to=self/to=user, and Qwen4 prefilled <think> (batch + SSE)
    auto check_thinking_model = [&](const std::string& mid, const std::string& exp_think, const std::string& exp_text) -> bool {
        // Batch OpenAI
        {
            si::HttpRequest req;
            req.method = "POST";
            req.path = "/v1/chat/completions";
            req.body = R"({"model":")" + mid + R"(","max_tokens":16,"messages":[{"role":"user","content":"17*23?"}]})";
            CapturedResponse res;
            router.handle(req, res);
            if (res.status != 200) return false;
            auto j = si::parse_json(res.body);
            if (!j) return false;
            const auto* msg = j->find("choices")->as_array()[0].find("message");
            if (!msg->find("reasoning_content") || msg->find("reasoning_content")->as_string() != exp_think) return false;
            if (!msg->find("content") || msg->find("content")->as_string() != exp_text) return false;
        }
        // SSE OpenAI
        {
            si::HttpRequest req;
            req.method = "POST";
            req.path = "/v1/chat/completions";
            req.body = R"({"model":")" + mid + R"(","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"17*23?"}]})";
            CapturedResponse res;
            router.handle(req, res);
            if (res.status != 200 || !res.is_sse) return false;
            if (res.body.find("\"reasoning_content\"") == std::string::npos) return false;
            if (res.body.find("\"content\":\"" + exp_text + "\"") == std::string::npos) return false;
        }
        // Batch Anthropic
        {
            si::HttpRequest req;
            req.method = "POST";
            req.path = "/v1/messages";
            req.body = R"({"model":")" + mid + R"(","max_tokens":16,"messages":[{"role":"user","content":"17*23?"}]})";
            CapturedResponse res;
            router.handle(req, res);
            if (res.status != 200) return false;
            auto j = si::parse_json(res.body);
            if (!j) return false;
            const auto& blocks = j->find("content")->as_array();
            if (blocks.size() != 2) return false;
            if (blocks[0].find("type")->as_string() != "thinking" || blocks[0].find("thinking")->as_string() != exp_think) return false;
            if (blocks[1].find("type")->as_string() != "text" || blocks[1].find("text")->as_string() != exp_text) return false;
        }
        return true;
    };
    SI_CHECK(check_thinking_model("gemma4-model", "17*23=391", "The answer is 391."));
    SI_CHECK(check_thinking_model("muse-model", "17*23=391", "391"));
    SI_CHECK(check_thinking_model("qwen4-model", "step 1: 340+51", "391"));

    sched.shutdown();
    fs::remove_all(dir_tool);
    fs::remove_all(dir_json);
    fs::remove_all(dir_gemma4);
    fs::remove_all(dir_muse);
    fs::remove_all(dir_qwen4);
    fs::remove_all(dir_g4_think);
    fs::remove_all(dir_ink_think);
    fs::remove_all(dir_muse_think);
    fs::remove_all(dir_muse_direct);
    fs::remove_all(dir_harm_think);
    std::cout << "  [API] OpenAI & Anthropic tool calling, thinking SSE, and JSON mode verified\n";
    return 0;
}

// ============================================================================
// 6. Auto Hetero-TP vs Asymmetric PP Cost Model Verification
// ============================================================================
int test_auto_tp_vs_pp(si::Device* cpu, si::Device* vk) {
    if (!vk) {
        std::cout << "  [Auto TP/PP] skipped (needs >= 2 compute devices)\n";
        return 0;
    }

    si::ModelConfig big_cfg{};
    big_cfg.num_layers = 32;
    big_cfg.hidden_size = 4096;
    big_cfg.intermediate_size = 14336;
    big_cfg.num_heads = 32;
    big_cfg.num_kv_heads = 8;
    big_cfg.head_dim = 128;
    big_cfg.vocab_size = 32000;

    // Fast all-reduce (5 us) + big layer weights -> TP bandwidth summing wins!
    si::PlacementOptions fast_ar{};
    fast_ar.preserve_device_order = true;
    fast_ar.split_ratios = {0.6, 0.4};
    fast_ar.auto_parallel_mode = true;
    fast_ar.measured_all_reduce_us = 5.0;
    auto p_tp = si::PlacementPlanner::plan(big_cfg, {vk, cpu}, fast_ar);
    SI_CHECK(static_cast<bool>(p_tp));
    SI_CHECK(p_tp->parallel_mode == "hetero_tp");
    SI_CHECK(!p_tp->layers[0].tp_shards.empty());

    // Slow all-reduce (20000 us) -> Asymmetric PP avoids collective overhead!
    si::PlacementOptions slow_ar = fast_ar;
    slow_ar.measured_all_reduce_us = 20000.0;
    auto p_pp = si::PlacementPlanner::plan(big_cfg, {vk, cpu}, slow_ar);
    SI_CHECK(static_cast<bool>(p_pp));
    SI_CHECK(p_pp->parallel_mode == "pp");
    SI_CHECK(p_pp->layers[0].tp_shards.empty());
    SI_CHECK(p_pp->cross_device_cuts == 1);

    std::cout << "  [Auto TP/PP] fast_ar -> " << p_tp->parallel_mode
              << ", slow_ar -> " << p_pp->parallel_mode << "\n";
    return 0;
}

} // namespace

int main() {
    si::DeviceRegistry reg;
    si::EngineConfig cfg{};
    cfg.probe.run_bandwidth_probe = false;
    cfg.probe.run_compute_probe = false;
    SI_CHECK(static_cast<bool>(reg.discover(cfg)));

    si::Device* cpu = reg.find_device("cpu:0");
    si::Device* vk = reg.find_device("vulkan:0");
    SI_CHECK(cpu != nullptr);

    std::cout << "=== Phase 5B Architecture, Chat Template & API Verification ===\n";
    if (int rc = test_gemma_cpu_vs_vulkan(cpu, vk); rc != 0) return rc;
    if (int rc = test_mistral_sliding_window(cpu, vk); rc != 0) return rc;
    if (int rc = test_deepseek_mla_cpu_vs_vulkan(cpu, vk); rc != 0) return rc;
    if (int rc = test_chat_templates(); rc != 0) return rc;
    if (int rc = test_api_tools_thinking_json(reg, cpu); rc != 0) return rc;
    if (int rc = test_auto_tp_vs_pp(cpu, vk); rc != 0) return rc;

    std::cout << "ALL PHASE 5B ARCH & API TESTS PASSED!\n";
    return 0;
}
