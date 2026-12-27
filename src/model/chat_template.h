#pragma once

#include <string>
#include <vector>

namespace si {

struct ChatMessage {
    std::string role;
    std::string content;
};

struct ChatRenderResult {
    std::string prompt;
    std::vector<std::string> stop_sequences;
    bool starts_in_thinking = false;
};

// Lightweight Jinja2 chat template evaluator supporting GGUF `tokenizer.chat_template`,
// HuggingFace `tokenizer_config.json` templates, and architecture-aware presets
// (ChatML/Qwen, Llama-3, Gemma, Mistral).
class ChatTemplateRenderer {
public:
    static ChatRenderResult render(const std::string& template_str,
                                   const std::string& arch,
                                   const std::vector<ChatMessage>& messages,
                                   bool add_generation_prompt = true,
                                   const std::string& bos_token = "",
                                   const std::string& eos_token = "");
};

} // namespace si
