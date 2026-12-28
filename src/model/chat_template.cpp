#include "model/chat_template.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <memory>
#include <sstream>
#include <unordered_map>
#include <variant>

namespace si {

namespace {

// ============================================================================
// Built-in fallback presets when a model provides no Jinja chat_template
// ============================================================================

ChatRenderResult render_preset(const std::string& arch,
                               const std::vector<ChatMessage>& messages,
                               bool add_generation_prompt,
                               const std::string& bos_token) {
    ChatRenderResult res;
    std::ostringstream ss;

    if (arch == "gemma4") {
        // Native Gemma 4 turn + thinking template (<|turn>...<turn|>, <|think|> in system turn).
        if (!bos_token.empty()) ss << bos_token;
        else if (add_generation_prompt) ss << "<bos>";
        std::string sys_text;
        for (const auto& m : messages) {
            if (m.role == "system" || m.role == "developer") {
                if (!sys_text.empty()) sys_text += "\n\n";
                sys_text += m.content;
            }
        }
        const bool include_think = add_generation_prompt || !bos_token.empty();
        if (include_think || !sys_text.empty()) {
            ss << "<|turn>system\n";
            if (include_think) ss << "<|think|>\n";
            if (!sys_text.empty()) ss << sys_text;
            ss << "<turn|>\n";
        }
        for (const auto& m : messages) {
            if (m.role == "system" || m.role == "developer") continue;
            const std::string role = (m.role == "assistant") ? "model"
                                   : (m.role == "tool") ? "user" : m.role;
            ss << "<|turn>" << role << "\n" << m.content << "<turn|>\n";
        }
        if (add_generation_prompt) {
            ss << "<|turn>model\n";
        }
        res.prompt = ss.str();
        res.stop_sequences = {"<turn|>", "<eos>"};
        return res;
    }

    if (arch.rfind("gemma", 0) == 0) {
        std::string pending_sys;
        for (const auto& m : messages) {
            if (m.role == "system") {
                if (!pending_sys.empty()) pending_sys += "\n\n";
                pending_sys += m.content;
                continue;
            }
            const std::string role = (m.role == "assistant") ? "model" : m.role;
            ss << "<start_of_turn>" << role << "\n";
            if (!pending_sys.empty() && role == "user") {
                ss << pending_sys << "\n\n";
                pending_sys.clear();
            }
            ss << m.content << "<end_of_turn>\n";
        }
        if (!pending_sys.empty()) {
            ss << "<start_of_turn>user\n" << pending_sys << "<end_of_turn>\n";
        }
        if (add_generation_prompt) {
            ss << "<start_of_turn>model\n";
        }
        res.prompt = ss.str();
        res.stop_sequences = {"<end_of_turn>"};
        return res;
    }

    if (arch == "mistral" || arch == "nemochonk") {
        std::string sys;
        bool first_user = true;
        if (!bos_token.empty()) ss << bos_token;
        else if (arch == "mistral") ss << "<s>";
        for (const auto& m : messages) {
            if (m.role == "system") {
                if (!sys.empty()) sys += "\n\n";
                sys += m.content;
            }
        }
        if (arch == "nemochonk" && !sys.empty()) {
            ss << "[SYSTEM_PROMPT]" << sys << "[/SYSTEM_PROMPT]";
            sys.clear();
        }
        for (std::size_t i = 0; i < messages.size(); ++i) {
            const auto& m = messages[i];
            if (m.role == "system") continue;
            const bool is_last = (i + 1 == messages.size());
            if (m.role == "user") {
                ss << "[INST]";
                if (first_user && !sys.empty()) {
                    ss << " " << sys << "\n\n";
                    first_user = false;
                } else if (arch == "mistral") {
                    ss << " ";
                }
                ss << m.content;
                // When add_generation_prompt is false on the final user turn (used by out-of-prompt
                // Slot 2 memory splicing), defer closing [/INST] so Slot 2 lands inside the turn!
                if (!is_last || add_generation_prompt) {
                    ss << (arch == "mistral" ? " [/INST]" : "[/INST]");
                }
            } else if (m.role == "assistant") {
                ss << (arch == "mistral" ? " " : "") << m.content << "</s>";
            }
        }
        res.prompt = ss.str();
        res.stop_sequences = {"</s>", "[INST]"};
        return res;
    }

    if (arch == "inkling2") {
        for (const auto& m : messages) {
            const std::string role = (m.role == "assistant") ? "model" : m.role;
            ss << "<|message_" << role << "|><|content_text|>" << m.content << "<|end_message|>";
        }
        if (add_generation_prompt) {
            ss << "<|message_model|>";
        }
        res.prompt = ss.str();
        res.stop_sequences = {"<|content_model_end_sampling|>"};
        return res;
    }

    if (arch == "museglimmer") {
        // Native Muse Glimmer 1.5 recipient-routed template (self -> <|eom|>, user -> <|eot|>).
        std::string sys_instr;
        for (const auto& m : messages) {
            if (m.role == "system" || m.role == "developer") {
                if (!sys_instr.empty()) sys_instr += "\n\n";
                sys_instr += m.content;
            }
        }
        const bool emit_default_sys = add_generation_prompt || !bos_token.empty();
        if (!bos_token.empty()) ss << bos_token;
        else if (add_generation_prompt) ss << "<|begin_of_text|>";
        if (emit_default_sys) {
            std::string sys_lower = sys_instr;
            std::transform(sys_lower.begin(), sys_lower.end(), sys_lower.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            ss << "<|start|>system<|message|>";
            if (!sys_instr.empty()) {
                ss << sys_instr << "\n\n";
            }
            if (sys_lower.find("reasoning strength:") == std::string::npos) {
                ss << "Reasoning strength: 512.\n\n";
            }
            ss << "Use the appropriate recipient for each message:\n\n"
               << "- \"self\": private reasoning and tool planning.\n"
               << "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n"
               << "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
               << "# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>";
        } else if (!sys_instr.empty()) {
            ss << "<|start|>system<|message|>" << sys_instr << "<|eot|>";
        }
        for (const auto& m : messages) {
            if (m.role == "system" || m.role == "developer") continue;
            if (m.role == "assistant") {
                ss << "<|start|>assistant to=user<|message|>" << m.content << "<|eot|>";
            } else {
                ss << "<|start|>" << m.role << "<|message|>" << m.content << "<|eot|>";
            }
        }
        if (add_generation_prompt) {
            ss << "<|start|>assistant";
        }
        res.prompt = ss.str();
        res.stop_sequences = {"<|eot|>", "<|end_of_text|>"};
        return res;
    }

    if (arch == "qwen4exp") {
        for (const auto& m : messages) {
            const std::string role = (m.role == "developer") ? "system" : m.role;
            ss << "<|im_start|>" << role << "\n" << m.content << "<|im_end|>\n";
        }
        if (add_generation_prompt) {
            ss << "<|im_start|>assistant\n<think>";
            res.starts_in_thinking = true;
        }
        res.prompt = ss.str();
        res.stop_sequences = {"<|im_end|>"};
        return res;
    }

    if (arch == "hy_v4_flash" || arch == "hy_v4") {
        // Native Tencent Hy4.1-flash template (<｜hy_start:opensource｜> / <think:opensource>).
        static const std::string kHyStart   = "<\xEF\xBD\x9C" "hy_start:opensource" "\xEF\xBD\x9C>";
        static const std::string kHyMiddle  = "<\xEF\xBD\x9C" "hy_middle:opensource" "\xEF\xBD\x9C>";
        static const std::string kHyEnd     = "<\xEF\xBD\x9C" "hy_end:opensource" "\xEF\xBD\x9C>";
        static const std::string kHyReason  = "<\xEF\xBD\x9C" "reasoning_mode:opensource" "\xEF\xBD\x9C>";
        static const std::string kHyThink   = "<think:opensource>";
        static const std::string kHyUnthink = "</think:opensource>";
        const bool has_leading_sys = (!messages.empty() &&
                                      (messages[0].role == "system" || messages[0].role == "developer"));
        if (!has_leading_sys) {
            ss << kHyStart << "system" << kHyMiddle
               << kHyReason << "reasoning_effort:high" << kHyEnd;
        }
        for (std::size_t i = 0; i < messages.size(); ++i) {
            const auto& m = messages[i];
            const std::string role = (m.role == "developer") ? "system" : m.role;
            if (role == "system") {
                ss << kHyStart << "system" << kHyMiddle << m.content;
                if (i == 0) ss << kHyReason << "reasoning_effort:high";
                ss << kHyEnd;
            } else if (role == "assistant") {
                ss << kHyStart << "assistant" << kHyMiddle
                   << kHyThink << kHyUnthink << m.content << kHyEnd;
            } else {
                ss << kHyStart << role << kHyMiddle << m.content << kHyEnd;
            }
        }
        if (add_generation_prompt) {
            ss << kHyStart << "assistant" << kHyMiddle << kHyThink;
            res.starts_in_thinking = true;
        }
        res.prompt = ss.str();
        res.stop_sequences = {kHyEnd};
        return res;
    }

    if (arch == "llama4") {
        ss << "<|begin_of_text|>";
        for (const auto& m : messages) {
            ss << "<|header_start|>" << m.role << "<|header_end|>\n\n"
               << m.content << "<|eot|>";
        }
        if (add_generation_prompt) {
            ss << "<|header_start|>assistant<|header_end|>\n\n";
        }
        res.prompt = ss.str();
        res.stop_sequences = {"<|eot|>", "<|eom|>", "<|end_of_text|>"};
        return res;
    }

    if (bos_token == "<|begin_of_text|>") {
        ss << "<|begin_of_text|>";
        for (const auto& m : messages) {
            ss << "<|start_header_id|>" << m.role << "<|end_header_id|>\n\n"
               << m.content << "<|eot_id|>";
        }
        if (add_generation_prompt) {
            ss << "<|start_header_id|>assistant<|end_header_id|>\n\n";
        }
        res.prompt = ss.str();
        res.stop_sequences = {"<|eot_id|>"};
        return res;
    }

    if (arch == "deepseek2" || arch == "deepseek_v41") {
        ss << "<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>";
        for (const auto& m : messages) {
            if (m.role == "system") {
                ss << m.content << "\n\n";
            } else if (m.role == "user") {
                ss << "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>" << m.content;
            } else if (m.role == "assistant") {
                ss << "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>" << m.content
                   << "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>";
            }
        }
        if (add_generation_prompt) {
            ss << "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>";
        }
        res.prompt = ss.str();
        res.stop_sequences = {"<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>"};
        return res;
    }

    if (arch == "phi3" || arch == "phi4") {
        for (const auto& m : messages) {
            ss << "<|" << m.role << "|>\n" << m.content << "<|end|>\n";
        }
        if (add_generation_prompt) {
            ss << "<|assistant|>\n";
        }
        res.prompt = ss.str();
        res.stop_sequences = {"<|end|>", "<|endoftext|>"};
        return res;
    }

    if (arch == "cohere") {
        ss << "<BOS_TOKEN>";
        for (const auto& m : messages) {
            const std::string role = (m.role == "assistant") ? "CHATBOT" : (m.role == "system" ? "SYSTEM" : "USER");
            ss << "<|START_OF_TURN_TOKEN|><|" << role << "_TOKEN|>" << m.content << "<|END_OF_TURN_TOKEN|>";
        }
        if (add_generation_prompt) {
            ss << "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>";
        }
        res.prompt = ss.str();
        res.stop_sequences = {"<|END_OF_TURN_TOKEN|>"};
        return res;
    }

    if (arch == "glm4moe" || arch == "glm4" || arch == "glm5_next" || arch == "glm_loop") {
        ss << "[gMASK]<sop>";
        for (const auto& m : messages) {
            ss << "<|" << m.role << "|>\n" << m.content;
        }
        if (add_generation_prompt) {
            ss << "<|assistant|>\n";
        }
        res.prompt = ss.str();
        res.stop_sequences = {"<|user|>", "<|endoftext|>", "<|observation|>"};
        return res;
    }

    if (arch == "kimi_k3") {
        // Moonshot AI Kimi-K3 / Kimi-K2.5 chat format (<|im_system|>/<|im_user|>/<|im_assistant|> + <|im_middle|>/<|im_end|>)
        for (const auto& m : messages) {
            const std::string rtag = (m.role == "system" || m.role == "developer") ? "system"
                                   : (m.role == "assistant") ? "assistant"
                                   : (m.role == "tool") ? "tool" : "user";
            ss << "<|im_" << rtag << "|>" << rtag << "<|im_middle|>" << m.content << "<|im_end|>";
        }
        if (add_generation_prompt) {
            ss << "<|im_assistant|>assistant<|im_middle|>";
        }
        res.prompt = ss.str();
        res.stop_sequences = {"<|im_end|>", "<|eot|>"};
        return res;
    }

    if (arch == "minimax_m2" || arch == "minimax_m3" || arch == "minimax_m4") {
        for (const auto& m : messages) {
            ss << "<|im_start|>" << m.role << "\n" << m.content << "<|im_end|>\n";
        }
        if (add_generation_prompt) {
            ss << "<|im_start|>assistant\n<think>\n";
            res.starts_in_thinking = true;
        }
        res.prompt = ss.str();
        res.stop_sequences = {"<|im_end|>", "<|endoftext|>"};
        return res;
    }

    if (arch == "olmo2" || arch == "olmo3") {
        ss << "<|endoftext|>";
        for (const auto& m : messages) {
            ss << "<|" << m.role << "|>\n" << m.content << "\n";
        }
        if (add_generation_prompt) {
            ss << "<|assistant|>\n";
        }
        res.prompt = ss.str();
        res.stop_sequences = {"<|endoftext|>", "<|user|>"};
        return res;
    }

    if (arch == "granite") {
        for (const auto& m : messages) {
            ss << "<|start_of_role|>" << m.role << "<|end_of_role|>" << m.content << "<|end_of_text|>\n";
        }
        if (add_generation_prompt) {
            ss << "<|start_of_role|>assistant<|end_of_role|>";
        }
        res.prompt = ss.str();
        res.stop_sequences = {"<|end_of_text|>"};
        return res;
    }

    // Default: ChatML (Qwen2/2.5/3, generic)
    for (const auto& m : messages) {
        ss << "<|im_start|>" << m.role << "\n" << m.content << "<|im_end|>\n";
    }
    if (add_generation_prompt) {
        ss << "<|im_start|>assistant\n";
    }
    res.prompt = ss.str();
    res.stop_sequences = {"<|im_end|>"};
    return res;
}

std::vector<std::string> infer_stops_from_template(const std::string& tmpl) {
    std::vector<std::string> stops;
    auto check = [&](const char* marker) {
        if (tmpl.find(marker) != std::string::npos) stops.emplace_back(marker);
    };
    check("<|im_end|>");
    check("<|eot_id|>");
    check("<|eot|>");
    check("<|eom|>");
    check("<|observation|>");
    check("<|end_of_text|>");
    check("<turn|>");
    check("<end_of_turn>");
    check("<|content_model_end_sampling|>");
    check("<|end|>");
    check("<|endoftext|>");
    check("<|return|>");
    check("<|END_OF_TURN_TOKEN|>");
    check("<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>");
    if (stops.empty() && tmpl.find("</s>") != std::string::npos) {
        stops.emplace_back("</s>");
    }
    return stops;
}

// ============================================================================
// Lightweight Jinja2 template evaluator
// ============================================================================

struct JVal;
using JList = std::vector<JVal>;
using JMap = std::unordered_map<std::string, JVal>;

struct JVal {
    std::variant<std::monostate, bool, int64_t, std::string, std::shared_ptr<JList>, std::shared_ptr<JMap>> v;
    bool undefined = false;

    JVal() : v(std::monostate{}) {}
    JVal(bool b) : v(b) {}
    JVal(int64_t i) : v(i) {}
    JVal(std::string s) : v(std::move(s)) {}
    JVal(std::shared_ptr<JList> l) : v(std::move(l)) {}
    JVal(std::shared_ptr<JMap> m) : v(std::move(m)) {}

    static JVal make_undefined() {
        JVal x;
        x.undefined = true;
        return x;
    }

    bool truthy() const noexcept {
        if (std::holds_alternative<std::monostate>(v)) return false;
        if (auto* b = std::get_if<bool>(&v)) return *b;
        if (auto* i = std::get_if<int64_t>(&v)) return *i != 0;
        if (auto* s = std::get_if<std::string>(&v)) return !s->empty();
        if (auto* l = std::get_if<std::shared_ptr<JList>>(&v)) return *l && !(*l)->empty();
        if (auto* m = std::get_if<std::shared_ptr<JMap>>(&v)) return *m && !(*m)->empty();
        return false;
    }

    std::string to_string() const {
        if (auto* s = std::get_if<std::string>(&v)) return *s;
        if (auto* i = std::get_if<int64_t>(&v)) return std::to_string(*i);
        if (auto* b = std::get_if<bool>(&v)) return *b ? "True" : "False";
        return "";
    }

    bool equals(const JVal& o) const {
        if (auto* a = std::get_if<std::string>(&v)) {
            if (auto* b = std::get_if<std::string>(&o.v)) return *a == *b;
        }
        if (auto* a = std::get_if<int64_t>(&v)) {
            if (auto* b = std::get_if<int64_t>(&o.v)) return *a == *b;
        }
        if (auto* a = std::get_if<bool>(&v)) {
            if (auto* b = std::get_if<bool>(&o.v)) return *a == *b;
        }
        if (std::holds_alternative<std::monostate>(v) && std::holds_alternative<std::monostate>(o.v)) {
            return true;
        }
        return false;
    }
};

struct Chunk {
    enum class Kind { Text, Expr, Stmt } kind = Kind::Text;
    std::string body;
};

std::string trim_ws(std::string_view s) {
    std::size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    std::size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return std::string(s.substr(a, b - a));
}

void rtrim_inplace(std::string& s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
}

void ltrim_inplace(std::string& s) {
    std::size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    s.erase(0, a);
}

std::vector<Chunk> lex_template(const std::string& tmpl) {
    std::vector<Chunk> chunks;
    std::size_t pos = 0;
    bool trim_next_text = false;

    while (pos < tmpl.size()) {
        std::size_t next_tag = std::string::npos;
        const std::size_t p1 = tmpl.find("{{", pos);
        const std::size_t p2 = tmpl.find("{%", pos);
        const std::size_t p3 = tmpl.find("{#", pos);
        next_tag = std::min({p1, p2, p3});

        if (next_tag == std::string::npos) {
            std::string txt = tmpl.substr(pos);
            if (trim_next_text) ltrim_inplace(txt);
            if (!txt.empty()) chunks.push_back({Chunk::Kind::Text, std::move(txt)});
            break;
        }

        if (next_tag > pos) {
            std::string txt = tmpl.substr(pos, next_tag - pos);
            if (trim_next_text) ltrim_inplace(txt);
            chunks.push_back({Chunk::Kind::Text, std::move(txt)});
        }
        trim_next_text = false;

        const char tag_c = tmpl[next_tag + 1];
        const std::string close_tok = (tag_c == '{') ? "}}" : (tag_c == '%') ? "%}" : "#}";
        const std::size_t end_tag = tmpl.find(close_tok, next_tag + 2);
        if (end_tag == std::string::npos) {
            chunks.push_back({Chunk::Kind::Text, tmpl.substr(next_tag)});
            break;
        }

        std::size_t inner_begin = next_tag + 2;
        std::size_t inner_end = end_tag;
        if (inner_begin < inner_end && tmpl[inner_begin] == '-') {
            ++inner_begin;
            if (!chunks.empty() && chunks.back().kind == Chunk::Kind::Text) {
                rtrim_inplace(chunks.back().body);
            }
        }
        bool trim_right = false;
        if (inner_end > inner_begin && tmpl[inner_end - 1] == '-') {
            --inner_end;
            trim_right = true;
        }

        if (tag_c != '#') {
            std::string inner = trim_ws(std::string_view(tmpl).substr(inner_begin, inner_end - inner_begin));
            chunks.push_back({tag_c == '{' ? Chunk::Kind::Expr : Chunk::Kind::Stmt, std::move(inner)});
        }
        trim_next_text = trim_right;
        pos = end_tag + 2;
    }
    return chunks;
}

class ExprEval {
public:
    ExprEval(std::string_view src, const std::unordered_map<std::string, JVal>& env)
        : s_(src), env_(env) {}

    JVal eval() { return parse_or(); }

private:
    void skip_ws() {
        while (p_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[p_]))) ++p_;
    }

    bool match_kw(std::string_view kw) {
        skip_ws();
        if (p_ + kw.size() > s_.size()) return false;
        if (s_.substr(p_, kw.size()) != kw) return false;
        if (p_ + kw.size() < s_.size()) {
            const unsigned char next = static_cast<unsigned char>(s_[p_ + kw.size()]);
            if (std::isalnum(next) || next == '_') return false;
        }
        p_ += kw.size();
        return true;
    }

    bool match_op(std::string_view op) {
        skip_ws();
        if (p_ + op.size() <= s_.size() && s_.substr(p_, op.size()) == op) {
            p_ += op.size();
            return true;
        }
        return false;
    }

    JVal parse_or() {
        JVal lhs = parse_and();
        while (match_kw("or")) {
            JVal rhs = parse_and();
            lhs = JVal(lhs.truthy() || rhs.truthy());
        }
        return lhs;
    }

    JVal parse_and() {
        JVal lhs = parse_not();
        while (match_kw("and")) {
            JVal rhs = parse_not();
            lhs = JVal(lhs.truthy() && rhs.truthy());
        }
        return lhs;
    }

    JVal parse_not() {
        if (match_kw("not")) {
            return JVal(!parse_not().truthy());
        }
        return parse_cmp();
    }

    JVal parse_cmp() {
        JVal lhs = parse_concat();
        while (true) {
            if (match_op("==")) {
                lhs = JVal(lhs.equals(parse_concat()));
            } else if (match_op("!=")) {
                lhs = JVal(!lhs.equals(parse_concat()));
            } else if (match_op("<=")) {
                JVal rhs = parse_concat();
                auto* a = std::get_if<int64_t>(&lhs.v);
                auto* b = std::get_if<int64_t>(&rhs.v);
                lhs = JVal(a && b ? (*a <= *b) : (lhs.to_string() <= rhs.to_string()));
            } else if (match_op(">=")) {
                JVal rhs = parse_concat();
                auto* a = std::get_if<int64_t>(&lhs.v);
                auto* b = std::get_if<int64_t>(&rhs.v);
                lhs = JVal(a && b ? (*a >= *b) : (lhs.to_string() >= rhs.to_string()));
            } else if (match_op("<")) {
                JVal rhs = parse_concat();
                auto* a = std::get_if<int64_t>(&lhs.v);
                auto* b = std::get_if<int64_t>(&rhs.v);
                lhs = JVal(a && b ? (*a < *b) : (lhs.to_string() < rhs.to_string()));
            } else if (match_op(">")) {
                JVal rhs = parse_concat();
                auto* a = std::get_if<int64_t>(&lhs.v);
                auto* b = std::get_if<int64_t>(&rhs.v);
                lhs = JVal(a && b ? (*a > *b) : (lhs.to_string() > rhs.to_string()));
            } else if (match_kw("is")) {
                const bool neg = match_kw("not");
                const std::string test = read_ident();
                bool ok = false;
                if (test == "defined") {
                    ok = !lhs.undefined;
                } else if (test == "undefined") {
                    ok = lhs.undefined;
                } else if (test == "none" || test == "None") {
                    ok = std::holds_alternative<std::monostate>(lhs.v);
                } else if (test == "string") {
                    ok = std::holds_alternative<std::string>(lhs.v);
                } else if (test == "mapping") {
                    ok = std::holds_alternative<std::shared_ptr<JMap>>(lhs.v);
                } else if (test == "iterable") {
                    ok = std::holds_alternative<std::shared_ptr<JList>>(lhs.v) ||
                         std::holds_alternative<std::shared_ptr<JMap>>(lhs.v) ||
                         std::holds_alternative<std::string>(lhs.v);
                } else if (test == "boolean") {
                    ok = std::holds_alternative<bool>(lhs.v);
                }
                lhs = JVal(neg ? !ok : ok);
            } else if (match_kw("in")) {
                JVal rhs = parse_concat();
                bool found = false;
                if (auto* l = std::get_if<std::shared_ptr<JList>>(&rhs.v); l && *l) {
                    for (const auto& item : **l) {
                        if (lhs.equals(item)) { found = true; break; }
                    }
                } else if (auto* rs = std::get_if<std::string>(&rhs.v)) {
                    found = (rs->find(lhs.to_string()) != std::string::npos);
                }
                lhs = JVal(found);
            } else if (match_kw("not")) {
                if (match_kw("in")) {
                    JVal rhs = parse_concat();
                    bool found = false;
                    if (auto* l = std::get_if<std::shared_ptr<JList>>(&rhs.v); l && *l) {
                        for (const auto& item : **l) {
                            if (lhs.equals(item)) { found = true; break; }
                        }
                    } else if (auto* rs = std::get_if<std::string>(&rhs.v)) {
                        found = (rs->find(lhs.to_string()) != std::string::npos);
                    }
                    lhs = JVal(!found);
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        return lhs;
    }

    JVal parse_concat() {
        JVal lhs = parse_filter();
        while (true) {
            skip_ws();
            if (p_ < s_.size() && (s_[p_] == '+' || s_[p_] == '~')) {
                const char op = s_[p_++];
                JVal rhs = parse_filter();
                if (op == '+' && std::holds_alternative<int64_t>(lhs.v) &&
                    std::holds_alternative<int64_t>(rhs.v)) {
                    lhs = JVal(std::get<int64_t>(lhs.v) + std::get<int64_t>(rhs.v));
                } else {
                    lhs = JVal(lhs.to_string() + rhs.to_string());
                }
            } else {
                break;
            }
        }
        return lhs;
    }

    JVal parse_filter() {
        JVal val = parse_postfix();
        while (match_op("|")) {
            const std::string fname = read_ident();
            if (fname == "trim" || fname == "strip") {
                val = JVal(trim_ws(val.to_string()));
            } else if (fname == "lower") {
                std::string t = val.to_string();
                std::transform(t.begin(), t.end(), t.begin(),
                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                val = JVal(std::move(t));
            } else if (fname == "upper") {
                std::string t = val.to_string();
                std::transform(t.begin(), t.end(), t.begin(),
                               [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
                val = JVal(std::move(t));
            } else if (fname == "length") {
                int64_t len = 0;
                if (auto* l = std::get_if<std::shared_ptr<JList>>(&val.v); l && *l) {
                    len = static_cast<int64_t>((*l)->size());
                } else if (auto* m = std::get_if<std::shared_ptr<JMap>>(&val.v); m && *m) {
                    len = static_cast<int64_t>((*m)->size());
                } else if (auto* sv = std::get_if<std::string>(&val.v)) {
                    len = static_cast<int64_t>(sv->size());
                }
                val = JVal(len);
            }
        }
        return val;
    }

    std::string read_ident() {
        skip_ws();
        const std::size_t st = p_;
        while (p_ < s_.size() &&
               (std::isalnum(static_cast<unsigned char>(s_[p_])) || s_[p_] == '_')) {
            ++p_;
        }
        return std::string(s_.substr(st, p_ - st));
    }

    JVal parse_postfix() {
        JVal cur = parse_primary();
        while (true) {
            skip_ws();
            if (p_ < s_.size() && s_[p_] == '.') {
                ++p_;
                const std::string attr = read_ident();
                // Handle simple zero-arg string methods like .strip() / .lower() / .upper()
                skip_ws();
                if (p_ < s_.size() && s_[p_] == '(') {
                    ++p_;
                    while (p_ < s_.size() && s_[p_] != ')') ++p_;
                    if (p_ < s_.size()) ++p_;
                    if (attr == "strip" || attr == "trim") {
                        cur = JVal(trim_ws(cur.to_string()));
                    } else if (attr == "lower") {
                        std::string t = cur.to_string();
                        std::transform(t.begin(), t.end(), t.begin(),
                                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                        cur = JVal(std::move(t));
                    } else if (attr == "upper") {
                        std::string t = cur.to_string();
                        std::transform(t.begin(), t.end(), t.begin(),
                                       [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
                        cur = JVal(std::move(t));
                    }
                    continue;
                }
                if (auto* m = std::get_if<std::shared_ptr<JMap>>(&cur.v); m && *m) {
                    auto it = (*m)->find(attr);
                    cur = (it != (*m)->end()) ? it->second : JVal::make_undefined();
                } else {
                    cur = JVal::make_undefined();
                }
            } else if (p_ < s_.size() && s_[p_] == '[') {
                ++p_;
                skip_ws();
                bool is_slice = false;
                bool has_start = false;
                JVal idx;
                if (p_ < s_.size() && s_[p_] == ':') {
                    is_slice = true;
                } else {
                    idx = parse_or();
                    has_start = true;
                    skip_ws();
                    if (p_ < s_.size() && s_[p_] == ':') is_slice = true;
                }
                if (is_slice) {
                    if (p_ < s_.size() && s_[p_] == ':') ++p_;
                    skip_ws();
                    bool has_end = false;
                    JVal end_idx;
                    if (p_ < s_.size() && s_[p_] != ']') {
                        end_idx = parse_or();
                        has_end = true;
                    }
                    skip_ws();
                    if (p_ < s_.size() && s_[p_] == ']') ++p_;
                    if (auto* l = std::get_if<std::shared_ptr<JList>>(&cur.v); l && *l) {
                        const int64_t n = static_cast<int64_t>((*l)->size());
                        int64_t st = has_start && std::holds_alternative<int64_t>(idx.v) ? std::get<int64_t>(idx.v) : 0;
                        int64_t en = has_end && std::holds_alternative<int64_t>(end_idx.v) ? std::get<int64_t>(end_idx.v) : n;
                        if (st < 0) st += n;
                        if (en < 0) en += n;
                        st = std::clamp<int64_t>(st, 0, n);
                        en = std::clamp<int64_t>(en, st, n);
                        auto sub = std::make_shared<JList>();
                        for (int64_t k = st; k < en; ++k) sub->push_back((**l)[static_cast<std::size_t>(k)]);
                        cur = JVal(std::move(sub));
                    } else if (auto* sv = std::get_if<std::string>(&cur.v)) {
                        const int64_t n = static_cast<int64_t>(sv->size());
                        int64_t st = has_start && std::holds_alternative<int64_t>(idx.v) ? std::get<int64_t>(idx.v) : 0;
                        int64_t en = has_end && std::holds_alternative<int64_t>(end_idx.v) ? std::get<int64_t>(end_idx.v) : n;
                        if (st < 0) st += n;
                        if (en < 0) en += n;
                        st = std::clamp<int64_t>(st, 0, n);
                        en = std::clamp<int64_t>(en, st, n);
                        cur = JVal(sv->substr(static_cast<std::size_t>(st), static_cast<std::size_t>(en - st)));
                    } else {
                        cur = JVal::make_undefined();
                    }
                    continue;
                }
                if (p_ < s_.size() && s_[p_] == ']') ++p_;
                if (auto* m = std::get_if<std::shared_ptr<JMap>>(&cur.v); m && *m) {
                    auto it = (*m)->find(idx.to_string());
                    cur = (it != (*m)->end()) ? it->second : JVal::make_undefined();
                } else if (auto* l = std::get_if<std::shared_ptr<JList>>(&cur.v); l && *l) {
                    if (auto* iv = std::get_if<int64_t>(&idx.v)) {
                        int64_t i = *iv;
                        if (i < 0) i += static_cast<int64_t>((*l)->size());
                        if (i >= 0 && static_cast<std::size_t>(i) < (*l)->size()) {
                            cur = (**l)[static_cast<std::size_t>(i)];
                        } else {
                            cur = JVal::make_undefined();
                        }
                    } else {
                        cur = JVal::make_undefined();
                    }
                } else {
                    cur = JVal::make_undefined();
                }
            } else {
                break;
            }
        }
        return cur;
    }

    JVal parse_primary() {
        skip_ws();
        if (p_ >= s_.size()) return JVal{};
        const char c = s_[p_];
        if (c == '(') {
            ++p_;
            JVal v = parse_or();
            skip_ws();
            if (p_ < s_.size() && s_[p_] == ')') ++p_;
            return v;
        }
        if (c == '[') {
            ++p_;
            auto list = std::make_shared<JList>();
            skip_ws();
            while (p_ < s_.size() && s_[p_] != ']') {
                const std::size_t before = p_;
                list->push_back(parse_or());
                skip_ws();
                if (p_ < s_.size() && s_[p_] == ',') {
                    ++p_;
                    skip_ws();
                } else if (p_ == before) {
                    // Unrecognized token inside list literal; stop rather than looping forever.
                    break;
                }
            }
            if (p_ < s_.size() && s_[p_] == ']') ++p_;
            return JVal(std::move(list));
        }
        if (c == '{') {
            ++p_;
            auto map = std::make_shared<JMap>();
            skip_ws();
            while (p_ < s_.size() && s_[p_] != '}') {
                const std::size_t before = p_;
                JVal key = parse_or();
                skip_ws();
                if (p_ < s_.size() && s_[p_] == ':') {
                    ++p_;
                    JVal val = parse_or();
                    (*map)[key.to_string()] = std::move(val);
                }
                skip_ws();
                if (p_ < s_.size() && s_[p_] == ',') {
                    ++p_;
                    skip_ws();
                } else if (p_ == before) {
                    // Unrecognized token inside dict literal; stop rather than looping forever.
                    break;
                }
            }
            if (p_ < s_.size() && s_[p_] == '}') ++p_;
            return JVal(std::move(map));
        }
        if (c == '\'' || c == '"') {
            const char q = s_[p_++];
            std::string out;
            while (p_ < s_.size() && s_[p_] != q) {
                if (s_[p_] == '\\' && p_ + 1 < s_.size()) {
                    ++p_;
                    char e = s_[p_++];
                    switch (e) {
                        case 'n': out.push_back('\n'); break;
                        case 't': out.push_back('\t'); break;
                        case 'r': out.push_back('\r'); break;
                        default:  out.push_back(e); break;
                    }
                } else {
                    out.push_back(s_[p_++]);
                }
            }
            if (p_ < s_.size() && s_[p_] == q) ++p_;
            return JVal(std::move(out));
        }
        if (std::isdigit(static_cast<unsigned char>(c)) ||
            (c == '-' && p_ + 1 < s_.size() && std::isdigit(static_cast<unsigned char>(s_[p_ + 1])))) {
            const std::size_t st = p_;
            if (s_[p_] == '-') ++p_;
            while (p_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[p_]))) ++p_;
            return JVal(static_cast<int64_t>(std::stoll(std::string(s_.substr(st, p_ - st)))));
        }
        const std::string id = read_ident();
        if (id == "true" || id == "True") return JVal(true);
        if (id == "false" || id == "False") return JVal(false);
        if (id == "none" || id == "None") return JVal{};
        auto it = env_.find(id);
        return (it != env_.end()) ? it->second : JVal::make_undefined();
    }

    std::string_view s_;
    std::size_t p_ = 0;
    const std::unordered_map<std::string, JVal>& env_;
};

std::size_t find_matching_block_end(const std::vector<Chunk>& chunks, std::size_t start_idx,
                                    const char* open_kw, const char* close_kw) {
    int depth = 1;
    for (std::size_t i = start_idx + 1; i < chunks.size(); ++i) {
        if (chunks[i].kind != Chunk::Kind::Stmt) continue;
        const auto& b = chunks[i].body;
        if (b.rfind(open_kw, 0) == 0 && (b.size() == std::strlen(open_kw) || std::isspace(static_cast<unsigned char>(b[std::strlen(open_kw)])))) {
            ++depth;
        } else if (b == close_kw) {
            if (--depth == 0) return i;
        }
    }
    return chunks.size();
}

void exec_chunks(const std::vector<Chunk>& chunks, std::size_t begin, std::size_t end,
                 std::unordered_map<std::string, JVal>& env, std::string& out) {
    for (std::size_t i = begin; i < end; ) {
        const auto& ch = chunks[i];
        if (ch.kind == Chunk::Kind::Text) {
            out += ch.body;
            ++i;
            continue;
        }
        if (ch.kind == Chunk::Kind::Expr) {
            out += ExprEval(ch.body, env).eval().to_string();
            ++i;
            continue;
        }

        const std::string& stmt = ch.body;
        if (stmt.rfind("macro ", 0) == 0) {
            const std::size_t end_macro = find_matching_block_end(chunks, i, "macro", "endmacro");
            i = (end_macro < end) ? (end_macro + 1) : end;
            continue;
        }
        if (stmt.rfind("set ", 0) == 0) {
            const auto eq = stmt.find('=');
            if (eq != std::string::npos) {
                const std::string var = trim_ws(std::string_view(stmt).substr(4, eq - 4));
                const std::string expr = trim_ws(std::string_view(stmt).substr(eq + 1));
                env[var] = ExprEval(expr, env).eval();
            }
            ++i;
            continue;
        }

        if (stmt.rfind("if ", 0) == 0) {
            const std::size_t end_if = find_matching_block_end(chunks, i, "if", "endif");
            // Collect top-level branches (if / elif / else) within [i..end_if)
            struct Branch { std::string cond; bool is_else; std::size_t b_start; std::size_t b_end; };
            std::vector<Branch> branches;
            int depth = 0;
            std::size_t cur_start = i + 1;
            std::string cur_cond = trim_ws(std::string_view(stmt).substr(3));
            bool cur_else = false;

            for (std::size_t k = i + 1; k < end_if; ++k) {
                if (chunks[k].kind != Chunk::Kind::Stmt) continue;
                const auto& b = chunks[k].body;
                if (b.rfind("if ", 0) == 0) {
                    ++depth;
                } else if (b == "endif") {
                    --depth;
                } else if (depth == 0 && b.rfind("elif ", 0) == 0) {
                    branches.push_back({cur_cond, cur_else, cur_start, k});
                    cur_cond = trim_ws(std::string_view(b).substr(5));
                    cur_else = false;
                    cur_start = k + 1;
                } else if (depth == 0 && b == "else") {
                    branches.push_back({cur_cond, cur_else, cur_start, k});
                    cur_cond.clear();
                    cur_else = true;
                    cur_start = k + 1;
                }
            }
            branches.push_back({cur_cond, cur_else, cur_start, end_if});

            for (const auto& br : branches) {
                if (br.is_else || ExprEval(br.cond, env).eval().truthy()) {
                    exec_chunks(chunks, br.b_start, br.b_end, env, out);
                    break;
                }
            }
            i = (end_if < end) ? (end_if + 1) : end;
            continue;
        }

        if (stmt.rfind("for ", 0) == 0) {
            const std::size_t end_for = find_matching_block_end(chunks, i, "for", "endfor");
            const auto in_pos = stmt.find(" in ");
            if (in_pos != std::string::npos) {
                const std::string var = trim_ws(std::string_view(stmt).substr(4, in_pos - 4));
                const std::string iter_expr = trim_ws(std::string_view(stmt).substr(in_pos + 4));
                JVal seq = ExprEval(iter_expr, env).eval();
                if (auto* l = std::get_if<std::shared_ptr<JList>>(&seq.v); l && *l) {
                    const auto& items = **l;
                    for (std::size_t idx = 0; idx < items.size(); ++idx) {
                        env[var] = items[idx];
                        auto loop_map = std::make_shared<JMap>();
                        (*loop_map)["index0"] = JVal(static_cast<int64_t>(idx));
                        (*loop_map)["index"] = JVal(static_cast<int64_t>(idx + 1));
                        (*loop_map)["first"] = JVal(idx == 0);
                        (*loop_map)["last"] = JVal(idx + 1 == items.size());
                        (*loop_map)["length"] = JVal(static_cast<int64_t>(items.size()));
                        env["loop"] = JVal(loop_map);
                        exec_chunks(chunks, i + 1, end_for, env, out);
                    }
                }
            }
            i = (end_for < end) ? (end_for + 1) : end;
            continue;
        }

        ++i;
    }
}

} // namespace

ChatRenderResult ChatTemplateRenderer::render(const std::string& template_str,
                                              const std::string& arch,
                                              const std::vector<ChatMessage>& messages,
                                              bool add_generation_prompt,
                                              const std::string& bos_token,
                                              const std::string& eos_token) {
    if (template_str.empty()) {
        return render_preset(arch, messages, add_generation_prompt, bos_token);
    }

    auto chunks = lex_template(template_str);
    std::unordered_map<std::string, JVal> env;
    auto msg_list = std::make_shared<JList>();
    msg_list->reserve(messages.size());
    for (const auto& m : messages) {
        auto obj = std::make_shared<JMap>();
        (*obj)["role"] = JVal(m.role);
        (*obj)["content"] = JVal(m.content);
        msg_list->emplace_back(std::move(obj));
    }
    env["messages"] = JVal(std::move(msg_list));
    env["add_generation_prompt"] = JVal(add_generation_prompt);
    env["bos_token"] = JVal(bos_token);
    env["eos_token"] = JVal(eos_token);

    ChatRenderResult res;
    exec_chunks(chunks, 0, chunks.size(), env, res.prompt);
    res.stop_sequences = infer_stops_from_template(template_str);

    // Sanity check: modern HF Jinja2 templates (e.g. Qwen3/Qwen4/Mistral v15) often use
    // macros, `namespace(...)`, `is string`, or slice expressions unsupported by the minimal
    // evaluator above. If any non-empty message content was dropped, fall back cleanly to
    // the architecture's exact native preset (ChatML / Mistral Tekken / Gemma / Llama3).
    bool dropped_content = false;
    for (const auto& m : messages) {
        const std::string trimmed = trim_ws(m.content);
        if (!trimmed.empty() && res.prompt.find(trimmed) == std::string::npos) {
            dropped_content = true;
            break;
        }
    }
    if (dropped_content || res.prompt.empty()) {
        auto fallback = render_preset(arch, messages, add_generation_prompt, bos_token);
        if (fallback.stop_sequences.empty()) {
            fallback.stop_sequences = std::move(res.stop_sequences);
        }
        return fallback;
    }
    // Detect templates that prefill an open <think> or <think:opensource> tag at the end of the generation prompt.
    if (add_generation_prompt) {
        const auto last_open  = res.prompt.rfind("<think>");
        const auto last_close = res.prompt.rfind("</think>");
        if (last_open != std::string::npos &&
            (last_close == std::string::npos || last_close < last_open)) {
            res.starts_in_thinking = true;
        }
        const auto hy_open  = res.prompt.rfind("<think:opensource>");
        const auto hy_close = res.prompt.rfind("</think:opensource>");
        if (hy_open != std::string::npos &&
            (hy_close == std::string::npos || hy_close < hy_open)) {
            res.starts_in_thinking = true;
        }
    }
    return res;
}

} // namespace si
