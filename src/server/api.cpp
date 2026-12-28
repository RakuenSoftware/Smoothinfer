#include "server/api.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <functional>
#include <iomanip>
#include <sstream>
#include <string_view>
#include <vector>

#include "comm/transfer.h"
#include "core/json.h"
#include "core/timer.h"
#include "model/chat_template.h"
#include "runtime/grammar.h"

namespace si {

namespace {

std::string json_esc(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"':  out += "\\\""; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

int64_t unix_timestamp() noexcept {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

void send_json_error(HttpResponseWriter& res, int code, const std::string& type,
                     const std::string& msg) {
    std::ostringstream ss;
    ss << R"({"error":{"type":")" << json_esc(type) << R"(","message":")" << json_esc(msg)
       << R"("}})";
    res.send_response(code, "application/json", ss.str());
}

struct ExtractedMedia {
    std::vector<std::string> images;
    std::vector<std::string> audios;
    std::vector<std::vector<std::string>> videos;
};

std::string extract_content_text(const JsonValue& content, ExtractedMedia* out_media = nullptr) {
    if (content.is_string()) return content.as_string();
    if (content.is_array()) {
        std::string out;
        for (const auto& block : content.as_array()) {
            if (block.is_string()) {
                out += block.as_string();
            } else if (block.is_object()) {
                const auto* btype = block.find("type");
                const std::string bt = (btype && btype->is_string()) ? btype->as_string() : std::string{};
                if (bt == "tool_use") {
                    const std::string name = block.find("name") ? block.find("name")->as_string() : "";
                    const std::string inp = block.find("input") ? stringify_json(*block.find("input")) : "{}";
                    out += "<tool_call>{\"name\":\"" + json_esc(name) + "\",\"arguments\":" + inp + "}</tool_call>";
                } else if (bt == "tool_result") {
                    const auto* c = block.find("content");
                    out += "<tool_response>" + (c ? extract_content_text(*c, out_media) : "") + "</tool_response>";
                } else if (bt == "image_url" || bt == "image" || bt == "input_image") {
                    out += "<image>";
                    if (out_media) {
                        std::string url;
                        if (const auto* iu = block.find("image_url")) {
                            if (iu->is_string()) {
                                url = iu->as_string();
                            } else if (iu->is_object()) {
                                if (const auto* u = iu->find("url"); u && u->is_string()) url = u->as_string();
                            }
                        } else if (const auto* src = block.find("source"); src && src->is_object()) {
                            if (const auto* d = src->find("data"); d && d->is_string()) {
                                const auto* mt = src->find("media_type");
                                const std::string mime = (mt && mt->is_string()) ? mt->as_string() : "image/png";
                                url = "data:" + mime + ";base64," + d->as_string();
                            } else if (const auto* u = src->find("url"); u && u->is_string()) {
                                url = u->as_string();
                            }
                        } else if (const auto* u = block.find("url"); u && u->is_string()) {
                            url = u->as_string();
                        }
                        if (!url.empty()) out_media->images.push_back(std::move(url));
                    }
                } else if (bt == "input_audio" || bt == "audio_url" || bt == "audio") {
                    out += "<audio>";
                    if (out_media) {
                        std::string payload;
                        if (const auto* ia = block.find("input_audio"); ia && ia->is_object()) {
                            if (const auto* d = ia->find("data"); d && d->is_string()) payload = d->as_string();
                            else if (const auto* u = ia->find("url"); u && u->is_string()) payload = u->as_string();
                        } else if (const auto* au = block.find("audio_url")) {
                            if (au->is_string()) payload = au->as_string();
                            else if (au->is_object()) {
                                if (const auto* u = au->find("url"); u && u->is_string()) payload = u->as_string();
                                else if (const auto* d = au->find("data"); d && d->is_string()) payload = d->as_string();
                            }
                        } else if (const auto* src = block.find("source"); src && src->is_object()) {
                            if (const auto* d = src->find("data"); d && d->is_string()) payload = d->as_string();
                            else if (const auto* u = src->find("url"); u && u->is_string()) payload = u->as_string();
                        } else if (const auto* d = block.find("data"); d && d->is_string()) {
                            payload = d->as_string();
                        } else if (const auto* u = block.find("url"); u && u->is_string()) {
                            payload = u->as_string();
                        }
                        if (!payload.empty()) out_media->audios.push_back(std::move(payload));
                    }
                } else if (bt == "video_frames" || bt == "video_url" || bt == "video") {
                    out += "<video>";
                    if (out_media) {
                        std::vector<std::string> frames;
                        auto collect_frames = [&](const JsonValue* arr) {
                            if (!arr || !arr->is_array()) return;
                            for (const auto& f : arr->as_array()) {
                                if (f.is_string()) frames.push_back(f.as_string());
                                else if (f.is_object()) {
                                    if (const auto* u = f.find("url"); u && u->is_string()) frames.push_back(u->as_string());
                                    else if (const auto* d = f.find("data"); d && d->is_string()) frames.push_back(d->as_string());
                                }
                            }
                        };
                        collect_frames(block.find("video_frames"));
                        collect_frames(block.find("frames"));
                        if (frames.empty()) {
                            if (const auto* vu = block.find("video_url")) {
                                if (vu->is_string()) frames.push_back(vu->as_string());
                                else if (vu->is_array()) collect_frames(vu);
                                else if (vu->is_object()) {
                                    collect_frames(vu->find("frames"));
                                    if (frames.empty()) {
                                        if (const auto* u = vu->find("url"); u && u->is_string()) frames.push_back(u->as_string());
                                    }
                                }
                            }
                        }
                        if (!frames.empty()) out_media->videos.push_back(std::move(frames));
                    }
                } else if (const auto* t = block.find("text"); t && t->is_string()) {
                    out += t->as_string();
                } else if (const auto* c = block.find("content"); c && c->is_string()) {
                    out += c->as_string();
                }
            }
        }
        return out;
    }
    return "";
}

std::string build_tools_system_instruction(const JsonValue* tools_v, bool anthropic_format) {
    if (!tools_v || !tools_v->is_array() || tools_v->as_array().empty()) return "";

    std::ostringstream ss;
    ss << "\n\n# Tools\nYou may call one or more functions to assist with the user query.\n"
       << "Available functions (JSON):\n<tools>\n";
    for (const auto& item : tools_v->as_array()) {
        if (!item.is_object()) continue;
        if (anthropic_format) {
            const auto* name = item.find("name");
            if (!name || !name->is_string()) continue;
            ss << "{\"name\":\"" << json_esc(name->as_string()) << "\"";
            if (const auto* desc = item.find("description"); desc && desc->is_string()) {
                ss << ",\"description\":\"" << json_esc(desc->as_string()) << "\"";
            }
            if (const auto* schema = item.find("input_schema")) {
                ss << ",\"parameters\":" << stringify_json(*schema);
            }
            ss << "}\n";
        } else {
            const auto* fn = item.find("function");
            const JsonValue* src = (fn && fn->is_object()) ? fn : &item;
            const auto* name = src->find("name");
            if (!name || !name->is_string()) continue;
            ss << "{\"name\":\"" << json_esc(name->as_string()) << "\"";
            if (const auto* desc = src->find("description"); desc && desc->is_string()) {
                ss << ",\"description\":\"" << json_esc(desc->as_string()) << "\"";
            }
            if (const auto* params = src->find("parameters")) {
                ss << ",\"parameters\":" << stringify_json(*params);
            }
            ss << "}\n";
        }
    }
    ss << "</tools>\nFor each function call, emit a JSON object inside <tool_call></tool_call> XML tags:\n"
       << "<tool_call>{\"name\": \"<function-name>\", \"arguments\": {<args-json>}}</tool_call>";
    return ss.str();
}

std::string build_response_format_instruction(const JsonValue* rf_v, bool& want_json) {
    want_json = false;
    if (!rf_v || !rf_v->is_object()) return "";
    const auto* t = rf_v->find("type");
    if (!t || !t->is_string()) return "";
    if (t->as_string() == "json_object") {
        want_json = true;
        return "\n\nRespond ONLY with a valid JSON object without markdown code fences or commentary.";
    }
    if (t->as_string() == "json_schema") {
        want_json = true;
        std::ostringstream ss;
        ss << "\n\nRespond ONLY with a valid JSON object strictly conforming to this JSON Schema";
        if (const auto* js = rf_v->find("json_schema"); js && js->is_object()) {
            if (const auto* sch = js->find("schema")) {
                ss << ": " << stringify_json(*sch);
            }
        }
        ss << ".";
        return ss.str();
    }
    return "";
}

std::string strip_json_code_fence(std::string s) {
    auto trim_sv = [](std::string_view sv) -> std::string_view {
        while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
        while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
        return sv;
    };
    std::string_view sv = trim_sv(s);
    if (sv.starts_with("```")) {
        auto nl = sv.find('\n');
        if (nl != std::string_view::npos) {
            sv.remove_prefix(nl + 1);
            if (auto end = sv.rfind("```"); end != std::string_view::npos) {
                sv = trim_sv(sv.substr(0, end));
                return std::string(sv);
            }
        }
    }
    return s;
}

std::vector<ChatMessage> extract_chat_messages(const std::string& system_prompt,
                                               const JsonValue* messages_v,
                                               const std::string& extra_system,
                                               ExtractedMedia* out_media = nullptr) {
    std::vector<ChatMessage> msgs;
    std::string combined_sys = system_prompt;
    if (messages_v && messages_v->is_array()) {
        for (const auto& m : messages_v->as_array()) {
            if (!m.is_object()) continue;
            const auto* role_v = m.find("role");
            const auto* content_v = m.find("content");
            const std::string role = role_v ? role_v->as_string() : "user";
            std::string text = content_v ? extract_content_text(*content_v, out_media) : "";

            // Include assistant tool_calls from multi-turn OpenAI history
            if (const auto* tc_v = m.find("tool_calls"); tc_v && tc_v->is_array()) {
                for (const auto& tc : tc_v->as_array()) {
                    if (const auto* fn = tc.find("function"); fn && fn->is_object()) {
                        const std::string name = fn->find("name") ? fn->find("name")->as_string() : "";
                        const std::string args = fn->find("arguments") ? fn->find("arguments")->as_string() : "{}";
                        text += "<tool_call>{\"name\":\"" + json_esc(name) + "\",\"arguments\":" + args + "}</tool_call>";
                    }
                }
            }
            if (role == "system" && msgs.empty()) {
                if (!combined_sys.empty()) combined_sys += "\n";
                combined_sys += text;
            } else {
                msgs.push_back({role, std::move(text)});
            }
        }
    }
    if (!extra_system.empty()) {
        combined_sys += extra_system;
    }
    if (!combined_sys.empty()) {
        msgs.insert(msgs.begin(), ChatMessage{"system", std::move(combined_sys)});
    }
    return msgs;
}

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;  // Valid JSON object string
};

std::string extract_session_id(const HttpRequest& req, const JsonValue& j) {
    if (auto it = req.headers.find("x-aimee-session-id"); it != req.headers.end() && !it->second.empty()) {
        return it->second;
    }
    if (const auto* s = j.find("session_id"); s && s->is_string() && !s->as_string().empty()) {
        return s->as_string();
    }
    if (const auto* meta = j.find("metadata"); meta && meta->is_object()) {
        if (const auto* uid = meta->find("user_id"); uid && uid->is_string() && !uid->as_string().empty()) {
            return uid->as_string();
        }
    }
    return "";
}

std::vector<ToolGrammarSpec> extract_tool_specs(const JsonValue* tools_v, bool anthropic_format) {
    std::vector<ToolGrammarSpec> out;
    if (!tools_v || !tools_v->is_array()) return out;
    for (const auto& item : tools_v->as_array()) {
        if (!item.is_object()) continue;
        const JsonValue* src = &item;
        if (!anthropic_format) {
            if (const auto* fn = item.find("function"); fn && fn->is_object()) {
                src = fn;
            }
        }
        const auto* name = src->find("name");
        if (!name || !name->is_string() || name->as_string().empty()) continue;
        ToolGrammarSpec spec;
        spec.name = name->as_string();
        if (const auto* sch = src->find(anthropic_format ? "input_schema" : "parameters")) {
            spec.parameters_schema = *sch;
        }
        out.push_back(std::move(spec));
    }
    return out;
}

void parse_tool_choice(const JsonValue* tc_v, bool anthropic_format,
                       ToolChoiceMode& mode, std::string& forced_name) {
    mode = ToolChoiceMode::Auto;
    forced_name.clear();
    if (!tc_v) return;
    if (tc_v->is_string()) {
        const auto& s = tc_v->as_string();
        if (s == "none") mode = ToolChoiceMode::None;
        else if (s == "required" || s == "any") mode = ToolChoiceMode::Required;
        else mode = ToolChoiceMode::Auto;
        return;
    }
    if (tc_v->is_object()) {
        const auto* t = tc_v->find("type");
        const std::string tstr = (t && t->is_string()) ? t->as_string() : "";
        if (tstr == "none") {
            mode = ToolChoiceMode::None;
        } else if (tstr == "any" || tstr == "required") {
            mode = ToolChoiceMode::Required;
        } else if (tstr == "tool") {
            if (const auto* n = tc_v->find("name"); n && n->is_string() && !n->as_string().empty()) {
                mode = ToolChoiceMode::Forced;
                forced_name = n->as_string();
            }
        } else if (tstr == "function") {
            if (const auto* fn = tc_v->find("function"); fn && fn->is_object()) {
                if (const auto* n = fn->find("name"); n && n->is_string() && !n->as_string().empty()) {
                    mode = ToolChoiceMode::Forced;
                    forced_name = n->as_string();
                }
            } else if (!anthropic_format) {
                if (const auto* n = tc_v->find("name"); n && n->is_string() && !n->as_string().empty()) {
                    mode = ToolChoiceMode::Forced;
                    forced_name = n->as_string();
                }
            }
        }
    }
}

bool has_cache_control_marker(const JsonValue* v) {
    if (!v) return false;
    if (v->is_object()) {
        return v->find("cache_control") != nullptr;
    }
    if (v->is_array()) {
        for (const auto& blk : v->as_array()) {
            if (blk.is_object() && blk.find("cache_control") != nullptr) return true;
        }
    }
    return false;
}

std::string extract_query_param(std::string_view query, std::string_view key) {
    std::size_t pos = 0;
    while (pos < query.size()) {
        const auto amp = query.find('&', pos);
        const std::string_view pair = (amp == std::string_view::npos)
                                          ? query.substr(pos)
                                          : query.substr(pos, amp - pos);
        const auto eq = pair.find('=');
        if (eq != std::string_view::npos && pair.substr(0, eq) == key) {
            // Minimal percent-decoding for model IDs
            std::string_view raw = pair.substr(eq + 1);
            std::string out;
            out.reserve(raw.size());
            for (std::size_t i = 0; i < raw.size(); ++i) {
                if (raw[i] == '%' && i + 2 < raw.size()) {
                    auto hex_val = [](char c) -> int {
                        if (c >= '0' && c <= '9') return c - '0';
                        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                        return -1;
                    };
                    const int hi = hex_val(raw[i + 1]);
                    const int lo = hex_val(raw[i + 2]);
                    if (hi >= 0 && lo >= 0) {
                        out.push_back(static_cast<char>((hi << 4) | lo));
                        i += 2;
                        continue;
                    }
                } else if (raw[i] == '+') {
                    out.push_back(' ');
                    continue;
                }
                out.push_back(raw[i]);
            }
            return out;
        }
        if (amp == std::string_view::npos) break;
        pos = amp + 1;
    }
    return "";
}

std::string build_system_checkpoint_prefix(const ModelTemplateInfo& tmpl_info,
                                           const std::vector<ChatMessage>& msgs) {
    if (msgs.size() < 2 || msgs[0].role != "system") return "";
    std::vector<ChatMessage> sys_only = {msgs[0]};
    return ChatTemplateRenderer::render(
        tmpl_info.chat_template, tmpl_info.arch, sys_only, false,
        tmpl_info.bos_token, tmpl_info.eos_token).prompt;
}

void attach_telemetry_headers(HttpResponseWriter& res, const std::string& session_id,
                              const GenerationResult& out) {
    if (!session_id.empty()) {
        res.set_header("X-Smoothinfer-Session-Id", session_id);
    }
    res.set_header("X-Smoothinfer-Session-Slot", std::to_string(out.session_slot));
    res.set_header("X-Smoothinfer-Cached-Tokens", std::to_string(out.cached_prefix_tokens));
    {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.2f", out.ttft_ms);
        res.set_header("X-Smoothinfer-TTFT-Ms", buf);
    }
    if (out.decode_ms > 0.0 && out.completion_tokens > 0) {
        char buf[32];
        const double tps = static_cast<double>(out.completion_tokens) * 1000.0 / out.decode_ms;
        std::snprintf(buf, sizeof(buf), "%.2f", tps);
        res.set_header("X-Smoothinfer-Decode-TPS", buf);
    }
}

bool parse_tool_call_payload(std::string_view payload, const std::string& id, ParsedToolCall& out) {
    // Trim whitespace
    while (!payload.empty() && std::isspace(static_cast<unsigned char>(payload.front()))) payload.remove_prefix(1);
    while (!payload.empty() && std::isspace(static_cast<unsigned char>(payload.back()))) payload.remove_suffix(1);
    auto j_or = parse_json(payload);
    if (!j_or || !j_or->is_object()) return false;
    const auto* name_v = j_or->find("name");
    if (!name_v || !name_v->is_string() || name_v->as_string().empty()) return false;

    out.id = id;
    out.name = name_v->as_string();
    const JsonValue* args_v = j_or->find("arguments");
    if (!args_v) args_v = j_or->find("input");
    if (!args_v) args_v = j_or->find("parameters");

    if (!args_v) {
        out.arguments_json = "{}";
    } else if (args_v->is_string()) {
        // Validate if already JSON string, otherwise wrap
        auto nested = parse_json(args_v->as_string());
        out.arguments_json = nested ? stringify_json(*nested) : "{}";
    } else {
        out.arguments_json = stringify_json(*args_v);
    }
    return true;
}

// Incremental tag parser handling <think>...</think>, [THINK]...[/THINK],
// Gemma 4 <|channel>thought...<channel|>, Inkling 2 <|content_thought|>...<|content_text|>,
// Muse Glimmer (to=self<|message|>...<|eom|>, to=user<|message|>),
// OpenAI Harmony (<|channel|>analysis<|message|>...<|end|>, <|channel|>final<|message|>),
// <tool_call>...</tool_call>, and Mistral [TOOL_CALLS][...] cleanly even when tags
// are split across arbitrary streaming token boundaries.
class StreamTagParser {
public:
    enum class Mode {
        Text,
        ThinkingXml,
        ThinkingMistral,
        ThinkingGemma4,
        ThinkingInkling,
        ThinkingMuse,
        ThinkingHarmony,
        ThinkingHy4,
        ToolCallXml,
        ToolCallMistral
    };

    struct Callbacks {
        std::function<bool(std::string_view)> on_text;
        std::function<bool(std::string_view)> on_thinking;
        std::function<bool(const ParsedToolCall&)> on_tool_call;
    };

    StreamTagParser(std::string id_prefix, Callbacks cb, bool starts_in_thinking = false)
        : id_prefix_(std::move(id_prefix)),
          cb_(std::move(cb)),
          mode_(starts_in_thinking ? Mode::ThinkingXml : Mode::Text) {}

    bool feed(std::string_view chunk) {
        buf_.append(chunk);
        return process(false);
    }

    bool finish() {
        return process(true);
    }

private:
    static std::size_t partial_tag_suffix_len(std::string_view s,
                                              std::initializer_list<std::string_view> tags) {
        std::size_t max_keep = 0;
        for (std::string_view tag : tags) {
            const std::size_t max_len = std::min(s.size(), tag.size() - 1);
            for (std::size_t len = max_len; len > max_keep; --len) {
                if (s.compare(s.size() - len, len, tag.data(), len) == 0) {
                    max_keep = len;
                    break;
                }
            }
        }
        return max_keep;
    }

    bool emit_text(std::string_view s) {
        if (s.empty()) return true;
        at_turn_start_ = false;
        return !cb_.on_text || cb_.on_text(s);
    }
    bool emit_thinking(std::string_view s) {
        return s.empty() || !cb_.on_thinking || cb_.on_thinking(s);
    }

    bool emit_mistral_tool_array(std::string_view json_arr) {
        auto parsed = parse_json(json_arr);
        if (!parsed) return false;
        if (parsed->is_array()) {
            bool any = false;
            for (const auto& elem : parsed->as_array()) {
                ParsedToolCall tc;
                const std::string tcid = id_prefix_ + "_" + std::to_string(++tool_seq_);
                if (parse_tool_call_payload(stringify_json(elem), tcid, tc)) {
                    any = true;
                    if (cb_.on_tool_call && !cb_.on_tool_call(tc)) return false;
                }
            }
            return any;
        }
        if (parsed->is_object()) {
            ParsedToolCall tc;
            const std::string tcid = id_prefix_ + "_" + std::to_string(++tool_seq_);
            if (parse_tool_call_payload(json_arr, tcid, tc)) {
                return !cb_.on_tool_call || cb_.on_tool_call(tc);
            }
        }
        return false;
    }

    bool process(bool eof) {
        static constexpr std::string_view kThinkOpen       = "<think>";
        static constexpr std::string_view kThinkClose      = "</think>";
        static constexpr std::string_view kHyThinkOpen     = "<think:opensource>";
        static constexpr std::string_view kHyThinkClose    = "</think:opensource>";
        static constexpr std::string_view kMThinkOpen      = "[THINK]";
        static constexpr std::string_view kMThinkClose     = "[/THINK]";
        static constexpr std::string_view kG4ThinkOpen     = "<|channel>thought";
        static constexpr std::string_view kG4ThinkClose    = "<channel|>";
        static constexpr std::string_view kInkThinkOpen    = "<|content_thought|>";
        static constexpr std::string_view kInkThinkClose   = "<|content_text|>";
        static constexpr std::string_view kMuseSelfFull    = "<|start|>assistant to=self<|message|>";
        static constexpr std::string_view kMuseSelfBare    = "to=self<|message|>";
        static constexpr std::string_view kMuseUserFull    = "<|start|>assistant to=user<|message|>";
        static constexpr std::string_view kMuseUserBare    = "to=user<|message|>";
        static constexpr std::string_view kMuseCommFull    = "<|start|>assistant to=commentary<|message|>";
        static constexpr std::string_view kMuseCommBare    = "to=commentary<|message|>";
        static constexpr std::string_view kMuseEom         = "<|eom|>";
        static constexpr std::string_view kMuseEot         = "<|eot|>";
        static constexpr std::string_view kHarmThinkFull   = "<|start|>assistant<|channel|>analysis<|message|>";
        static constexpr std::string_view kHarmThinkBare   = "<|channel|>analysis<|message|>";
        static constexpr std::string_view kHarmFinalFull   = "<|start|>assistant<|channel|>final<|message|>";
        static constexpr std::string_view kHarmFinalBare   = "<|channel|>final<|message|>";
        static constexpr std::string_view kHarmEnd         = "<|end|>";
        static constexpr std::string_view kToolOpen        = "<tool_call>";
        static constexpr std::string_view kToolClose       = "</tool_call>";
        static constexpr std::string_view kMToolOpen       = "[TOOL_CALLS]";

        auto all_ws = [](std::string_view sv) {
            for (char c : sv) {
                if (c != ' ' && c != '\t' && c != '\r' && c != '\n') return false;
            }
            return true;
        };

        while (!buf_.empty()) {
            if (mode_ == Mode::Text) {
                // At turn start (e.g. immediately after <|start|>assistant or <|eom|>), Muse Glimmer emits
                // leading space + `to=self<|message|>` or `to=user<|message|>`. Hold leading whitespace
                // until we see whether it precedes a recipient envelope so we never emit a stray space.
                if (at_turn_start_ && !eof) {
                    std::size_t ws = 0;
                    while (ws < buf_.size() && (buf_[ws] == ' ' || buf_[ws] == '\t')) ++ws;
                    if (ws == buf_.size()) break;
                    if (ws > 0) {
                        const std::string_view rest = std::string_view(buf_).substr(ws);
                        auto could_be_prefix = [](std::string_view r, std::string_view tag) {
                            return r.size() < tag.size() && tag.compare(0, r.size(), r) == 0;
                        };
                        if (could_be_prefix(rest, kMuseSelfBare) ||
                            could_be_prefix(rest, kMuseUserBare) ||
                            could_be_prefix(rest, kMuseCommBare)) {
                            break;
                        }
                    }
                }

                const std::size_t p_think      = buf_.find(kThinkOpen);
                const std::size_t p_hy_think   = buf_.find(kHyThinkOpen);
                const std::size_t p_mthink     = buf_.find(kMThinkOpen);
                const std::size_t p_g4think    = buf_.find(kG4ThinkOpen);
                const std::size_t p_inkthink   = buf_.find(kInkThinkOpen);
                const std::size_t p_muse_sf    = buf_.find(kMuseSelfFull);
                const std::size_t p_muse_sb    = at_turn_start_ ? buf_.find(kMuseSelfBare) : std::string::npos;
                const std::size_t p_muse_uf    = buf_.find(kMuseUserFull);
                const std::size_t p_muse_ub    = at_turn_start_ ? buf_.find(kMuseUserBare) : std::string::npos;
                const std::size_t p_muse_cf    = buf_.find(kMuseCommFull);
                const std::size_t p_muse_cb    = at_turn_start_ ? buf_.find(kMuseCommBare) : std::string::npos;
                const std::size_t p_muse_eom   = buf_.find(kMuseEom);
                const std::size_t p_harm_tf    = buf_.find(kHarmThinkFull);
                const std::size_t p_harm_tb    = buf_.find(kHarmThinkBare);
                const std::size_t p_harm_ff    = buf_.find(kHarmFinalFull);
                const std::size_t p_harm_fb    = buf_.find(kHarmFinalBare);
                const std::size_t p_tool       = buf_.find(kToolOpen);
                const std::size_t p_mtool      = buf_.find(kMToolOpen);
                const std::size_t next = std::min({
                    p_think, p_hy_think, p_mthink, p_g4think, p_inkthink,
                    p_muse_sf, p_muse_sb, p_muse_uf, p_muse_ub, p_muse_cf, p_muse_cb, p_muse_eom,
                    p_harm_tf, p_harm_tb, p_harm_ff, p_harm_fb,
                    p_tool, p_mtool
                });
                if (next != std::string::npos) {
                    const bool is_bare_muse = (next == p_muse_sb || next == p_muse_ub || next == p_muse_cb);
                    if (next > 0 && !(at_turn_start_ && is_bare_muse && all_ws(std::string_view(buf_).substr(0, next)))) {
                        if (!emit_text(std::string_view(buf_).substr(0, next))) return false;
                    }
                    if (next == p_think) {
                        buf_.erase(0, next + kThinkOpen.size());
                        mode_ = Mode::ThinkingXml;
                    } else if (next == p_hy_think) {
                        buf_.erase(0, next + kHyThinkOpen.size());
                        mode_ = Mode::ThinkingHy4;
                    } else if (next == p_mthink) {
                        buf_.erase(0, next + kMThinkOpen.size());
                        mode_ = Mode::ThinkingMistral;
                    } else if (next == p_g4think) {
                        buf_.erase(0, next + kG4ThinkOpen.size());
                        eat_g4_nl_ = true;
                        mode_ = Mode::ThinkingGemma4;
                    } else if (next == p_inkthink) {
                        buf_.erase(0, next + kInkThinkOpen.size());
                        mode_ = Mode::ThinkingInkling;
                    } else if (next == p_muse_sf) {
                        buf_.erase(0, next + kMuseSelfFull.size());
                        at_turn_start_ = false;
                        mode_ = Mode::ThinkingMuse;
                    } else if (next == p_muse_sb) {
                        buf_.erase(0, next + kMuseSelfBare.size());
                        at_turn_start_ = false;
                        mode_ = Mode::ThinkingMuse;
                    } else if (next == p_muse_uf) {
                        buf_.erase(0, next + kMuseUserFull.size());
                        at_turn_start_ = false;
                    } else if (next == p_muse_ub) {
                        buf_.erase(0, next + kMuseUserBare.size());
                        at_turn_start_ = false;
                    } else if (next == p_muse_cf) {
                        buf_.erase(0, next + kMuseCommFull.size());
                        at_turn_start_ = false;
                    } else if (next == p_muse_cb) {
                        buf_.erase(0, next + kMuseCommBare.size());
                        at_turn_start_ = false;
                    } else if (next == p_muse_eom) {
                        buf_.erase(0, next + kMuseEom.size());
                        at_turn_start_ = true;
                    } else if (next == p_harm_tf) {
                        buf_.erase(0, next + kHarmThinkFull.size());
                        at_turn_start_ = false;
                        mode_ = Mode::ThinkingHarmony;
                    } else if (next == p_harm_tb) {
                        buf_.erase(0, next + kHarmThinkBare.size());
                        at_turn_start_ = false;
                        mode_ = Mode::ThinkingHarmony;
                    } else if (next == p_harm_ff) {
                        buf_.erase(0, next + kHarmFinalFull.size());
                        at_turn_start_ = false;
                    } else if (next == p_harm_fb) {
                        buf_.erase(0, next + kHarmFinalBare.size());
                        at_turn_start_ = false;
                    } else if (next == p_tool) {
                        buf_.erase(0, next + kToolOpen.size());
                        tool_buf_.clear();
                        mode_ = Mode::ToolCallXml;
                    } else {
                        buf_.erase(0, next + kMToolOpen.size());
                        tool_buf_.clear();
                        mistral_depth_ = 0;
                        mistral_in_str_ = false;
                        mistral_esc_ = false;
                        mistral_started_ = false;
                        mode_ = Mode::ToolCallMistral;
                    }
                    continue;
                }
                std::size_t keep = 0;
                if (!eof) {
                    keep = partial_tag_suffix_len(
                        buf_, {kThinkOpen, kHyThinkOpen, kMThinkOpen, kG4ThinkOpen, kInkThinkOpen,
                               kMuseSelfFull, kMuseUserFull, kMuseCommFull, kMuseEom,
                               kHarmThinkFull, kHarmThinkBare, kHarmFinalFull, kHarmFinalBare,
                               kToolOpen, kMToolOpen});
                    if (at_turn_start_) {
                        keep = std::max(keep, partial_tag_suffix_len(
                            buf_, {kMuseSelfBare, kMuseUserBare, kMuseCommBare}));
                    }
                }
                const std::size_t flush_len = buf_.size() - keep;
                if (flush_len > 0) {
                    if (!emit_text(std::string_view(buf_).substr(0, flush_len))) return false;
                    buf_.erase(0, flush_len);
                }
                break;
            }

            if (mode_ == Mode::ThinkingGemma4 && eat_g4_nl_) {
                if (buf_[0] == '\n') buf_.erase(0, 1);
                eat_g4_nl_ = false;
                if (buf_.empty()) break;
            }

            if (mode_ == Mode::ThinkingXml || mode_ == Mode::ThinkingHy4 ||
                mode_ == Mode::ThinkingMistral ||
                mode_ == Mode::ThinkingGemma4 || mode_ == Mode::ThinkingInkling ||
                mode_ == Mode::ThinkingMuse || mode_ == Mode::ThinkingHarmony) {
                if (mode_ == Mode::ThinkingMuse) {
                    const std::size_t p_eom = buf_.find(kMuseEom);
                    const std::size_t p_eot = buf_.find(kMuseEot);
                    const std::size_t p_end = std::min(p_eom, p_eot);
                    if (p_end != std::string::npos) {
                        if (p_end > 0 && !emit_thinking(std::string_view(buf_).substr(0, p_end))) return false;
                        const std::size_t clen = (p_end == p_eom) ? kMuseEom.size() : kMuseEot.size();
                        buf_.erase(0, p_end + clen);
                        mode_ = Mode::Text;
                        at_turn_start_ = true;
                        continue;
                    }
                    const std::size_t keep = eof ? 0 : partial_tag_suffix_len(buf_, {kMuseEom, kMuseEot});
                    const std::size_t flush_len = buf_.size() - keep;
                    if (flush_len > 0) {
                        if (!emit_thinking(std::string_view(buf_).substr(0, flush_len))) return false;
                        buf_.erase(0, flush_len);
                    }
                    break;
                }
                if (mode_ == Mode::ThinkingXml) {
                    // Accept both </think> and </think:opensource> when started in thinking mode.
                    const std::size_t p_std = buf_.find(kThinkClose);
                    const std::size_t p_hy  = buf_.find(kHyThinkClose);
                    const std::size_t p_end = std::min(p_std, p_hy);
                    if (p_end != std::string::npos) {
                        if (p_end > 0 && !emit_thinking(std::string_view(buf_).substr(0, p_end))) return false;
                        const std::size_t clen = (p_end == p_std) ? kThinkClose.size() : kHyThinkClose.size();
                        buf_.erase(0, p_end + clen);
                        mode_ = Mode::Text;
                        continue;
                    }
                    const std::size_t keep = eof ? 0 : partial_tag_suffix_len(buf_, {kThinkClose, kHyThinkClose});
                    const std::size_t flush_len = buf_.size() - keep;
                    if (flush_len > 0) {
                        if (!emit_thinking(std::string_view(buf_).substr(0, flush_len))) return false;
                        buf_.erase(0, flush_len);
                    }
                    break;
                }
                const std::string_view close_tag =
                    (mode_ == Mode::ThinkingHy4)     ? kHyThinkClose :
                    (mode_ == Mode::ThinkingMistral) ? kMThinkClose :
                    (mode_ == Mode::ThinkingGemma4)  ? kG4ThinkClose :
                    (mode_ == Mode::ThinkingInkling) ? kInkThinkClose : kHarmEnd;
                const std::size_t p_end = buf_.find(close_tag);
                if (p_end != std::string::npos) {
                    if (p_end > 0 && !emit_thinking(std::string_view(buf_).substr(0, p_end))) return false;
                    buf_.erase(0, p_end + close_tag.size());
                    if (mode_ == Mode::ThinkingHarmony) at_turn_start_ = true;
                    mode_ = Mode::Text;
                    continue;
                }
                const std::size_t keep = eof ? 0 : partial_tag_suffix_len(buf_, {close_tag});
                const std::size_t flush_len = buf_.size() - keep;
                if (flush_len > 0) {
                    if (!emit_thinking(std::string_view(buf_).substr(0, flush_len))) return false;
                    buf_.erase(0, flush_len);
                }
                break;
            }


            if (mode_ == Mode::ToolCallXml) {
                const std::size_t p_end = buf_.find(kToolClose);
                if (p_end != std::string::npos) {
                    tool_buf_.append(buf_, 0, p_end);
                    buf_.erase(0, p_end + kToolClose.size());
                    ParsedToolCall tc;
                    const std::string tcid = id_prefix_ + "_" + std::to_string(++tool_seq_);
                    if (parse_tool_call_payload(tool_buf_, tcid, tc)) {
                        if (cb_.on_tool_call && !cb_.on_tool_call(tc)) return false;
                    } else {
                        if (!emit_text("<tool_call>" + tool_buf_ + "</tool_call>")) return false;
                    }
                    tool_buf_.clear();
                    mode_ = Mode::Text;
                    continue;
                }
                if (eof) {
                    tool_buf_.append(buf_);
                    buf_.clear();
                    if (!emit_text("<tool_call>" + tool_buf_)) return false;
                    tool_buf_.clear();
                    mode_ = Mode::Text;
                    break;
                }
                const std::size_t keep = partial_tag_suffix_len(buf_, {kToolClose});
                const std::size_t take_len = buf_.size() - keep;
                if (take_len > 0) {
                    tool_buf_.append(buf_, 0, take_len);
                    buf_.erase(0, take_len);
                }
                break;
            }

            if (mode_ == Mode::ToolCallMistral) {
                // Consume balanced JSON array/object following [TOOL_CALLS]
                std::size_t consumed = 0;
                bool done = false;
                for (; consumed < buf_.size(); ++consumed) {
                    const char c = buf_[consumed];
                    tool_buf_.push_back(c);
                    if (!mistral_started_) {
                        if (std::isspace(static_cast<unsigned char>(c))) continue;
                        if (c == '[' || c == '{') {
                            mistral_started_ = true;
                            mistral_depth_ = 1;
                            continue;
                        }
                        // Not JSON; bail back to text.
                        done = true;
                        ++consumed;
                        break;
                    }
                    if (mistral_in_str_) {
                        if (mistral_esc_) {
                            mistral_esc_ = false;
                        } else if (c == '\\') {
                            mistral_esc_ = true;
                        } else if (c == '"') {
                            mistral_in_str_ = false;
                        }
                    } else {
                        if (c == '"') {
                            mistral_in_str_ = true;
                        } else if (c == '[' || c == '{') {
                            ++mistral_depth_;
                        } else if (c == ']' || c == '}') {
                            if (--mistral_depth_ == 0) {
                                done = true;
                                ++consumed;
                                break;
                            }
                        }
                    }
                }
                buf_.erase(0, consumed);
                if (done || eof) {
                    if (!emit_mistral_tool_array(tool_buf_)) {
                        if (!emit_text("[TOOL_CALLS]" + tool_buf_)) return false;
                    }
                    tool_buf_.clear();
                    mode_ = Mode::Text;
                    if (!done) break;
                    continue;
                }
                break;
            }
        }
        return true;
    }

    std::string id_prefix_;
    Callbacks cb_;
    Mode mode_ = Mode::Text;
    bool at_turn_start_ = true;
    std::string buf_;
    std::string tool_buf_;
    uint32_t tool_seq_ = 0;
    int mistral_depth_ = 0;
    bool mistral_in_str_ = false;
    bool mistral_esc_ = false;
    bool mistral_started_ = false;
    bool eat_g4_nl_ = false;
};

struct StructuredOutput {
    std::string text;
    std::string thinking;
    std::vector<ParsedToolCall> tool_calls;
};

StructuredOutput parse_structured_output(const std::string& raw, const std::string& id_prefix,
                                         bool starts_in_thinking = false) {
    StructuredOutput out;
    StreamTagParser parser(id_prefix, {
        .on_text = [&](std::string_view s) { out.text.append(s); return true; },
        .on_thinking = [&](std::string_view s) { out.thinking.append(s); return true; },
        .on_tool_call = [&](const ParsedToolCall& tc) { out.tool_calls.push_back(tc); return true; },
    }, starts_in_thinking);
    parser.feed(raw);
    parser.finish();
    return out;
}

std::vector<std::string> parse_stop_list(const JsonValue* stop_v) {
    std::vector<std::string> out;
    if (!stop_v) return out;
    if (stop_v->is_string()) {
        out.push_back(stop_v->as_string());
    } else if (stop_v->is_array()) {
        for (const auto& item : stop_v->as_array()) {
            if (item.is_string()) out.push_back(item.as_string());
        }
    }
    return out;
}

std::string openai_finish_reason(const std::string& r, bool has_tool_calls) {
    if (has_tool_calls) return "tool_calls";
    if (r == "length") return "length";
    return "stop";
}

std::string anthropic_stop_reason(const std::string& r, bool has_tool_calls) {
    if (has_tool_calls) return "tool_use";
    if (r == "length") return "max_tokens";
    if (r == "stop_sequence") return "stop_sequence";
    return "end_turn";
}

} // namespace

ApiRouter::ApiRouter(const DeviceRegistry& registry, FleetScheduler& scheduler)
    : registry_(registry), scheduler_(scheduler) {}

std::string ApiRouter::next_request_id(const char* prefix) {
    return std::string(prefix) + "-" + std::to_string(req_seq_.fetch_add(1, std::memory_order_relaxed));
}

void ApiRouter::handle(const HttpRequest& req, HttpResponseWriter& res) {
    if (req.method == "GET" && req.path == "/health") {
        handle_health(res);
    } else if (req.method == "GET" && req.path == "/v1/devices") {
        handle_devices(res);
    } else if (req.method == "GET" && req.path == "/v1/models") {
        handle_models(res);
    } else if (req.method == "GET" && req.path == "/metrics") {
        handle_metrics(res);
    } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
        handle_chat_completions(req, res);
    } else if (req.method == "POST" && req.path == "/v1/completions") {
        handle_completions(req, res);
    } else if (req.method == "POST" && req.path == "/v1/embeddings") {
        handle_embeddings(req, res);
    } else if (req.method == "POST" && (req.path == "/v1/rerank" || req.path == "/rerank")) {
        handle_rerank(req, res);
    } else if (req.method == "POST" && req.path == "/v1/messages") {
        handle_anthropic_messages(req, res);
    } else if (req.method == "GET" && req.path == "/v1/native/banks") {
        handle_native_banks_list(req, res);
    } else if (req.method == "POST" && req.path == "/v1/native/banks") {
        handle_native_banks_prepare(req, res);
    } else if (req.method == "POST" && req.path == "/v1/native/banks/delete") {
        handle_native_banks_delete(req, res);
    } else if (req.method == "POST" && req.path == "/tokenize") {
        handle_tokenize(req, res);
    } else {
        send_json_error(res, 404, "not_found_error", "Unknown endpoint: " + req.method + " " + req.path);
    }
}

void ApiRouter::handle_health(HttpResponseWriter& res) {
    const auto models = scheduler_.list_models();
    std::ostringstream ss;
    ss << R"({"status":"ok","version":")" << SI_VERSION_STRING
       << R"(","devices":)" << registry_.devices().size()
       << R"(,"models_loaded":)" << models.size() << "}";
    res.send_response(200, "application/json", ss.str());
}

void ApiRouter::handle_devices(HttpResponseWriter& res) {
    const auto& devs = registry_.devices();
    std::ostringstream ss;
    ss << R"({"version":")" << SI_VERSION_STRING << R"(","devices":[)";
    for (std::size_t i = 0; i < devs.size(); ++i) {
        const auto& d = devs[i]->info();
        if (i > 0) ss << ",";
        ss << R"({"id":")" << json_esc(d.id)
           << R"(","backend":")" << json_esc(d.backend_name)
           << R"(","kind":")" << device_kind_name(d.kind)
           << R"(","name":")" << json_esc(d.name)
           << R"(","arch":")" << json_esc(d.arch)
           << R"(","mem_total_bytes":)" << d.mem_total_bytes
           << R"(,"unified_memory":)" << (d.unified_memory ? "true" : "false")
           << R"(,"supports_dmabuf":)" << (d.supports_dmabuf ? "true" : "false")
           << R"(,"coherent_host_group_id":)" << d.coherent_host_group_id
           << R"(,"bw_read_gbps":)" << std::fixed << std::setprecision(2) << d.bw_read_gbps
           << R"(,"tflops_f32":)" << std::fixed << std::setprecision(3) << d.tflops_f32
           << R"(,"tflops_int8":)" << std::fixed << std::setprecision(2) << d.tflops_int8
           << "}";
    }
    ss << R"(],"interconnect":[)";
    bool first = true;
    for (std::size_t i = 0; i < devs.size(); ++i) {
        for (std::size_t j = i + 1; j < devs.size(); ++j) {
            if (!first) ss << ",";
            first = false;
            const auto path = TransferEngine::select_path(*devs[i], *devs[j]);
            ss << R"({"src":")" << json_esc(devs[i]->info().id)
               << R"(","dst":")" << json_esc(devs[j]->info().id)
               << R"(","path":")" << transfer_path_name(path) << R"("})";
        }
    }
    ss << "]}";
    res.send_response(200, "application/json", ss.str());
}

void ApiRouter::handle_models(HttpResponseWriter& res) {
    const auto models = scheduler_.list_models();
    const int64_t now = unix_timestamp();
    std::ostringstream ss;
    ss << R"({"object":"list","data":[)";
    for (std::size_t i = 0; i < models.size(); ++i) {
        const auto& m = models[i];
        if (i > 0) ss << ",";
        ss << R"({"id":")" << json_esc(m.id)
           << R"(","object":"model","created":)" << now
           << R"(,"owned_by":"smoothinfer","role":")" << json_esc(m.role)
           << R"(","arch":")" << json_esc(m.arch)
           << R"(","max_model_len":)" << m.max_seq_len
           << R"(,"layers":)" << m.num_layers
           << R"(,"is_moe":)" << (m.is_moe ? "true" : "false")
           << R"(,"vision":)" << (m.has_vision ? "true" : "false")
           << R"(,"audio":)" << (m.has_audio ? "true" : "false")
           << R"(,"speculative":)" << (m.has_speculative_draft ? "true" : "false")
           << R"(,"cross_device_cuts":)" << m.cross_device_cuts
           << R"(,"devices":[)";
        for (std::size_t d = 0; d < m.devices.size(); ++d) {
            if (d > 0) ss << ",";
            ss << "\"" << json_esc(m.devices[d]) << "\"";
        }
        ss << "]}";
    }
    ss << "]}";
    res.send_response(200, "application/json", ss.str());
}

void ApiRouter::handle_metrics(HttpResponseWriter& res) {
    const auto m = scheduler_.metrics();
    std::ostringstream ss;
    ss << "# HELP smoothinfer_requests_total Total inference requests processed\n"
       << "# TYPE smoothinfer_requests_total counter\n"
       << "smoothinfer_requests_total " << m.requests_total << "\n"
       << "# HELP smoothinfer_requests_active Active in-flight requests\n"
       << "# TYPE smoothinfer_requests_active gauge\n"
       << "smoothinfer_requests_active " << m.requests_active << "\n"
       << "# HELP smoothinfer_prompt_tokens_total Total prompt tokens processed\n"
       << "# TYPE smoothinfer_prompt_tokens_total counter\n"
       << "smoothinfer_prompt_tokens_total " << m.prompt_tokens_total << "\n"
       << "# HELP smoothinfer_tokens_generated_total Total tokens generated\n"
       << "# TYPE smoothinfer_tokens_generated_total counter\n"
       << "smoothinfer_tokens_generated_total " << m.generated_tokens_total << "\n"
       << "# HELP smoothinfer_prefix_cache_hits_total Prefix cache hits\n"
       << "# TYPE smoothinfer_prefix_cache_hits_total counter\n"
       << "smoothinfer_prefix_cache_hits_total " << m.prefix_cache_hits << "\n"
       << "# HELP smoothinfer_prefix_cache_tokens_saved_total Prompt tokens saved by prefix cache\n"
       << "# TYPE smoothinfer_prefix_cache_tokens_saved_total counter\n"
       << "smoothinfer_prefix_cache_tokens_saved_total " << m.prefix_cache_tokens_saved << "\n"
       << "# HELP smoothinfer_cross_device_transfers_total Heterogeneous cross-device transfers\n"
       << "# TYPE smoothinfer_cross_device_transfers_total counter\n"
       << "smoothinfer_cross_device_transfers_total " << m.cross_device_transfers << "\n"
       << "# HELP smoothinfer_cross_device_bytes_total Bytes transferred across devices\n"
       << "# TYPE smoothinfer_cross_device_bytes_total counter\n"
       << "smoothinfer_cross_device_bytes_total " << m.cross_device_bytes << "\n"
       << "# HELP smoothinfer_ttft_ms_sum Sum of time-to-first-token latencies in milliseconds\n"
       << "# TYPE smoothinfer_ttft_ms_sum counter\n"
       << "smoothinfer_ttft_ms_sum " << std::fixed << std::setprecision(3) << m.ttft_ms_sum << "\n"
       << "smoothinfer_ttft_ms_count " << m.ttft_ms_count << "\n";

    for (const Device* dev : registry_.devices()) {
        const auto& d = dev->info();
        ss << "smoothinfer_device_memory_total_bytes{device=\"" << d.id
           << "\",arch=\"" << d.arch << "\",kind=\"" << device_kind_name(d.kind) << "\"} "
           << d.mem_total_bytes << "\n"
           << "smoothinfer_device_bw_gbps{device=\"" << d.id << "\"} "
           << std::fixed << std::setprecision(2) << d.bw_read_gbps << "\n";
    }
    res.send_response(200, "text/plain; version=0.0.4", ss.str());
}

namespace {

void parse_sampler_params(const JsonValue& j, SamplerConfig& sc) {
    if (const auto* t = j.find("temperature"); t && t->is_number()) {
        sc.temperature = static_cast<float>(t->as_double(0.0));
    }
    if (const auto* tp = j.find("top_p"); tp && tp->is_number()) {
        sc.top_p = static_cast<float>(tp->as_double(0.95));
    }
    if (const auto* tk = j.find("top_k"); tk && tk->is_number()) {
        const int64_t k = tk->as_int(40);
        sc.top_k = k > 0 ? static_cast<uint32_t>(k) : 0u;
    }
    if (const auto* mp = j.find("min_p"); mp && mp->is_number()) {
        sc.min_p = static_cast<float>(mp->as_double(0.05));
    }
    if (const auto* sd = j.find("seed"); sd && sd->is_number()) {
        sc.seed = static_cast<uint64_t>(sd->as_int(42));
    }
    if (const auto* rp = j.find("repetition_penalty"); rp && rp->is_number()) {
        sc.repetition_penalty = static_cast<float>(rp->as_double(1.0));
    } else if (const auto* rp2 = j.find("repeat_penalty"); rp2 && rp2->is_number()) {
        sc.repetition_penalty = static_cast<float>(rp2->as_double(1.0));
    }
    if (const auto* fp = j.find("frequency_penalty"); fp && fp->is_number()) {
        sc.frequency_penalty = static_cast<float>(fp->as_double(0.0));
    }
    if (const auto* pp = j.find("presence_penalty"); pp && pp->is_number()) {
        sc.presence_penalty = static_cast<float>(pp->as_double(0.0));
    }
}

} // namespace

void ApiRouter::handle_chat_completions(const HttpRequest& req, HttpResponseWriter& res) {
    auto json_or = parse_json(req.body);
    if (!json_or || !json_or->is_object()) {
        send_json_error(res, 400, "invalid_request_error", "Invalid JSON body");
        return;
    }
    const JsonValue& j = *json_or;

    GenerationRequest greq;
    if (const auto* m = j.find("model"); m && m->is_string()) greq.model_id = m->as_string();
    greq.session_id = extract_session_id(req, j);

    // Resolve true 3-slot Aimee Native banks:
    //   Slot 0 (persona) -> Slot 1 (native tools via parent_bank_id) -> Slot 2 (memory bank or ephemeral out-of-prompt memory)
    std::string slot0_bank_id;
    std::string slot1_bank_id;
    std::string slot2_bank_id;
    std::string slot2_memory_text;
    if (const auto* ns = j.find("native_slots"); ns && ns->is_object()) {
        if (const auto* v = ns->find("slot0_bank_id"); v && v->is_string()) slot0_bank_id = v->as_string();
        if (const auto* v = ns->find("slot1_bank_id"); v && v->is_string()) slot1_bank_id = v->as_string();
        if (const auto* v = ns->find("slot2_bank_id"); v && v->is_string()) slot2_bank_id = v->as_string();
        if (const auto* v = ns->find("slot2_memory"); v && v->is_string()) slot2_memory_text = v->as_string();
    }
    if (!slot2_bank_id.empty()) {
        greq.native_bank_id = slot2_bank_id;
    } else if (!slot1_bank_id.empty()) {
        greq.native_bank_id = slot1_bank_id;
    } else if (!slot0_bank_id.empty()) {
        greq.native_bank_id = slot0_bank_id;
    } else if (const auto* nb = j.find("native_bank_id"); nb && nb->is_string()) {
        greq.native_bank_id = nb->as_string();
    }
    if (const auto* mt = j.find("max_tokens"); mt && mt->is_number()) {
        greq.max_tokens = static_cast<uint32_t>(mt->as_int(128));
    } else if (const auto* mct = j.find("max_completion_tokens"); mct && mct->is_number()) {
        greq.max_tokens = static_cast<uint32_t>(mct->as_int(128));
    }
    parse_sampler_params(j, greq.sampler);
    greq.stop_sequences = parse_stop_list(j.find("stop"));

    bool want_json = false;
    const auto* tools_v = j.find("tools");
    const auto* rf_v = j.find("response_format");
    ToolChoiceMode tc_mode = ToolChoiceMode::Auto;
    std::string forced_tool;
    parse_tool_choice(j.find("tool_choice"), false, tc_mode, forced_tool);

    std::string extra_sys;
    if (tc_mode != ToolChoiceMode::None) {
        extra_sys = build_tools_system_instruction(tools_v, false);
    }
    extra_sys += build_response_format_instruction(rf_v, want_json);

    const auto tmpl_info = scheduler_.model_template_info(greq.model_id);
    ExtractedMedia media;
    const auto chat_msgs = extract_chat_messages("", j.find("messages"), extra_sys, &media);
    for (const auto& url : media.images) {
        auto img_or = RgbImage::load_data_url(url);
        if (!img_or) {
            send_json_error(res, 400, "invalid_request_error", "Failed to decode image: " + img_or.status().to_string());
            return;
        }
        greq.images.push_back(std::move(*img_or));
    }
    for (const auto& aud : media.audios) {
        auto aud_or = AudioClip::load_base64(aud);
        if (!aud_or) {
            send_json_error(res, 400, "invalid_request_error", "Failed to decode audio: " + aud_or.status().to_string());
            return;
        }
        greq.audios.push_back(std::move(*aud_or));
    }
    for (const auto& vframes : media.videos) {
        std::vector<RgbImage> decoded_frames;
        decoded_frames.reserve(vframes.size());
        for (const auto& furl : vframes) {
            auto img_or = RgbImage::load_data_url(furl);
            if (!img_or) {
                send_json_error(res, 400, "invalid_request_error", "Failed to decode video frame: " + img_or.status().to_string());
                return;
            }
            decoded_frames.push_back(std::move(*img_or));
        }
        greq.videos.push_back(std::move(decoded_frames));
    }
    const std::string effective_bos = greq.native_bank_id.empty() ? tmpl_info.bos_token : std::string{};
    const auto rendered = ChatTemplateRenderer::render(
        tmpl_info.chat_template, tmpl_info.arch, chat_msgs, true,
        effective_bos, tmpl_info.eos_token);
    for (const auto& s : rendered.stop_sequences) greq.stop_sequences.push_back(s);

    if (!slot2_memory_text.empty()) {
        // Out-of-prompt Slot 2 ephemeral memory: split rendered prompt before the final
        // assistant generation header so Smoothinfer checkpoints KV + GDN/GDP/PLE right
        // before Slot 2 without ever mutating client `messages`!
        const auto rendered_no_gen = ChatTemplateRenderer::render(
            tmpl_info.chat_template, tmpl_info.arch, chat_msgs, false,
            effective_bos, tmpl_info.eos_token);
        std::string gen_suffix;
        if (rendered.prompt.size() >= rendered_no_gen.prompt.size() &&
            rendered.prompt.compare(0, rendered_no_gen.prompt.size(), rendered_no_gen.prompt) == 0) {
            greq.prompt_text = rendered_no_gen.prompt;
            gen_suffix = rendered.prompt.substr(rendered_no_gen.prompt.size());
        } else {
            greq.prompt_text = rendered.prompt;
        }
        if (tmpl_info.arch == "nemochonk" || tmpl_info.arch == "mistral") {
            // Splice Slot 2 cleanly inside the open [INST] turn BEFORE the closing [/INST] suffix!
            greq.slot2_memory_prompt = "\n\n<aimee-memory>\n" + slot2_memory_text + "\n</aimee-memory>";
        } else {
            const std::vector<ChatMessage> s2_msg = {
                ChatMessage{"system", "<aimee-memory>\n" + slot2_memory_text + "\n</aimee-memory>"}
            };
            greq.slot2_memory_prompt = ChatTemplateRenderer::render(
                tmpl_info.chat_template, tmpl_info.arch, s2_msg, false, "", "").prompt;
        }
        greq.generation_suffix_prompt = std::move(gen_suffix);
    } else {
        greq.prompt_text = rendered.prompt;
        // Fallback: checkpoint before inline <aimee-memory> if caller injected Slot 2 into messages.
        if (const auto mem_pos = greq.prompt_text.rfind("<aimee-memory>");
            mem_pos != std::string::npos && mem_pos > 0) {
            greq.checkpoint_prefix_text = greq.prompt_text.substr(0, mem_pos);
        } else if (!greq.session_id.empty() || tools_v != nullptr) {
            greq.checkpoint_prefix_text = build_system_checkpoint_prefix(tmpl_info, chat_msgs);
        }
    }

    // Strict token-level JSON Schema / tool-calling grammar enforcement
    if (auto vocab = scheduler_.model_vocab_index(greq.model_id)) {
        const auto tool_specs = (tc_mode != ToolChoiceMode::None)
                                    ? extract_tool_specs(tools_v, false)
                                    : std::vector<ToolGrammarSpec>{};
        if (want_json && rf_v && rf_v->is_object()) {
            const auto* t = rf_v->find("type");
            if (t && t->is_string() && t->as_string() == "json_schema") {
                const JsonValue* js = rf_v->find("json_schema");
                const JsonValue* sch = (js && js->is_object()) ? js->find("schema") : nullptr;
                if (sch && sch->is_object()) {
                    auto g_or = JsonSchemaGrammar::from_json_schema(vocab, *sch);
                    if (g_or) greq.grammar = std::move(*g_or);
                } else {
                    greq.grammar = JsonSchemaGrammar::from_json_object(vocab);
                }
            } else {
                greq.grammar = JsonSchemaGrammar::from_json_object(vocab);
            }
        } else if (!tool_specs.empty()) {
            const bool mistral_fmt = (tmpl_info.arch == "mistral" || tmpl_info.arch == "nemochonk");
            const bool allow_think = (tc_mode != ToolChoiceMode::Forced);
            auto g_or = JsonSchemaGrammar::from_tool_specs(
                vocab, tool_specs, tc_mode, forced_tool, allow_think, mistral_fmt);
            if (!g_or && tc_mode == ToolChoiceMode::Forced) {
                send_json_error(res, 400, "invalid_request_error", g_or.status().to_string());
                return;
            }
            if (g_or) greq.grammar = std::move(*g_or);
        }
    }

    const bool stream = j.find("stream") && j.find("stream")->as_bool(false);
    const std::string cid = next_request_id("chatcmpl");
    const int64_t created = unix_timestamp();

    if (stream) {
        if (!res.begin_sse(200)) return;
        const std::string model_label = greq.model_id.empty() ? "default" : greq.model_id;
        // Initial role chunk
        {
            std::ostringstream chunk;
            chunk << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                  << created << ",\"model\":\"" << json_esc(model_label)
                  << "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
            if (!res.write_sse(chunk.str())) return;
        }

        uint32_t emitted_tool_calls = 0;
        StreamTagParser tag_parser("call_" + cid, {
            .on_text = [&](std::string_view piece) -> bool {
                std::ostringstream chunk;
                chunk << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                      << created << ",\"model\":\"" << json_esc(model_label)
                      << "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" << json_esc(piece)
                      << "\"},\"finish_reason\":null}]}\n\n";
                return res.write_sse(chunk.str());
            },
            .on_thinking = [&](std::string_view piece) -> bool {
                std::ostringstream chunk;
                chunk << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                      << created << ",\"model\":\"" << json_esc(model_label)
                      << "\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"" << json_esc(piece)
                      << "\"},\"finish_reason\":null}]}\n\n";
                return res.write_sse(chunk.str());
            },
            .on_tool_call = [&](const ParsedToolCall& tc) -> bool {
                const uint32_t idx = emitted_tool_calls++;
                std::ostringstream chunk;
                chunk << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                      << created << ",\"model\":\"" << json_esc(model_label)
                      << "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" << idx
                      << ",\"id\":\"" << json_esc(tc.id)
                      << "\",\"type\":\"function\",\"function\":{\"name\":\"" << json_esc(tc.name)
                      << "\",\"arguments\":\"" << json_esc(tc.arguments_json)
                      << "\"}}]},\"finish_reason\":null}]}\n\n";
                return res.write_sse(chunk.str());
            },
        }, rendered.starts_in_thinking);

        greq.on_delta = [&](const std::string& piece, int32_t) -> bool {
            return tag_parser.feed(piece);
        };
        auto out_or = scheduler_.run_generation(std::move(greq));
        (void)tag_parser.finish();

        const std::string fin = out_or ? openai_finish_reason(out_or->stop_reason, emitted_tool_calls > 0) : "stop";
        const std::string resolved_model = out_or ? out_or->model_id : model_label;
        std::ostringstream end_chunk;
        end_chunk << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                  << created << ",\"model\":\"" << json_esc(resolved_model)
                  << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << fin << "\"}]";
        if (out_or) {
            const double dec_tps = (out_or->decode_ms > 0.0 && out_or->completion_tokens > 0)
                                       ? (static_cast<double>(out_or->completion_tokens) * 1000.0 / out_or->decode_ms)
                                       : 0.0;
            end_chunk << ",\"usage\":{\"prompt_tokens\":" << out_or->prompt_tokens
                      << ",\"completion_tokens\":" << out_or->completion_tokens
                      << ",\"total_tokens\":" << (out_or->prompt_tokens + out_or->completion_tokens)
                      << ",\"prompt_tokens_details\":{\"cached_tokens\":" << out_or->cached_prefix_tokens
                      << "}},\"timings\":{\"prompt_ms\":" << std::fixed << std::setprecision(2) << out_or->ttft_ms
                      << ",\"predicted_ms\":" << out_or->decode_ms
                      << ",\"predicted_per_second\":" << dec_tps
                      << ",\"slot2_tokens\":" << out_or->slot2_memory_tokens
                      << ",\"session_slot\":" << out_or->session_slot << "}";
        }
        end_chunk << "}\n\ndata: [DONE]\n\n";
        (void)res.write_sse(end_chunk.str());
        (void)res.end_sse();
        return;
    }

    const std::string req_session_id = greq.session_id;
    auto out_or = scheduler_.run_generation(std::move(greq));
    if (!out_or) {
        send_json_error(res, 500, "server_error", out_or.status().to_string());
        return;
    }
    const auto& out = *out_or;
    attach_telemetry_headers(res, req_session_id, out);
    auto structured = parse_structured_output(out.text, "call_" + cid, rendered.starts_in_thinking);
    if (want_json && !structured.text.empty()) {
        structured.text = strip_json_code_fence(structured.text);
    }
    const bool has_tools = !structured.tool_calls.empty();
    const double dec_tps = (out.decode_ms > 0.0 && out.completion_tokens > 0)
                               ? (static_cast<double>(out.completion_tokens) * 1000.0 / out.decode_ms)
                               : 0.0;

    std::ostringstream ss;
    ss << "{\"id\":\"" << cid << "\",\"object\":\"chat.completion\",\"created\":" << created
       << ",\"model\":\"" << json_esc(out.model_id)
       << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
    if (structured.text.empty() && has_tools) {
        ss << "null";
    } else {
        ss << "\"" << json_esc(structured.text) << "\"";
    }
    if (!structured.thinking.empty()) {
        ss << ",\"reasoning_content\":\"" << json_esc(structured.thinking) << "\"";
    }
    if (has_tools) {
        ss << ",\"tool_calls\":[";
        for (std::size_t i = 0; i < structured.tool_calls.size(); ++i) {
            const auto& tc = structured.tool_calls[i];
            if (i > 0) ss << ",";
            ss << "{\"id\":\"" << json_esc(tc.id)
               << "\",\"type\":\"function\",\"function\":{\"name\":\"" << json_esc(tc.name)
               << "\",\"arguments\":\"" << json_esc(tc.arguments_json) << "\"}}";
        }
        ss << "]";
    }
    ss << "},\"finish_reason\":\"" << openai_finish_reason(out.stop_reason, has_tools)
       << "\"}],\"usage\":{\"prompt_tokens\":" << out.prompt_tokens
       << ",\"completion_tokens\":" << out.completion_tokens
       << ",\"total_tokens\":" << (out.prompt_tokens + out.completion_tokens)
       << ",\"prompt_tokens_details\":{\"cached_tokens\":" << out.cached_prefix_tokens
       << "}},\"timings\":{\"prompt_ms\":" << std::fixed << std::setprecision(2) << out.ttft_ms
       << ",\"predicted_ms\":" << out.decode_ms
       << ",\"predicted_per_second\":" << dec_tps
       << ",\"slot2_tokens\":" << out.slot2_memory_tokens
       << ",\"session_slot\":" << out.session_slot << "}}";
    res.send_response(200, "application/json", ss.str());
}

void ApiRouter::handle_completions(const HttpRequest& req, HttpResponseWriter& res) {
    auto json_or = parse_json(req.body);
    if (!json_or || !json_or->is_object()) {
        send_json_error(res, 400, "invalid_request_error", "Invalid JSON body");
        return;
    }
    const JsonValue& j = *json_or;

    GenerationRequest greq;
    if (const auto* m = j.find("model"); m && m->is_string()) greq.model_id = m->as_string();
    greq.session_id = extract_session_id(req, j);

    // Resolve true 3-slot Aimee Native banks:
    //   Slot 0 (persona) -> Slot 1 (native tools via parent_bank_id) -> Slot 2 (memory bank or ephemeral out-of-prompt memory)
    std::string slot0_bank_id;
    std::string slot1_bank_id;
    std::string slot2_bank_id;
    std::string slot2_memory_text;
    if (const auto* ns = j.find("native_slots"); ns && ns->is_object()) {
        if (const auto* v = ns->find("slot0_bank_id"); v && v->is_string()) slot0_bank_id = v->as_string();
        if (const auto* v = ns->find("slot1_bank_id"); v && v->is_string()) slot1_bank_id = v->as_string();
        if (const auto* v = ns->find("slot2_bank_id"); v && v->is_string()) slot2_bank_id = v->as_string();
        if (const auto* v = ns->find("slot2_memory"); v && v->is_string()) slot2_memory_text = v->as_string();
    }
    if (!slot2_bank_id.empty()) {
        greq.native_bank_id = slot2_bank_id;
    } else if (!slot1_bank_id.empty()) {
        greq.native_bank_id = slot1_bank_id;
    } else if (!slot0_bank_id.empty()) {
        greq.native_bank_id = slot0_bank_id;
    } else if (const auto* nb = j.find("native_bank_id"); nb && nb->is_string()) {
        greq.native_bank_id = nb->as_string();
    }
    if (const auto* p = j.find("prompt"); p && p->is_string()) greq.prompt_text = p->as_string();
    if (!slot2_memory_text.empty()) {
        greq.slot2_memory_prompt = "\n\n<aimee-memory>\n" + slot2_memory_text + "\n</aimee-memory>\n";
    }
    if (const auto* mt = j.find("max_tokens"); mt && mt->is_number()) {
        greq.max_tokens = static_cast<uint32_t>(mt->as_int(64));
    }
    parse_sampler_params(j, greq.sampler);
    greq.stop_sequences = parse_stop_list(j.find("stop"));

    const bool stream = j.find("stream") && j.find("stream")->as_bool(false);
    const std::string cid = next_request_id("cmpl");
    const int64_t created = unix_timestamp();

    if (stream) {
        if (!res.begin_sse(200)) return;
        const std::string model_label = greq.model_id.empty() ? "default" : greq.model_id;
        greq.on_delta = [&](const std::string& piece, int32_t) -> bool {
            std::ostringstream chunk;
            chunk << "data: {\"id\":\"" << cid << "\",\"object\":\"text_completion\",\"created\":"
                  << created << ",\"model\":\"" << json_esc(model_label)
                  << "\",\"choices\":[{\"index\":0,\"text\":\"" << json_esc(piece)
                  << "\",\"finish_reason\":null}]}\n\n";
            return res.write_sse(chunk.str());
        };
        auto out_or = scheduler_.run_generation(std::move(greq));
        const std::string fin = out_or ? openai_finish_reason(out_or->stop_reason, false) : "stop";
        std::ostringstream end_chunk;
        end_chunk << "data: {\"id\":\"" << cid << "\",\"object\":\"text_completion\",\"created\":"
                  << created << ",\"model\":\"" << json_esc(out_or ? out_or->model_id : model_label)
                  << "\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"" << fin
                  << "\"}]}\n\ndata: [DONE]\n\n";
        (void)res.write_sse(end_chunk.str());
        return;
    }

    auto out_or = scheduler_.run_generation(std::move(greq));
    if (!out_or) {
        send_json_error(res, 500, "server_error", out_or.status().to_string());
        return;
    }
    const auto& out = *out_or;
    std::ostringstream ss;
    ss << "{\"id\":\"" << cid << "\",\"object\":\"text_completion\",\"created\":" << created
       << ",\"model\":\"" << json_esc(out.model_id)
       << "\",\"choices\":[{\"index\":0,\"text\":\"" << json_esc(out.text)
       << "\",\"finish_reason\":\"" << openai_finish_reason(out.stop_reason, false)
       << "\"}],\"usage\":{\"prompt_tokens\":" << out.prompt_tokens
       << ",\"completion_tokens\":" << out.completion_tokens
       << ",\"total_tokens\":" << (out.prompt_tokens + out.completion_tokens) << "}}";
    res.send_response(200, "application/json", ss.str());
}

namespace {

std::string encode_f32_base64(const std::vector<float>& vec) {
    static constexpr char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const auto* bytes = reinterpret_cast<const uint8_t*>(vec.data());
    const std::size_t len = vec.size() * sizeof(float);
    std::string out;
    out.reserve(((len + 2u) / 3u) * 4u);
    for (std::size_t i = 0; i < len; i += 3u) {
        const uint32_t b0 = bytes[i];
        const uint32_t b1 = (i + 1u < len) ? bytes[i + 1u] : 0u;
        const uint32_t b2 = (i + 2u < len) ? bytes[i + 2u] : 0u;
        const uint32_t tri = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kB64[(tri >> 18) & 0x3Fu]);
        out.push_back(kB64[(tri >> 12) & 0x3Fu]);
        out.push_back((i + 1u < len) ? kB64[(tri >> 6) & 0x3Fu] : '=');
        out.push_back((i + 2u < len) ? kB64[tri & 0x3Fu] : '=');
    }
    return out;
}

ModelConfig::PoolingType parse_pooling_str(std::string_view s) noexcept {
    if (s == "mean") return ModelConfig::PoolingType::Mean;
    if (s == "cls")  return ModelConfig::PoolingType::Cls;
    if (s == "last") return ModelConfig::PoolingType::Last;
    if (s == "none") return ModelConfig::PoolingType::None;
    return ModelConfig::PoolingType::Auto;
}

} // namespace

void ApiRouter::handle_embeddings(const HttpRequest& req, HttpResponseWriter& res) {
    auto json_or = parse_json(req.body);
    if (!json_or || !json_or->is_object()) {
        send_json_error(res, 400, "invalid_request_error", "Invalid JSON body");
        return;
    }
    const JsonValue& j = *json_or;

    EmbeddingRequest ereq;
    if (const auto* m = j.find("model"); m && m->is_string()) ereq.model_id = m->as_string();
    if (const auto* d = j.find("dimensions"); d && d->is_number() && d->as_int() > 0) {
        ereq.dimensions = static_cast<uint32_t>(d->as_int());
    }
    if (const auto* pl = j.find("pooling"); pl && pl->is_string()) {
        ereq.pooling = parse_pooling_str(pl->as_string());
    }
    if (const auto* tk = j.find("task"); tk && tk->is_string()) ereq.task = tk->as_string();
    if (const auto* ins = j.find("instruction"); ins && ins->is_string()) ereq.instruction = ins->as_string();
    if (const auto* nm = j.find("normalize"); nm && nm->is_bool()) ereq.normalize = nm->as_bool() ? 1 : 0;
    if (const auto* ef = j.find("encoding_format"); ef && ef->is_string()) ereq.encoding_format = ef->as_string();

    const auto* inp = j.find("input");
    if (!inp) {
        send_json_error(res, 400, "invalid_request_error", "Missing 'input' field");
        return;
    }
    if (inp->is_string()) {
        ereq.inputs.push_back(inp->as_string());
    } else if (inp->is_array()) {
        for (const auto& item : inp->as_array()) {
            if (item.is_string()) ereq.inputs.push_back(item.as_string());
        }
    }
    if (ereq.inputs.empty()) {
        send_json_error(res, 400, "invalid_request_error", "Empty 'input' field");
        return;
    }

    const bool as_b64 = (ereq.encoding_format == "base64");
    auto out_or = scheduler_.run_embedding(std::move(ereq));
    if (!out_or) {
        send_json_error(res, 500, "server_error", out_or.status().to_string());
        return;
    }
    const auto& out = *out_or;
    const bool multi_vec = !out.token_embeddings.empty();
    std::ostringstream ss;
    ss << R"({"object":"list","model":")" << json_esc(out.model_id) << R"(","data":[)";
    for (std::size_t i = 0; i < out.embeddings.size(); ++i) {
        if (i > 0) ss << ",";
        ss << R"({"object":"embedding","index":)" << i << R"(,"embedding":)";
        if (multi_vec && i < out.token_embeddings.size()) {
            ss << "[";
            const auto& toks = out.token_embeddings[i];
            for (std::size_t t = 0; t < toks.size(); ++t) {
                if (t > 0) ss << ",";
                ss << "[";
                for (std::size_t d = 0; d < toks[t].size(); ++d) {
                    if (d > 0) ss << ",";
                    ss << std::fixed << std::setprecision(6) << toks[t][d];
                }
                ss << "]";
            }
            ss << "]";
        } else if (as_b64) {
            ss << "\"" << encode_f32_base64(out.embeddings[i]) << "\"";
        } else {
            ss << "[";
            const auto& vec = out.embeddings[i];
            for (std::size_t d = 0; d < vec.size(); ++d) {
                if (d > 0) ss << ",";
                ss << std::fixed << std::setprecision(6) << vec[d];
            }
            ss << "]";
        }
        ss << "}";
    }
    ss << R"(],"usage":{"prompt_tokens":)" << out.prompt_tokens
       << R"(,"total_tokens":)" << out.prompt_tokens << "}}";
    res.send_response(200, "application/json", ss.str());
}

void ApiRouter::handle_rerank(const HttpRequest& req, HttpResponseWriter& res) {
    auto json_or = parse_json(req.body);
    if (!json_or || !json_or->is_object()) {
        send_json_error(res, 400, "invalid_request_error", "Invalid JSON body");
        return;
    }
    const JsonValue& j = *json_or;

    RerankRequest rreq;
    if (const auto* m = j.find("model"); m && m->is_string()) rreq.model_id = m->as_string();
    const auto* qv = j.find("query");
    if (!qv || !qv->is_string() || qv->as_string().empty()) {
        send_json_error(res, 400, "invalid_request_error", "Missing or empty 'query' field");
        return;
    }
    rreq.query = qv->as_string();

    const auto* dv = j.find("documents");
    if (!dv || !dv->is_array()) {
        send_json_error(res, 400, "invalid_request_error", "Missing 'documents' array");
        return;
    }
    for (const auto& item : dv->as_array()) {
        if (item.is_string()) {
            rreq.documents.push_back(item.as_string());
        } else if (item.is_object()) {
            if (const auto* tx = item.find("text"); tx && tx->is_string()) {
                rreq.documents.push_back(tx->as_string());
            }
        }
    }
    if (rreq.documents.empty()) {
        send_json_error(res, 400, "invalid_request_error", "Empty 'documents' array");
        return;
    }
    if (const auto* tn = j.find("top_n"); tn && tn->is_number() && tn->as_int() > 0) {
        rreq.top_n = static_cast<uint32_t>(tn->as_int());
    }
    if (const auto* rd = j.find("return_documents"); rd && rd->is_bool()) {
        rreq.return_documents = rd->as_bool();
    }
    if (const auto* rs = j.find("raw_scores"); rs && rs->is_bool()) {
        rreq.raw_scores = rs->as_bool();
    }
    if (const auto* ml = j.find("max_length"); ml && ml->is_number() && ml->as_int() > 0) {
        rreq.max_length = static_cast<uint32_t>(ml->as_int());
    }
    if (const auto* ins = j.find("instruction"); ins && ins->is_string()) {
        rreq.instruction = ins->as_string();
    }
    if (const auto* tk = j.find("task"); tk && tk->is_string()) {
        rreq.task = tk->as_string();
    }
    const std::vector<std::string> docs_copy = rreq.return_documents ? rreq.documents : std::vector<std::string>{};
    const bool ret_docs = rreq.return_documents;

    auto out_or = scheduler_.run_rerank(std::move(rreq));
    if (!out_or) {
        send_json_error(res, 500, "server_error", out_or.status().to_string());
        return;
    }
    const auto& out = *out_or;
    std::ostringstream ss;
    ss << R"({"id":")" << next_request_id("rerank")
       << R"(","model":")" << json_esc(out.model_id) << R"(","results":[)";
    for (std::size_t i = 0; i < out.results.size(); ++i) {
        if (i > 0) ss << ",";
        const auto& item = out.results[i];
        ss << R"({"index":)" << item.index
           << R"(,"relevance_score":)" << std::fixed << std::setprecision(6) << item.score
           << R"(,"raw_score":)" << std::fixed << std::setprecision(6) << item.raw_score;
        if (ret_docs && item.index < docs_copy.size()) {
            ss << R"(,"document":{"text":")" << json_esc(docs_copy[item.index]) << R"("})";
        }
        ss << "}";
    }
    ss << R"(],"usage":{"total_tokens":)" << out.total_tokens << "}}";
    res.send_response(200, "application/json", ss.str());
}

void ApiRouter::handle_anthropic_messages(const HttpRequest& req, HttpResponseWriter& res) {
    auto json_or = parse_json(req.body);
    if (!json_or || !json_or->is_object()) {
        send_json_error(res, 400, "invalid_request_error", "Invalid JSON body");
        return;
    }
    const JsonValue& j = *json_or;

    GenerationRequest greq;
    if (const auto* m = j.find("model"); m && m->is_string()) greq.model_id = m->as_string();
    greq.session_id = extract_session_id(req, j);

    // Resolve true 3-slot Aimee Native banks:
    //   Slot 0 (persona) -> Slot 1 (native tools via parent_bank_id) -> Slot 2 (memory bank or ephemeral out-of-prompt memory)
    std::string slot0_bank_id;
    std::string slot1_bank_id;
    std::string slot2_bank_id;
    std::string slot2_memory_text;
    if (const auto* ns = j.find("native_slots"); ns && ns->is_object()) {
        if (const auto* v = ns->find("slot0_bank_id"); v && v->is_string()) slot0_bank_id = v->as_string();
        if (const auto* v = ns->find("slot1_bank_id"); v && v->is_string()) slot1_bank_id = v->as_string();
        if (const auto* v = ns->find("slot2_bank_id"); v && v->is_string()) slot2_bank_id = v->as_string();
        if (const auto* v = ns->find("slot2_memory"); v && v->is_string()) slot2_memory_text = v->as_string();
    }
    if (!slot2_bank_id.empty()) {
        greq.native_bank_id = slot2_bank_id;
    } else if (!slot1_bank_id.empty()) {
        greq.native_bank_id = slot1_bank_id;
    } else if (!slot0_bank_id.empty()) {
        greq.native_bank_id = slot0_bank_id;
    } else if (const auto* nb = j.find("native_bank_id"); nb && nb->is_string()) {
        greq.native_bank_id = nb->as_string();
    }
    if (const auto* mt = j.find("max_tokens"); mt && mt->is_number()) {
        greq.max_tokens = static_cast<uint32_t>(mt->as_int(256));
    } else {
        greq.max_tokens = 256;
    }
    parse_sampler_params(j, greq.sampler);
    greq.stop_sequences = parse_stop_list(j.find("stop_sequences"));

    const auto* sys_v = j.find("system");
    const auto* tools_v = j.find("tools");
    ToolChoiceMode tc_mode = ToolChoiceMode::Auto;
    std::string forced_tool;
    parse_tool_choice(j.find("tool_choice"), true, tc_mode, forced_tool);

    std::string sys_text;
    if (sys_v) sys_text = extract_content_text(*sys_v);
    const std::string extra_sys = (tc_mode != ToolChoiceMode::None)
                                      ? build_tools_system_instruction(tools_v, true)
                                      : "";

    const auto tmpl_info = scheduler_.model_template_info(greq.model_id);
    ExtractedMedia media;
    const auto chat_msgs = extract_chat_messages(sys_text, j.find("messages"), extra_sys, &media);
    for (const auto& url : media.images) {
        auto img_or = RgbImage::load_data_url(url);
        if (!img_or) {
            send_json_error(res, 400, "invalid_request_error", "Failed to decode image: " + img_or.status().to_string());
            return;
        }
        greq.images.push_back(std::move(*img_or));
    }
    for (const auto& aud : media.audios) {
        auto aud_or = AudioClip::load_base64(aud);
        if (!aud_or) {
            send_json_error(res, 400, "invalid_request_error", "Failed to decode audio: " + aud_or.status().to_string());
            return;
        }
        greq.audios.push_back(std::move(*aud_or));
    }
    for (const auto& vframes : media.videos) {
        std::vector<RgbImage> decoded_frames;
        decoded_frames.reserve(vframes.size());
        for (const auto& furl : vframes) {
            auto img_or = RgbImage::load_data_url(furl);
            if (!img_or) {
                send_json_error(res, 400, "invalid_request_error", "Failed to decode video frame: " + img_or.status().to_string());
                return;
            }
            decoded_frames.push_back(std::move(*img_or));
        }
        greq.videos.push_back(std::move(decoded_frames));
    }
    const std::string effective_bos = greq.native_bank_id.empty() ? tmpl_info.bos_token : std::string{};
    const auto rendered = ChatTemplateRenderer::render(
        tmpl_info.chat_template, tmpl_info.arch, chat_msgs, true,
        effective_bos, tmpl_info.eos_token);
    for (const auto& s : rendered.stop_sequences) greq.stop_sequences.push_back(s);

    if (!slot2_memory_text.empty()) {
        const auto rendered_no_gen = ChatTemplateRenderer::render(
            tmpl_info.chat_template, tmpl_info.arch, chat_msgs, false,
            effective_bos, tmpl_info.eos_token);
        std::string gen_suffix;
        if (rendered.prompt.size() >= rendered_no_gen.prompt.size() &&
            rendered.prompt.compare(0, rendered_no_gen.prompt.size(), rendered_no_gen.prompt) == 0) {
            greq.prompt_text = rendered_no_gen.prompt;
            gen_suffix = rendered.prompt.substr(rendered_no_gen.prompt.size());
        } else {
            greq.prompt_text = rendered.prompt;
        }
        if (tmpl_info.arch == "nemochonk" || tmpl_info.arch == "mistral") {
            greq.slot2_memory_prompt = "\n\n<aimee-memory>\n" + slot2_memory_text + "\n</aimee-memory>";
        } else {
            const std::vector<ChatMessage> s2_msg = {
                ChatMessage{"system", "<aimee-memory>\n" + slot2_memory_text + "\n</aimee-memory>"}
            };
            greq.slot2_memory_prompt = ChatTemplateRenderer::render(
                tmpl_info.chat_template, tmpl_info.arch, s2_msg, false, "", "").prompt;
        }
        greq.generation_suffix_prompt = std::move(gen_suffix);
    } else {
        greq.prompt_text = rendered.prompt;
        // Checkpoint system+tools prefix whenever cache_control is present, tools are provided, or session_id is set.
        if (has_cache_control_marker(sys_v) || !greq.session_id.empty() || tools_v != nullptr) {
            greq.checkpoint_prefix_text = build_system_checkpoint_prefix(tmpl_info, chat_msgs);
        }
    }

    // Strict token-level tool-calling grammar enforcement for Anthropic /v1/messages!
    if (tc_mode != ToolChoiceMode::None) {
        if (auto vocab = scheduler_.model_vocab_index(greq.model_id)) {
            const auto tool_specs = extract_tool_specs(tools_v, true);
            if (!tool_specs.empty()) {
                const bool mistral_fmt = (tmpl_info.arch == "mistral" || tmpl_info.arch == "nemochonk");
                const bool allow_think = (tc_mode != ToolChoiceMode::Forced);
                auto g_or = JsonSchemaGrammar::from_tool_specs(
                    vocab, tool_specs, tc_mode, forced_tool, allow_think, mistral_fmt);
                if (!g_or && tc_mode == ToolChoiceMode::Forced) {
                    send_json_error(res, 400, "invalid_request_error", g_or.status().to_string());
                    return;
                }
                if (g_or) greq.grammar = std::move(*g_or);
            }
        }
    }

    const bool stream = j.find("stream") && j.find("stream")->as_bool(false);
    const std::string mid = next_request_id("msg");

    if (stream) {
        if (!res.begin_sse(200)) return;
        const std::string model_label = greq.model_id.empty() ? "default" : greq.model_id;

        // 1. message_start
        {
            std::ostringstream ev;
            ev << "event: message_start\n"
               << "data: {\"type\":\"message_start\",\"message\":{\"id\":\"" << mid
               << "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\""
               << json_esc(model_label)
               << "\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,"
                  "\"usage\":{\"input_tokens\":0,\"output_tokens\":0}}}\n\n";
            if (!res.write_sse(ev.str())) return;
        }

        // 2. Dynamic content blocks: thinking (thinking_delta), text (text_delta), tool_use (input_json_delta)
        enum class ActiveBlock { None, Thinking, Text };
        ActiveBlock active_block = ActiveBlock::None;
        uint32_t block_index = 0;
        uint32_t emitted_tool_calls = 0;

        auto close_active_block = [&]() -> bool {
            if (active_block == ActiveBlock::None) return true;
            std::ostringstream ev;
            ev << "event: content_block_stop\n"
               << "data: {\"type\":\"content_block_stop\",\"index\":" << block_index << "}\n\n";
            ++block_index;
            active_block = ActiveBlock::None;
            return res.write_sse(ev.str());
        };

        auto ensure_block = [&](ActiveBlock want) -> bool {
            if (active_block == want) return true;
            if (!close_active_block()) return false;
            active_block = want;
            std::ostringstream ev;
            if (want == ActiveBlock::Thinking) {
                ev << "event: content_block_start\n"
                   << "data: {\"type\":\"content_block_start\",\"index\":" << block_index
                   << ",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n";
            } else {
                ev << "event: content_block_start\n"
                   << "data: {\"type\":\"content_block_start\",\"index\":" << block_index
                   << ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n";
            }
            return res.write_sse(ev.str());
        };

        StreamTagParser tag_parser("toolu_" + mid, {
            .on_text = [&](std::string_view piece) -> bool {
                if (!ensure_block(ActiveBlock::Text)) return false;
                std::ostringstream ev;
                ev << "event: content_block_delta\n"
                   << "data: {\"type\":\"content_block_delta\",\"index\":" << block_index
                   << ",\"delta\":{\"type\":\"text_delta\",\"text\":\"" << json_esc(piece) << "\"}}\n\n";
                return res.write_sse(ev.str());
            },
            .on_thinking = [&](std::string_view piece) -> bool {
                if (!ensure_block(ActiveBlock::Thinking)) return false;
                std::ostringstream ev;
                ev << "event: content_block_delta\n"
                   << "data: {\"type\":\"content_block_delta\",\"index\":" << block_index
                   << ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"" << json_esc(piece) << "\"}}\n\n";
                return res.write_sse(ev.str());
            },
            .on_tool_call = [&](const ParsedToolCall& tc) -> bool {
                if (!close_active_block()) return false;
                const uint32_t idx = block_index++;
                ++emitted_tool_calls;
                std::ostringstream ev;
                ev << "event: content_block_start\n"
                   << "data: {\"type\":\"content_block_start\",\"index\":" << idx
                   << ",\"content_block\":{\"type\":\"tool_use\",\"id\":\"" << json_esc(tc.id)
                   << "\",\"name\":\"" << json_esc(tc.name) << "\",\"input\":{}}}\n\n"
                   << "event: content_block_delta\n"
                   << "data: {\"type\":\"content_block_delta\",\"index\":" << idx
                   << ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\""
                   << json_esc(tc.arguments_json) << "\"}}\n\n"
                   << "event: content_block_stop\n"
                   << "data: {\"type\":\"content_block_stop\",\"index\":" << idx << "}\n\n";
                return res.write_sse(ev.str());
            },
        }, rendered.starts_in_thinking);

        greq.on_delta = [&](const std::string& piece, int32_t) -> bool {
            return tag_parser.feed(piece);
        };

        auto out_or = scheduler_.run_generation(std::move(greq));
        (void)tag_parser.finish();
        if (block_index == 0 && active_block == ActiveBlock::None) {
            (void)ensure_block(ActiveBlock::Text);
        }
        (void)close_active_block();

        const std::string sr = out_or ? anthropic_stop_reason(out_or->stop_reason, emitted_tool_calls > 0) : "end_turn";
        const uint32_t out_toks = out_or ? out_or->completion_tokens : 0;
        const uint32_t in_toks = out_or ? out_or->prompt_tokens : 0;
        const uint32_t cache_read = out_or ? out_or->cached_prefix_tokens : 0;
        const uint32_t cache_create = out_or ? out_or->cache_creation_tokens : 0;

        // 3. message_delta -> message_stop
        std::ostringstream end_ev;
        end_ev << "event: message_delta\n"
               << "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"" << sr
               << "\",\"stop_sequence\":null},\"usage\":{\"input_tokens\":" << in_toks
               << ",\"cache_read_input_tokens\":" << cache_read
               << ",\"cache_creation_input_tokens\":" << cache_create
               << ",\"output_tokens\":" << out_toks << "}}\n\n"
               << "event: message_stop\n"
               << "data: {\"type\":\"message_stop\"}\n\n";
        (void)res.write_sse(end_ev.str());
        (void)res.end_sse();
        return;
    }

    const std::string req_session_id = greq.session_id;
    auto out_or = scheduler_.run_generation(std::move(greq));
    if (!out_or) {
        send_json_error(res, 500, "api_error", out_or.status().to_string());
        return;
    }
    const auto& out = *out_or;
    attach_telemetry_headers(res, req_session_id, out);
    const auto structured = parse_structured_output(out.text, "toolu_" + mid, rendered.starts_in_thinking);
    const bool has_tools = !structured.tool_calls.empty();

    std::ostringstream ss;
    ss << "{\"id\":\"" << mid << "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\""
       << json_esc(out.model_id) << "\",\"content\":[";
    bool first_blk = true;
    if (!structured.thinking.empty()) {
        ss << "{\"type\":\"thinking\",\"thinking\":\"" << json_esc(structured.thinking) << "\"}";
        first_blk = false;
    }
    if (!structured.text.empty() || (!has_tools && first_blk)) {
        if (!first_blk) ss << ",";
        ss << "{\"type\":\"text\",\"text\":\"" << json_esc(structured.text) << "\"}";
        first_blk = false;
    }
    for (const auto& tc : structured.tool_calls) {
        if (!first_blk) ss << ",";
        ss << "{\"type\":\"tool_use\",\"id\":\"" << json_esc(tc.id)
           << "\",\"name\":\"" << json_esc(tc.name)
           << "\",\"input\":" << tc.arguments_json << "}";
        first_blk = false;
    }
    ss << "],\"stop_reason\":\"" << anthropic_stop_reason(out.stop_reason, has_tools)
       << "\",\"stop_sequence\":";
    if (out.matched_stop_sequence.empty()) {
        ss << "null";
    } else {
        ss << "\"" << json_esc(out.matched_stop_sequence) << "\"";
    }
    ss << ",\"usage\":{\"input_tokens\":" << out.prompt_tokens
       << ",\"cache_read_input_tokens\":" << out.cached_prefix_tokens
       << ",\"cache_creation_input_tokens\":" << out.cache_creation_tokens
       << ",\"output_tokens\":" << out.completion_tokens << "}}";
    res.send_response(200, "application/json", ss.str());
}

void ApiRouter::handle_native_banks_list(const HttpRequest& req, HttpResponseWriter& res) {
    const std::string model_filter = extract_query_param(req.query, "model");
    const auto banks = scheduler_.list_native_banks(model_filter);
    std::ostringstream ss;
    ss << R"({"banks":[)";
    for (std::size_t i = 0; i < banks.size(); ++i) {
        const auto& [mid, sl] = banks[i];
        if (i > 0) ss << ",";
        ss << R"({"id":")" << json_esc(sl.session_id)
           << R"(","model":")" << json_esc(mid)
           << R"(","slot":)" << static_cast<uint32_t>(sl.bank_slot)
           << R"(,"parent_bank_id":")" << json_esc(sl.parent_bank_id)
           << R"(","revision":")" << json_esc(sl.revision)
           << R"(","format":")" << json_esc(sl.format)
           << R"(","n_tokens":)" << sl.cached_tokens
           << R"(,"parent_tokens":)" << sl.parent_tokens
           << R"(,"delta_tokens":)" << (sl.cached_tokens >= sl.parent_tokens ? (sl.cached_tokens - sl.parent_tokens) : 0u)
           << R"(,"pin_qsa":)" << (sl.pin_qsa ? "true" : "false")
           << R"(,"kv_bytes":)" << sl.kv_bytes
           << R"(,"recurrent_bytes":)" << sl.recurrent_bytes
           << R"(,"hits":)" << sl.hits << "}";
    }
    ss << "]}";
    res.send_response(200, "application/json", ss.str());
}

void ApiRouter::handle_native_banks_prepare(const HttpRequest& req, HttpResponseWriter& res) {
    auto json_or = parse_json(req.body);
    if (!json_or || !json_or->is_object()) {
        send_json_error(res, 400, "invalid_request_error", "Invalid JSON body");
        return;
    }
    const JsonValue& j = *json_or;
    const std::string model_id = (j.find("model") && j.find("model")->is_string())
                                     ? j.find("model")->as_string()
                                     : "";
    const std::string bank_id = (j.find("id") && j.find("id")->is_string())
                                    ? j.find("id")->as_string()
                                    : "";
    const std::string parent_bank_id = (j.find("parent_bank_id") && j.find("parent_bank_id")->is_string())
                                           ? j.find("parent_bank_id")->as_string()
                                           : "";
    const std::string revision = (j.find("revision") && j.find("revision")->is_string())
                                     ? j.find("revision")->as_string()
                                     : "";
    const std::string text = (j.find("text") && j.find("text")->is_string())
                                 ? j.find("text")->as_string()
                                 : "";
    const bool pin_qsa = j.find("pin_qsa") ? j.find("pin_qsa")->as_bool(false) : false;
    uint8_t bank_slot = 0;
    if (const auto* sv = j.find("slot"); sv && sv->is_number()) {
        bank_slot = static_cast<uint8_t>(std::clamp<int64_t>(sv->as_int(0), 0, 2));
    }

    if (bank_id.empty() || text.empty()) {
        send_json_error(res, 400, "invalid_request_error", "POST /v1/native/banks requires non-empty 'id' and 'text'");
        return;
    }

    // Format the bank text cleanly as a leading system segment (omitting BOS for child banks
    // chained via parent_bank_id so Slot 0 -> Slot 1 -> Slot 2 concatenate seamlessly!).
    const auto tmpl_info = scheduler_.model_template_info(model_id);
    const std::vector<ChatMessage> bank_msgs = {ChatMessage{"system", text}};
    const std::string rendered_bank = ChatTemplateRenderer::render(
        tmpl_info.chat_template, tmpl_info.arch, bank_msgs, false,
        parent_bank_id.empty() ? tmpl_info.bos_token : "", tmpl_info.eos_token).prompt;

    Timer timer;
    auto slot_or = scheduler_.prepare_native_bank(
        model_id, bank_id, revision, rendered_bank, pin_qsa, bank_slot, parent_bank_id);
    if (!slot_or) {
        const int code = (slot_or.status().code() == StatusCode::NotFound) ? 404 : 500;
        send_json_error(res, code, code == 404 ? "not_found_error" : "server_error",
                        slot_or.status().to_string());
        return;
    }
    const double ms = timer.elapsed_ms();
    const uint32_t delta_toks = (slot_or->cached_tokens >= slot_or->parent_tokens)
                                    ? (slot_or->cached_tokens - slot_or->parent_tokens)
                                    : 0u;
    std::ostringstream ss;
    ss << R"({"ok":true,"id":")" << json_esc(slot_or->session_id)
       << R"(","model":")" << json_esc(model_id)
       << R"(","slot":)" << static_cast<uint32_t>(slot_or->bank_slot)
       << R"(,"parent_bank_id":")" << json_esc(slot_or->parent_bank_id)
       << R"(","revision":")" << json_esc(slot_or->revision)
       << R"(","format":")" << json_esc(slot_or->format)
       << R"(","n_tokens":)" << slot_or->cached_tokens
       << R"(,"parent_tokens":)" << slot_or->parent_tokens
       << R"(,"delta_tokens":)" << delta_toks
       << R"(,"pin_qsa":)" << (slot_or->pin_qsa ? "true" : "false")
       << R"(,"slot_id":)" << slot_or->slot_id
       << R"(,"prepare_ms":)" << std::fixed << std::setprecision(2) << ms << "}";
    res.send_response(200, "application/json", ss.str());
}

void ApiRouter::handle_native_banks_delete(const HttpRequest& req, HttpResponseWriter& res) {
    auto json_or = parse_json(req.body);
    if (!json_or || !json_or->is_object()) {
        send_json_error(res, 400, "invalid_request_error", "Invalid JSON body");
        return;
    }
    const JsonValue& j = *json_or;
    const std::string model_id = (j.find("model") && j.find("model")->is_string())
                                     ? j.find("model")->as_string()
                                     : "";
    const std::string bank_id = (j.find("id") && j.find("id")->is_string())
                                    ? j.find("id")->as_string()
                                    : "";
    if (bank_id.empty()) {
        send_json_error(res, 400, "invalid_request_error", "POST /v1/native/banks/delete requires 'id'");
        return;
    }
    auto deleted_or = scheduler_.delete_native_bank(model_id, bank_id);
    if (!deleted_or) {
        send_json_error(res, 404, "not_found_error", deleted_or.status().to_string());
        return;
    }
    std::ostringstream ss;
    ss << R"({"ok":true,"id":")" << json_esc(bank_id)
       << R"(","deleted":)" << (*deleted_or ? "true" : "false") << "}";
    res.send_response(200, "application/json", ss.str());
}

void ApiRouter::handle_tokenize(const HttpRequest& req, HttpResponseWriter& res) {
    auto json_or = parse_json(req.body);
    if (!json_or || !json_or->is_object()) {
        send_json_error(res, 400, "invalid_request_error", "Invalid JSON body");
        return;
    }
    const JsonValue& j = *json_or;
    const std::string model_id = (j.find("model") && j.find("model")->is_string())
                                     ? j.find("model")->as_string()
                                     : "";
    std::string text;
    if (const auto* p = j.find("prompt"); p && p->is_string()) {
        text = p->as_string();
    } else if (const auto* msgs = j.find("messages"); msgs && msgs->is_array()) {
        const auto tmpl_info = scheduler_.model_template_info(model_id);
        const auto extra_sys = build_tools_system_instruction(j.find("tools"), false);
        const auto chat_msgs = extract_chat_messages("", msgs, extra_sys);
        text = ChatTemplateRenderer::render(
            tmpl_info.chat_template, tmpl_info.arch, chat_msgs, true,
            tmpl_info.bos_token, tmpl_info.eos_token).prompt;
    } else {
        send_json_error(res, 400, "invalid_request_error", "POST /tokenize requires 'prompt' or 'messages'");
        return;
    }

    auto tok_or = scheduler_.tokenize_for_model(model_id, text);
    if (!tok_or) {
        send_json_error(res, 404, "not_found_error", tok_or.status().to_string());
        return;
    }
    const auto& [ids, max_len] = *tok_or;
    std::ostringstream ss;
    ss << R"({"count":)" << ids.size()
       << R"(,"max_model_len":)" << max_len
       << R"(,"tokens":[)";
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (i > 0) ss << ",";
        ss << ids[i];
    }
    ss << "]}";
    res.send_response(200, "application/json", ss.str());
}

} // namespace si
