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
#include "model/chat_template.h"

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

std::string extract_content_text(const JsonValue& content) {
    if (content.is_string()) return content.as_string();
    if (content.is_array()) {
        std::string out;
        for (const auto& block : content.as_array()) {
            if (block.is_string()) {
                out += block.as_string();
            } else if (block.is_object()) {
                const auto* btype = block.find("type");
                if (btype && btype->is_string() && btype->as_string() == "tool_use") {
                    const std::string name = block.find("name") ? block.find("name")->as_string() : "";
                    const std::string inp = block.find("input") ? stringify_json(*block.find("input")) : "{}";
                    out += "<tool_call>{\"name\":\"" + json_esc(name) + "\",\"arguments\":" + inp + "}</tool_call>";
                } else if (btype && btype->is_string() && btype->as_string() == "tool_result") {
                    const auto* c = block.find("content");
                    out += "<tool_response>" + (c ? extract_content_text(*c) : "") + "</tool_response>";
                } else if (btype && btype->is_string() &&
                           (btype->as_string() == "image_url" || btype->as_string() == "image")) {
                    out += "<image>";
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
                                               const std::string& extra_system) {
    std::vector<ChatMessage> msgs;
    std::string combined_sys = system_prompt;
    if (messages_v && messages_v->is_array()) {
        for (const auto& m : messages_v->as_array()) {
            if (!m.is_object()) continue;
            const auto* role_v = m.find("role");
            const auto* content_v = m.find("content");
            const std::string role = role_v ? role_v->as_string() : "user";
            std::string text = content_v ? extract_content_text(*content_v) : "";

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

// Incremental XML tag parser handling <think>...</think> and <tool_call>...</tool_call>
// cleanly even when tags are split across arbitrary streaming token boundaries.
class StreamTagParser {
public:
    enum class Mode { Text, Thinking, ToolCall };

    struct Callbacks {
        std::function<bool(std::string_view)> on_text;
        std::function<bool(std::string_view)> on_thinking;
        std::function<bool(const ParsedToolCall&)> on_tool_call;
    };

    StreamTagParser(std::string id_prefix, Callbacks cb)
        : id_prefix_(std::move(id_prefix)), cb_(std::move(cb)) {}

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
        return s.empty() || !cb_.on_text || cb_.on_text(s);
    }
    bool emit_thinking(std::string_view s) {
        return s.empty() || !cb_.on_thinking || cb_.on_thinking(s);
    }

    bool process(bool eof) {
        static constexpr std::string_view kThinkOpen  = "<think>";
        static constexpr std::string_view kThinkClose = "</think>";
        static constexpr std::string_view kToolOpen   = "<tool_call>";
        static constexpr std::string_view kToolClose  = "</tool_call>";

        while (!buf_.empty()) {
            if (mode_ == Mode::Text) {
                const std::size_t p_think = buf_.find(kThinkOpen);
                const std::size_t p_tool  = buf_.find(kToolOpen);
                const std::size_t next = std::min(p_think, p_tool);
                if (next != std::string::npos) {
                    if (next > 0 && !emit_text(std::string_view(buf_).substr(0, next))) return false;
                    if (next == p_think) {
                        buf_.erase(0, next + kThinkOpen.size());
                        mode_ = Mode::Thinking;
                    } else {
                        buf_.erase(0, next + kToolOpen.size());
                        tool_buf_.clear();
                        mode_ = Mode::ToolCall;
                    }
                    continue;
                }
                const std::size_t keep = eof ? 0 : partial_tag_suffix_len(buf_, {kThinkOpen, kToolOpen});
                const std::size_t flush_len = buf_.size() - keep;
                if (flush_len > 0) {
                    if (!emit_text(std::string_view(buf_).substr(0, flush_len))) return false;
                    buf_.erase(0, flush_len);
                }
                break;
            }

            if (mode_ == Mode::Thinking) {
                const std::size_t p_end = buf_.find(kThinkClose);
                if (p_end != std::string::npos) {
                    if (p_end > 0 && !emit_thinking(std::string_view(buf_).substr(0, p_end))) return false;
                    buf_.erase(0, p_end + kThinkClose.size());
                    mode_ = Mode::Text;
                    continue;
                }
                const std::size_t keep = eof ? 0 : partial_tag_suffix_len(buf_, {kThinkClose});
                const std::size_t flush_len = buf_.size() - keep;
                if (flush_len > 0) {
                    if (!emit_thinking(std::string_view(buf_).substr(0, flush_len))) return false;
                    buf_.erase(0, flush_len);
                }
                break;
            }

            if (mode_ == Mode::ToolCall) {
                const std::size_t p_end = buf_.find(kToolClose);
                if (p_end != std::string::npos) {
                    tool_buf_.append(buf_, 0, p_end);
                    buf_.erase(0, p_end + kToolClose.size());
                    ParsedToolCall tc;
                    const std::string tcid = id_prefix_ + "_" + std::to_string(++tool_seq_);
                    if (parse_tool_call_payload(tool_buf_, tcid, tc)) {
                        if (cb_.on_tool_call && !cb_.on_tool_call(tc)) return false;
                    } else {
                        // Malformed tool call -> emit as raw text so nothing is lost.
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
        }
        return true;
    }

    std::string id_prefix_;
    Callbacks cb_;
    Mode mode_ = Mode::Text;
    std::string buf_;
    std::string tool_buf_;
    uint32_t tool_seq_ = 0;
};

struct StructuredOutput {
    std::string text;
    std::string thinking;
    std::vector<ParsedToolCall> tool_calls;
};

StructuredOutput parse_structured_output(const std::string& raw, const std::string& id_prefix) {
    StructuredOutput out;
    StreamTagParser parser(id_prefix, {
        .on_text = [&](std::string_view s) { out.text.append(s); return true; },
        .on_thinking = [&](std::string_view s) { out.thinking.append(s); return true; },
        .on_tool_call = [&](const ParsedToolCall& tc) { out.tool_calls.push_back(tc); return true; },
    });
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
    } else if (req.method == "POST" && req.path == "/v1/messages") {
        handle_anthropic_messages(req, res);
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
           << R"(","layers":)" << m.num_layers
           << R"(,"is_moe":)" << (m.is_moe ? "true" : "false")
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

void ApiRouter::handle_chat_completions(const HttpRequest& req, HttpResponseWriter& res) {
    auto json_or = parse_json(req.body);
    if (!json_or || !json_or->is_object()) {
        send_json_error(res, 400, "invalid_request_error", "Invalid JSON body");
        return;
    }
    const JsonValue& j = *json_or;

    GenerationRequest greq;
    if (const auto* m = j.find("model"); m && m->is_string()) greq.model_id = m->as_string();
    if (const auto* mt = j.find("max_tokens"); mt && mt->is_number()) {
        greq.max_tokens = static_cast<uint32_t>(mt->as_int(128));
    } else if (const auto* mct = j.find("max_completion_tokens"); mct && mct->is_number()) {
        greq.max_tokens = static_cast<uint32_t>(mct->as_int(128));
    }
    if (const auto* t = j.find("temperature"); t && t->is_number()) {
        greq.sampler.temperature = static_cast<float>(t->as_double(0.0));
    }
    if (const auto* tp = j.find("top_p"); tp && tp->is_number()) {
        greq.sampler.top_p = static_cast<float>(tp->as_double(0.95));
    }
    if (const auto* tk = j.find("top_k"); tk && tk->is_number()) {
        greq.sampler.top_k = static_cast<uint32_t>(tk->as_int(40));
    }
    greq.stop_sequences = parse_stop_list(j.find("stop"));

    bool want_json = false;
    std::string extra_sys = build_tools_system_instruction(j.find("tools"), false);
    extra_sys += build_response_format_instruction(j.find("response_format"), want_json);

    const auto tmpl_info = scheduler_.model_template_info(greq.model_id);
    const auto chat_msgs = extract_chat_messages("", j.find("messages"), extra_sys);
    const auto rendered = ChatTemplateRenderer::render(
        tmpl_info.chat_template, tmpl_info.arch, chat_msgs, true,
        tmpl_info.bos_token, tmpl_info.eos_token);
    greq.prompt_text = rendered.prompt;
    for (const auto& s : rendered.stop_sequences) greq.stop_sequences.push_back(s);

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
        });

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
            end_chunk << ",\"usage\":{\"prompt_tokens\":" << out_or->prompt_tokens
                      << ",\"completion_tokens\":" << out_or->completion_tokens
                      << ",\"total_tokens\":" << (out_or->prompt_tokens + out_or->completion_tokens)
                      << ",\"prompt_tokens_details\":{\"cached_tokens\":" << out_or->cached_prefix_tokens
                      << "}}";
        }
        end_chunk << "}\n\ndata: [DONE]\n\n";
        (void)res.write_sse(end_chunk.str());
        return;
    }

    auto out_or = scheduler_.run_generation(std::move(greq));
    if (!out_or) {
        send_json_error(res, 500, "server_error", out_or.status().to_string());
        return;
    }
    const auto& out = *out_or;
    auto structured = parse_structured_output(out.text, "call_" + cid);
    if (want_json && !structured.text.empty()) {
        structured.text = strip_json_code_fence(structured.text);
    }
    const bool has_tools = !structured.tool_calls.empty();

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
       << ",\"prompt_tokens_details\":{\"cached_tokens\":" << out.cached_prefix_tokens << "}}}";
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
    if (const auto* p = j.find("prompt"); p && p->is_string()) greq.prompt_text = p->as_string();
    if (const auto* mt = j.find("max_tokens"); mt && mt->is_number()) {
        greq.max_tokens = static_cast<uint32_t>(mt->as_int(64));
    }
    if (const auto* t = j.find("temperature"); t && t->is_number()) {
        greq.sampler.temperature = static_cast<float>(t->as_double(0.0));
    }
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

void ApiRouter::handle_embeddings(const HttpRequest& req, HttpResponseWriter& res) {
    auto json_or = parse_json(req.body);
    if (!json_or || !json_or->is_object()) {
        send_json_error(res, 400, "invalid_request_error", "Invalid JSON body");
        return;
    }
    const JsonValue& j = *json_or;

    EmbeddingRequest ereq;
    if (const auto* m = j.find("model"); m && m->is_string()) ereq.model_id = m->as_string();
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

    auto out_or = scheduler_.run_embedding(std::move(ereq));
    if (!out_or) {
        send_json_error(res, 500, "server_error", out_or.status().to_string());
        return;
    }
    const auto& out = *out_or;
    std::ostringstream ss;
    ss << R"({"object":"list","model":")" << json_esc(out.model_id) << R"(","data":[)";
    for (std::size_t i = 0; i < out.embeddings.size(); ++i) {
        if (i > 0) ss << ",";
        ss << R"({"object":"embedding","index":)" << i << R"(,"embedding":[)";
        const auto& vec = out.embeddings[i];
        for (std::size_t d = 0; d < vec.size(); ++d) {
            if (d > 0) ss << ",";
            ss << std::fixed << std::setprecision(6) << vec[d];
        }
        ss << "]}";
    }
    ss << R"(],"usage":{"prompt_tokens":)" << out.prompt_tokens
       << R"(,"total_tokens":)" << out.prompt_tokens << "}}";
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
    if (const auto* mt = j.find("max_tokens"); mt && mt->is_number()) {
        greq.max_tokens = static_cast<uint32_t>(mt->as_int(256));
    } else {
        greq.max_tokens = 256;
    }
    if (const auto* t = j.find("temperature"); t && t->is_number()) {
        greq.sampler.temperature = static_cast<float>(t->as_double(0.0));
    }
    if (const auto* tp = j.find("top_p"); tp && tp->is_number()) {
        greq.sampler.top_p = static_cast<float>(tp->as_double(0.95));
    }
    if (const auto* tk = j.find("top_k"); tk && tk->is_number()) {
        greq.sampler.top_k = static_cast<uint32_t>(tk->as_int(40));
    }
    greq.stop_sequences = parse_stop_list(j.find("stop_sequences"));

    std::string sys_text;
    if (const auto* sys_v = j.find("system")) sys_text = extract_content_text(*sys_v);
    const std::string extra_sys = build_tools_system_instruction(j.find("tools"), true);

    const auto tmpl_info = scheduler_.model_template_info(greq.model_id);
    const auto chat_msgs = extract_chat_messages(sys_text, j.find("messages"), extra_sys);
    const auto rendered = ChatTemplateRenderer::render(
        tmpl_info.chat_template, tmpl_info.arch, chat_msgs, true,
        tmpl_info.bos_token, tmpl_info.eos_token);
    greq.prompt_text = rendered.prompt;
    for (const auto& s : rendered.stop_sequences) greq.stop_sequences.push_back(s);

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
        });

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

        // 3. message_delta -> message_stop
        std::ostringstream end_ev;
        end_ev << "event: message_delta\n"
               << "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"" << sr
               << "\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":" << out_toks << "}}\n\n"
               << "event: message_stop\n"
               << "data: {\"type\":\"message_stop\"}\n\n";
        (void)res.write_sse(end_ev.str());
        return;
    }

    auto out_or = scheduler_.run_generation(std::move(greq));
    if (!out_or) {
        send_json_error(res, 500, "api_error", out_or.status().to_string());
        return;
    }
    const auto& out = *out_or;
    const auto structured = parse_structured_output(out.text, "toolu_" + mid);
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
       << ",\"output_tokens\":" << out.completion_tokens << "}}";
    res.send_response(200, "application/json", ss.str());
}

} // namespace si
