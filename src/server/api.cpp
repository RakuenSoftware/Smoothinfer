#include "server/api.h"

#include <chrono>
#include <iomanip>
#include <sstream>
#include <vector>

#include "comm/transfer.h"
#include "core/json.h"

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
                if (const auto* t = block.find("text"); t && t->is_string()) {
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

std::string render_chat_prompt(const std::string& system_prompt, const JsonValue* messages) {
    std::ostringstream ss;
    if (!system_prompt.empty()) {
        ss << "<|im_start|>system\n" << system_prompt << "<|im_end|>\n";
    }
    if (messages && messages->is_array()) {
        for (const auto& m : messages->as_array()) {
            if (!m.is_object()) continue;
            const auto* role_v = m.find("role");
            const auto* content_v = m.find("content");
            const std::string role = role_v ? role_v->as_string() : "user";
            const std::string text = content_v ? extract_content_text(*content_v) : "";
            ss << "<|im_start|>" << role << "\n" << text << "<|im_end|>\n";
        }
    }
    ss << "<|im_start|>assistant\n";
    return ss.str();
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

std::string openai_finish_reason(const std::string& r) {
    if (r == "length") return "length";
    return "stop";
}

std::string anthropic_stop_reason(const std::string& r) {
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
    greq.stop_sequences.push_back("<|im_end|>");
    greq.prompt_text = render_chat_prompt("", j.find("messages"));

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
        greq.on_delta = [&](const std::string& piece, int32_t) -> bool {
            std::ostringstream chunk;
            chunk << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                  << created << ",\"model\":\"" << json_esc(model_label)
                  << "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" << json_esc(piece)
                  << "\"},\"finish_reason\":null}]}\n\n";
            return res.write_sse(chunk.str());
        };
        auto out_or = scheduler_.run_generation(std::move(greq));
        const std::string fin = out_or ? openai_finish_reason(out_or->stop_reason) : "stop";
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
    std::ostringstream ss;
    ss << "{\"id\":\"" << cid << "\",\"object\":\"chat.completion\",\"created\":" << created
       << ",\"model\":\"" << json_esc(out.model_id)
       << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
       << json_esc(out.text) << "\"},\"finish_reason\":\"" << openai_finish_reason(out.stop_reason)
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
        const std::string fin = out_or ? openai_finish_reason(out_or->stop_reason) : "stop";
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
       << "\",\"finish_reason\":\"" << openai_finish_reason(out.stop_reason)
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
    greq.stop_sequences.push_back("<|im_end|>");

    std::string sys_text;
    if (const auto* sys_v = j.find("system")) sys_text = extract_content_text(*sys_v);
    greq.prompt_text = render_chat_prompt(sys_text, j.find("messages"));

    const bool stream = j.find("stream") && j.find("stream")->as_bool(false);
    const std::string mid = next_request_id("msg");

    if (stream) {
        if (!res.begin_sse(200)) return;
        const std::string model_label = greq.model_id.empty() ? "default" : greq.model_id;

        // 1. message_start + content_block_start (index 0, type text)
        {
            std::ostringstream ev;
            ev << "event: message_start\n"
               << "data: {\"type\":\"message_start\",\"message\":{\"id\":\"" << mid
               << "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\""
               << json_esc(model_label)
               << "\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,"
                  "\"usage\":{\"input_tokens\":0,\"output_tokens\":0}}}\n\n"
               << "event: content_block_start\n"
               << "data: {\"type\":\"content_block_start\",\"index\":0,"
                  "\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n";
            if (!res.write_sse(ev.str())) return;
        }

        // 2. Stream content_block_delta events
        greq.on_delta = [&](const std::string& piece, int32_t) -> bool {
            std::ostringstream ev;
            ev << "event: content_block_delta\n"
               << "data: {\"type\":\"content_block_delta\",\"index\":0,"
                  "\"delta\":{\"type\":\"text_delta\",\"text\":\"" << json_esc(piece) << "\"}}\n\n";
            return res.write_sse(ev.str());
        };

        auto out_or = scheduler_.run_generation(std::move(greq));
        const std::string sr = out_or ? anthropic_stop_reason(out_or->stop_reason) : "end_turn";
        const uint32_t out_toks = out_or ? out_or->completion_tokens : 0;

        // 3. content_block_stop -> message_delta -> message_stop
        std::ostringstream end_ev;
        end_ev << "event: content_block_stop\n"
               << "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n"
               << "event: message_delta\n"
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

    // Support optional <think>...</think> split into Anthropic thinking + text blocks!
    std::string thinking_text;
    std::string answer_text = out.text;
    const auto ts = out.text.find("<think>");
    const auto te = out.text.find("</think>");
    if (ts != std::string::npos && te != std::string::npos && te > ts + 7) {
        thinking_text = out.text.substr(ts + 7, te - (ts + 7));
        answer_text = out.text.substr(te + 8);
    }

    std::ostringstream ss;
    ss << "{\"id\":\"" << mid << "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\""
       << json_esc(out.model_id) << "\",\"content\":[";
    bool first_blk = true;
    if (!thinking_text.empty()) {
        ss << "{\"type\":\"thinking\",\"thinking\":\"" << json_esc(thinking_text) << "\"}";
        first_blk = false;
    }
    if (!first_blk) ss << ",";
    ss << "{\"type\":\"text\",\"text\":\"" << json_esc(answer_text) << "\"}],\"stop_reason\":\""
       << anthropic_stop_reason(out.stop_reason) << "\",\"stop_sequence\":";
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
