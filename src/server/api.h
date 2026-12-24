#pragma once

#include <atomic>
#include <string>

#include "hal/registry.h"
#include "runtime/scheduler.h"
#include "server/http.h"

namespace si {

// Implements OpenAI (/v1/chat/completions, /v1/completions, /v1/embeddings, /v1/models),
// Anthropic (/v1/messages), and Operations (/health, /metrics, /v1/devices) endpoints.
class ApiRouter {
public:
    ApiRouter(const DeviceRegistry& registry, FleetScheduler& scheduler);

    void handle(const HttpRequest& req, HttpResponseWriter& res);

private:
    void handle_health(HttpResponseWriter& res);
    void handle_devices(HttpResponseWriter& res);
    void handle_models(HttpResponseWriter& res);
    void handle_metrics(HttpResponseWriter& res);
    void handle_chat_completions(const HttpRequest& req, HttpResponseWriter& res);
    void handle_completions(const HttpRequest& req, HttpResponseWriter& res);
    void handle_embeddings(const HttpRequest& req, HttpResponseWriter& res);
    void handle_anthropic_messages(const HttpRequest& req, HttpResponseWriter& res);

    std::string next_request_id(const char* prefix);

    const DeviceRegistry& registry_;
    FleetScheduler& scheduler_;
    std::atomic<uint64_t> req_seq_{1};
};

} // namespace si
