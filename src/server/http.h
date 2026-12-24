#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <thread>

#include "smoothinfer/status.h"

namespace si {

struct HttpRequest {
    std::string method;
    std::string path;
    std::map<std::string, std::string> headers;  // Lowercase keys
    std::string body;
};

class HttpResponseWriter {
public:
    virtual ~HttpResponseWriter() = default;

    // Sends a complete non-streaming HTTP response.
    virtual bool send_response(int status_code, std::string_view content_type,
                               std::string_view body) = 0;

    // Starts a streaming SSE response (`text/event-stream`).
    virtual bool begin_sse(int status_code = 200) = 0;

    // Writes a chunk to an active SSE stream; returns false if the client disconnected.
    virtual bool write_sse(std::string_view data) = 0;
};

using HttpHandler = std::function<void(const HttpRequest&, HttpResponseWriter&)>;

// Lightweight POSIX HTTP/1.1 + SSE server (zero external dependencies).
class HttpServer {
public:
    HttpServer() = default;
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    void set_handler(HttpHandler handler) { handler_ = std::move(handler); }

    // Binds to host:port (port == 0 picks an ephemeral OS port) and begins listening.
    Status start(const std::string& host, uint16_t port);
    void stop();

    // Blocks until stop() is called.
    void wait();

    uint16_t bound_port() const noexcept { return bound_port_; }
    bool running() const noexcept { return running_.load(std::memory_order_relaxed); }

    // In-process dispatch helper (used for deterministic unit tests without sockets).
    void dispatch_local(const HttpRequest& req, HttpResponseWriter& writer) const;

private:
    void accept_loop();
    void handle_client(int client_fd);

    HttpHandler handler_;
    int listen_fd_ = -1;
    uint16_t bound_port_ = 0;
    std::atomic<bool> running_{false};
    std::thread accept_thread_;
};

} // namespace si
