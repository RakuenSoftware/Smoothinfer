#include "server/http.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <sstream>

#include "core/log.h"

namespace si {

namespace {

const char* status_reason(int code) noexcept {
    switch (code) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default:  return "OK";
    }
}

bool send_all(int fd, std::string_view data) {
    std::size_t off = 0;
    while (off < data.size()) {
        const ssize_t n = ::send(fd, data.data() + off, data.size() - off, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        off += static_cast<std::size_t>(n);
    }
    return true;
}

class SocketResponseWriter final : public HttpResponseWriter {
public:
    explicit SocketResponseWriter(int fd) : fd_(fd) {}

    bool send_response(int status_code, std::string_view content_type,
                       std::string_view body) override {
        std::ostringstream hdr;
        hdr << "HTTP/1.1 " << status_code << " " << status_reason(status_code) << "\r\n"
            << "Content-Type: " << content_type << "\r\n"
            << "Content-Length: " << body.size() << "\r\n"
            << "Access-Control-Allow-Origin: *\r\n"
            << "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version\r\n"
            << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            << "Connection: close\r\n\r\n";
        const std::string h = hdr.str();
        return send_all(fd_, h) && (body.empty() || send_all(fd_, body));
    }

    bool begin_sse(int status_code) override {
        std::ostringstream hdr;
        hdr << "HTTP/1.1 " << status_code << " " << status_reason(status_code) << "\r\n"
            << "Content-Type: text/event-stream; charset=utf-8\r\n"
            << "Cache-Control: no-cache\r\n"
            << "Access-Control-Allow-Origin: *\r\n"
            << "Connection: close\r\n\r\n";
        const std::string h = hdr.str();
        return send_all(fd_, h);
    }

    bool write_sse(std::string_view data) override {
        return data.empty() || send_all(fd_, data);
    }

private:
    int fd_ = -1;
};

bool read_http_request(int fd, HttpRequest& out) {
    std::string raw;
    raw.reserve(4096);
    char buf[4096];

    std::size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        raw.append(buf, static_cast<std::size_t>(n));
        header_end = raw.find("\r\n\r\n");
        if (raw.size() > 1024 * 1024) return false;
    }

    const std::string header_part = raw.substr(0, header_end);
    std::istringstream iss(header_part);
    std::string req_line;
    if (!std::getline(iss, req_line)) return false;
    if (!req_line.empty() && req_line.back() == '\r') req_line.pop_back();

    {
        std::istringstream rl(req_line);
        std::string version;
        if (!(rl >> out.method >> out.path >> version)) return false;
        // Strip query string if present.
        if (auto q = out.path.find('?'); q != std::string::npos) {
            out.path.resize(q);
        }
    }

    std::string line;
    std::size_t content_length = 0;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string key = line.substr(0, colon);
        std::transform(key.begin(), key.end(), key.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        std::string val = line.substr(colon + 1);
        while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) val.erase(val.begin());
        if (key == "content-length") {
            content_length = static_cast<std::size_t>(std::stoull(val));
        }
        out.headers.emplace(std::move(key), std::move(val));
    }

    out.body = raw.substr(header_end + 4);
    if (content_length > 64 * 1024 * 1024) return false;
    while (out.body.size() < content_length) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        out.body.append(buf, static_cast<std::size_t>(n));
    }
    if (out.body.size() > content_length) {
        out.body.resize(content_length);
    }
    return true;
}

} // namespace

HttpServer::~HttpServer() { stop(); }

Status HttpServer::start(const std::string& host, uint16_t port) {
    if (running_.load()) return Status::invalid_argument("HttpServer already running");

    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        return Status::io_error("socket() failed: " + std::string(std::strerror(errno)));
    }

    int opt = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (host.empty() || host == "0.0.0.0") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        ::close(fd);
        return Status::invalid_argument("Invalid IPv4 bind address: " + host);
    }

    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        const std::string err = std::strerror(errno);
        ::close(fd);
        return Status::io_error("bind(" + host + ":" + std::to_string(port) + ") failed: " + err);
    }

    if (::listen(fd, 64) != 0) {
        const std::string err = std::strerror(errno);
        ::close(fd);
        return Status::io_error("listen() failed: " + err);
    }

    sockaddr_in bound{};
    socklen_t blen = sizeof(bound);
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
        bound_port_ = ntohs(bound.sin_port);
    } else {
        bound_port_ = port;
    }

    listen_fd_ = fd;
    running_.store(true, std::memory_order_release);
    accept_thread_ = std::thread([this] { accept_loop(); });
    SI_LOG_INFO("Smoothinfer HTTP/SSE server listening on http://%s:%u",
                host.empty() ? "0.0.0.0" : host.c_str(), bound_port_);
    return Status::ok();
}

void HttpServer::stop() {
    if (!running_.exchange(false)) return;
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }
}

void HttpServer::wait() {
    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }
}

void HttpServer::dispatch_local(const HttpRequest& req, HttpResponseWriter& writer) const {
    if (handler_) {
        handler_(req, writer);
    } else {
        writer.send_response(500, "application/json", R"({"error":"No HTTP handler registered"})");
    }
}

void HttpServer::accept_loop() {
    while (running_.load(std::memory_order_acquire)) {
        pollfd pfd{};
        pfd.fd = listen_fd_;
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1, 100);
        if (pr <= 0) continue;

        sockaddr_in peer{};
        socklen_t plen = sizeof(peer);
        int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&peer), &plen);
        if (cfd < 0) continue;

        std::thread([this, cfd] {
            handle_client(cfd);
            ::close(cfd);
        }).detach();
    }
}

void HttpServer::handle_client(int client_fd) {
    HttpRequest req;
    if (!read_http_request(client_fd, req)) return;

    SocketResponseWriter writer(client_fd);
    if (req.method == "OPTIONS") {
        writer.send_response(204, "text/plain", "");
        return;
    }
    dispatch_local(req, writer);
}

} // namespace si
