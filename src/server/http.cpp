#include "server/http.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <utility>
#include <vector>

#include "core/log.h"

namespace si {

namespace {

constexpr int kKeepAliveIdleTimeoutMs = 60000;
constexpr std::size_t kMaxHeaderBytes = 1024 * 1024;
constexpr std::size_t kMaxBodyBytes = 64 * 1024 * 1024;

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

std::string to_lower_copy(std::string_view s) {
    std::string out(s);
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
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
    SocketResponseWriter(int fd, bool keep_alive)
        : fd_(fd), keep_alive_(keep_alive) {}

    void set_header(std::string key, std::string value) override {
        extra_headers_.emplace_back(std::move(key), std::move(value));
    }

    bool send_response(int status_code, std::string_view content_type,
                       std::string_view body) override {
        std::ostringstream hdr;
        hdr << "HTTP/1.1 " << status_code << " " << status_reason(status_code) << "\r\n"
            << "Content-Type: " << content_type << "\r\n"
            << "Content-Length: " << body.size() << "\r\n"
            << "Access-Control-Allow-Origin: *\r\n"
            << "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, x-aimee-session-id\r\n"
            << "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n";
        for (const auto& [k, v] : extra_headers_) {
            hdr << k << ": " << v << "\r\n";
        }
        hdr << "Connection: " << (keep_alive_ ? "keep-alive" : "close") << "\r\n";
        if (keep_alive_) {
            hdr << "Keep-Alive: timeout=60\r\n";
        }
        hdr << "\r\n";
        const std::string h = hdr.str();
        const bool ok = send_all(fd_, h) && (body.empty() || send_all(fd_, body));
        if (!ok) broken_ = true;
        return ok;
    }

    bool begin_sse(int status_code) override {
        sse_active_ = true;
        sse_chunked_ = keep_alive_;
        std::ostringstream hdr;
        hdr << "HTTP/1.1 " << status_code << " " << status_reason(status_code) << "\r\n"
            << "Content-Type: text/event-stream; charset=utf-8\r\n"
            << "Cache-Control: no-cache\r\n"
            << "X-Accel-Buffering: no\r\n"
            << "Access-Control-Allow-Origin: *\r\n";
        for (const auto& [k, v] : extra_headers_) {
            hdr << k << ": " << v << "\r\n";
        }
        if (sse_chunked_) {
            hdr << "Transfer-Encoding: chunked\r\n"
                << "Connection: keep-alive\r\n"
                << "Keep-Alive: timeout=60\r\n\r\n";
        } else {
            hdr << "Connection: close\r\n\r\n";
        }
        const std::string h = hdr.str();
        const bool ok = send_all(fd_, h);
        if (!ok) broken_ = true;
        return ok;
    }

    bool write_sse(std::string_view data) override {
        if (data.empty()) return true;
        if (!sse_chunked_) {
            const bool ok = send_all(fd_, data);
            if (!ok) broken_ = true;
            return ok;
        }
        char prefix[32];
        const int plen = std::snprintf(prefix, sizeof(prefix), "%zx\r\n", data.size());
        const bool ok = send_all(fd_, std::string_view(prefix, static_cast<std::size_t>(plen))) &&
                        send_all(fd_, data) &&
                        send_all(fd_, "\r\n");
        if (!ok) broken_ = true;
        return ok;
    }

    bool end_sse() override {
        if (!sse_active_ || sse_ended_) return !broken_;
        sse_ended_ = true;
        if (sse_chunked_ && !broken_) {
            if (!send_all(fd_, "0\r\n\r\n")) {
                broken_ = true;
                return false;
            }
        }
        return !broken_;
    }

    bool can_keep_alive() const noexcept {
        if (!keep_alive_ || broken_) return false;
        if (sse_active_ && !sse_chunked_) return false;
        return true;
    }

private:
    int fd_ = -1;
    bool keep_alive_ = false;
    bool sse_active_ = false;
    bool sse_chunked_ = false;
    bool sse_ended_ = false;
    bool broken_ = false;
    std::vector<std::pair<std::string, std::string>> extra_headers_;
};

// Reads a single HTTP/1.1 request from fd using a persistent connection read buffer
// so pipelined / keep-alive bytes after the current request are preserved cleanly.
bool read_http_request(int fd, std::string& read_buf, const std::atomic<bool>& running,
                       int idle_timeout_ms, HttpRequest& out) {
    out = HttpRequest{};
    char tmp[4096];

    auto recv_more = [&](int timeout_ms) -> ssize_t {
        int waited = 0;
        while (running.load(std::memory_order_acquire)) {
            const int slice = std::min(250, std::max(1, timeout_ms - waited));
            pollfd pfd{};
            pfd.fd = fd;
            pfd.events = POLLIN;
            const int pr = ::poll(&pfd, 1, slice);
            if (pr > 0) {
                const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n < 0 && errno == EINTR) continue;
                return n;
            }
            if (pr < 0) {
                if (errno == EINTR) continue;
                return -1;
            }
            waited += slice;
            if (waited >= timeout_ms) return 0;
        }
        return 0;
    };

    std::size_t header_end = read_buf.find("\r\n\r\n");
    while (header_end == std::string::npos) {
        const ssize_t n = recv_more(idle_timeout_ms);
        if (n <= 0) return false;
        read_buf.append(tmp, static_cast<std::size_t>(n));
        header_end = read_buf.find("\r\n\r\n");
        if (read_buf.size() > kMaxHeaderBytes) return false;
    }

    const std::string header_part = read_buf.substr(0, header_end);
    read_buf.erase(0, header_end + 4);

    std::istringstream iss(header_part);
    std::string req_line;
    if (!std::getline(iss, req_line)) return false;
    if (!req_line.empty() && req_line.back() == '\r') req_line.pop_back();

    std::string version;
    {
        std::istringstream rl(req_line);
        if (!(rl >> out.method >> out.path >> version)) return false;
        if (auto q = out.path.find('?'); q != std::string::npos) {
            out.query = out.path.substr(q + 1);
            out.path.resize(q);
        }
    }

    std::string line;
    std::size_t content_length = 0;
    bool chunked_req = false;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string key = to_lower_copy(std::string_view(line).substr(0, colon));
        std::string val = line.substr(colon + 1);
        while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) val.erase(val.begin());
        if (key == "content-length") {
            try {
                content_length = static_cast<std::size_t>(std::stoull(val));
            } catch (...) {
                return false;
            }
        } else if (key == "transfer-encoding") {
            if (to_lower_copy(val).find("chunked") != std::string::npos) {
                chunked_req = true;
            }
        }
        out.headers[std::move(key)] = std::move(val);
    }

    // Determine HTTP/1.1 persistent keep-alive semantics
    const bool is_http11 = (version == "HTTP/1.1");
    out.keep_alive = is_http11;
    if (auto it = out.headers.find("connection"); it != out.headers.end()) {
        const std::string conn = to_lower_copy(it->second);
        if (conn.find("close") != std::string::npos) {
            out.keep_alive = false;
        } else if (conn.find("keep-alive") != std::string::npos) {
            out.keep_alive = true;
        }
    }

    if (chunked_req) {
        // Parse HTTP/1.1 chunked request body
        while (true) {
            std::size_t line_end = read_buf.find("\r\n");
            while (line_end == std::string::npos) {
                const ssize_t n = recv_more(30000);
                if (n <= 0) return false;
                read_buf.append(tmp, static_cast<std::size_t>(n));
                line_end = read_buf.find("\r\n");
                if (read_buf.size() > kMaxBodyBytes) return false;
            }
            const std::string sz_line = read_buf.substr(0, line_end);
            read_buf.erase(0, line_end + 2);
            std::size_t chunk_sz = 0;
            try {
                chunk_sz = static_cast<std::size_t>(std::stoull(sz_line, nullptr, 16));
            } catch (...) {
                return false;
            }
            if (chunk_sz == 0) {
                // Consume trailing CRLF after last chunk
                while (read_buf.size() < 2) {
                    const ssize_t n = recv_more(5000);
                    if (n <= 0) break;
                    read_buf.append(tmp, static_cast<std::size_t>(n));
                }
                if (read_buf.size() >= 2 && read_buf[0] == '\r' && read_buf[1] == '\n') {
                    read_buf.erase(0, 2);
                }
                break;
            }
            if (out.body.size() + chunk_sz > kMaxBodyBytes) return false;
            while (read_buf.size() < chunk_sz + 2) {
                const ssize_t n = recv_more(30000);
                if (n <= 0) return false;
                read_buf.append(tmp, static_cast<std::size_t>(n));
            }
            out.body.append(read_buf, 0, chunk_sz);
            read_buf.erase(0, chunk_sz + 2);
        }
        return true;
    }

    if (content_length > kMaxBodyBytes) return false;
    while (read_buf.size() < content_length) {
        const ssize_t n = recv_more(30000);
        if (n <= 0) return false;
        read_buf.append(tmp, static_cast<std::size_t>(n));
    }
    if (content_length > 0) {
        out.body.assign(read_buf, 0, content_length);
        read_buf.erase(0, content_length);
    }
    return true;
}

} // namespace

HttpServer::~HttpServer() { stop(); }

void HttpServer::ensure_accept_thread() {
    if (!running_.exchange(true, std::memory_order_acq_rel)) {
        accept_thread_ = std::thread([this] { accept_loop(); });
    }
}

Status HttpServer::start(const std::string& host, uint16_t port) {
    if (listen_fd_ >= 0) return Status::invalid_argument("HttpServer TCP listener already running");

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

    if (::listen(fd, 128) != 0) {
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
    ensure_accept_thread();
    SI_LOG_INFO("Smoothinfer HTTP/SSE server listening on http://%s:%u (TCP_NODELAY + keep-alive)",
                host.empty() ? "0.0.0.0" : host.c_str(), bound_port_);
    return Status::ok();
}

Status HttpServer::start_unix(const std::string& socket_path) {
    if (socket_path.empty()) {
        return Status::invalid_argument("Unix socket path must not be empty");
    }
    if (unix_listen_fd_ >= 0) {
        return Status::invalid_argument("HttpServer Unix socket listener already running");
    }

    sockaddr_un addr{};
    if (socket_path.size() >= sizeof(addr.sun_path)) {
        return Status::invalid_argument("Unix socket path too long: " + socket_path);
    }

    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {
        return Status::io_error("socket(AF_UNIX) failed: " + std::string(std::strerror(errno)));
    }

    (void)::unlink(socket_path.c_str());
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, socket_path.c_str(), sizeof(addr.sun_path) - 1);

    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        const std::string err = std::strerror(errno);
        ::close(fd);
        return Status::io_error("bind(unix://" + socket_path + ") failed: " + err);
    }
    (void)::chmod(socket_path.c_str(), 0600);

    if (::listen(fd, 128) != 0) {
        const std::string err = std::strerror(errno);
        ::close(fd);
        (void)::unlink(socket_path.c_str());
        return Status::io_error("listen(unix) failed: " + err);
    }

    unix_listen_fd_ = fd;
    unix_path_ = socket_path;
    ensure_accept_thread();
    SI_LOG_INFO("Smoothinfer Unix Domain Socket server listening on unix://%s (keep-alive)",
                unix_path_.c_str());
    return Status::ok();
}

void HttpServer::stop() {
    if (!running_.exchange(false)) return;
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (unix_listen_fd_ >= 0) {
        ::shutdown(unix_listen_fd_, SHUT_RDWR);
        ::close(unix_listen_fd_);
        unix_listen_fd_ = -1;
    }
    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }
    // Wait for any active keep-alive client threads to notice running_ == false and exit.
    for (int i = 0; i < 200 && active_clients_.load(std::memory_order_acquire) > 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (!unix_path_.empty()) {
        (void)::unlink(unix_path_.c_str());
        unix_path_.clear();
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
        pollfd pfds[2]{};
        nfds_t nfds = 0;
        if (listen_fd_ >= 0) {
            pfds[nfds].fd = listen_fd_;
            pfds[nfds].events = POLLIN;
            ++nfds;
        }
        if (unix_listen_fd_ >= 0) {
            pfds[nfds].fd = unix_listen_fd_;
            pfds[nfds].events = POLLIN;
            ++nfds;
        }
        if (nfds == 0) break;

        const int pr = ::poll(pfds, nfds, 100);
        if (pr <= 0) continue;

        for (nfds_t i = 0; i < nfds; ++i) {
            if (!(pfds[i].revents & POLLIN)) continue;
            const bool is_tcp = (pfds[i].fd == listen_fd_);
            int cfd = ::accept(pfds[i].fd, nullptr, nullptr);
            if (cfd < 0) continue;

            if (is_tcp) {
                int one = 1;
                (void)::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                (void)::setsockopt(cfd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
            }

            active_clients_.fetch_add(1, std::memory_order_acq_rel);
            std::thread([this, cfd] {
                handle_client(cfd);
                ::close(cfd);
                active_clients_.fetch_sub(1, std::memory_order_acq_rel);
            }).detach();
        }
    }
}

void HttpServer::handle_client(int client_fd) {
    std::string read_buf;
    read_buf.reserve(4096);

    while (running_.load(std::memory_order_acquire)) {
        HttpRequest req;
        if (!read_http_request(client_fd, read_buf, running_, kKeepAliveIdleTimeoutMs, req)) {
            return;
        }

        SocketResponseWriter writer(client_fd, req.keep_alive);
        if (req.method == "OPTIONS") {
            writer.send_response(204, "text/plain", "");
        } else {
            dispatch_local(req, writer);
            (void)writer.end_sse();
        }

        if (!writer.can_keep_alive()) {
            return;
        }
    }
}

} // namespace si
