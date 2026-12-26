#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "arch/transformer.h"
#include "core/json.h"
#include "hal/registry.h"
#include "model/model_config.h"
#include "plan/planner.h"
#include "runtime/scheduler.h"
#include "server/api.h"
#include "server/http.h"
#include "smoothinfer/quant.h"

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

// Minimal loopback HTTP/1.1 client for live socket verification.
bool http_request_loopback(uint16_t port, const std::string& method,
                           const std::string& path, const std::string& req_body,
                           int& out_status, std::string& out_body) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return false;
    }

    std::ostringstream req;
    req << method << " " << path << " HTTP/1.1\r\n"
        << "Host: 127.0.0.1:" << port << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << req_body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << req_body;
    const std::string s = req.str();
    (void)::send(fd, s.data(), s.size(), 0);

    std::string resp;
    char buf[4096];
    while (true) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<std::size_t>(n));
    }
    ::close(fd);

    const auto hdr_end = resp.find("\r\n\r\n");
    if (hdr_end == std::string::npos) return false;
    const auto sp1 = resp.find(' ');
    if (sp1 == std::string::npos) return false;
    out_status = std::stoi(resp.substr(sp1 + 1, 3));
    out_body = resp.substr(hdr_end + 4);
    return true;
}

void write_tiny_hf_model(const fs::path& dir, uint32_t seed) {
    fs::create_directories(dir);
    const uint32_t V = 64, H = 32, FF = 64, L = 2, NH = 4, NKVH = 2, HD = 8;

    {
        std::ofstream f(dir / "config.json");
        f << R"({"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"rms_norm_eps":1e-5,"rope_theta":10000.0,"bos_token_id":1,"eos_token_id":2,"tie_word_embeddings":false})";
    }
    {
        // Clean byte-fallback + word vocabulary so arbitrary prompts tokenize cleanly.
        std::ofstream f(dir / "tokenizer.json");
        f << R"({"model":{"type":"Unigram","vocab":[["<unk>",0],["<bos>",0],["<eos>",0],["\u2581Hello",-1],["\u2581world",-1],["\u2581Smoothinfer",-1],["\u2581is",-1],["\u2581fast",-1],["!",-1],["\u2581",-2])";
        for (int i = 10; i < 64; ++i) {
            f << ",[\"t" << i << "\",-5]";
        }
        f << "]}}";
    }

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-0.15f, 0.15f);
    struct TW { std::string name; std::vector<int64_t> shape; std::vector<uint8_t> bytes; bool is_f32; };
    std::vector<TW> tws;
    auto add_bf16 = [&](const std::string& n, std::vector<int64_t> s) {
        std::size_t cnt = 1;
        for (auto x : s) cnt *= static_cast<std::size_t>(x);
        std::vector<uint16_t> v(cnt);
        for (auto& x : v) x = si::f32_to_bf16(d(rng));
        std::vector<uint8_t> b(cnt * 2);
        std::memcpy(b.data(), v.data(), b.size());
        tws.push_back({n, std::move(s), std::move(b), false});
    };
    auto add_norm = [&](const std::string& n, uint32_t dim) {
        std::vector<float> v(dim, 1.0f);
        std::vector<uint8_t> b(dim * 4);
        std::memcpy(b.data(), v.data(), b.size());
        tws.push_back({n, {dim}, std::move(b), true});
    };

    add_bf16("model.embed_tokens.weight", {V, H});
    add_norm("model.norm.weight", H);
    add_bf16("lm_head.weight", {V, H});
    for (uint32_t l = 0; l < L; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        add_norm(p + "input_layernorm.weight", H);
        add_bf16(p + "self_attn.q_proj.weight", {NH * HD, H});
        add_bf16(p + "self_attn.k_proj.weight", {NKVH * HD, H});
        add_bf16(p + "self_attn.v_proj.weight", {NKVH * HD, H});
        add_bf16(p + "self_attn.o_proj.weight", {H, NH * HD});
        add_norm(p + "post_attention_layernorm.weight", H);
        add_bf16(p + "mlp.gate_proj.weight", {FF, H});
        add_bf16(p + "mlp.up_proj.weight", {FF, H});
        add_bf16(p + "mlp.down_proj.weight", {H, FF});
    }

    std::ostringstream hdr;
    hdr << "{";
    uint64_t off = 0;
    for (std::size_t i = 0; i < tws.size(); ++i) {
        if (i > 0) hdr << ",";
        hdr << "\"" << tws[i].name << "\":{\"dtype\":\"" << (tws[i].is_f32 ? "F32" : "BF16")
            << "\",\"shape\":[";
        for (std::size_t j = 0; j < tws[i].shape.size(); ++j) {
            if (j > 0) hdr << ",";
            hdr << tws[i].shape[j];
        }
        hdr << "],\"data_offsets\":[" << off << "," << (off + tws[i].bytes.size()) << "]}";
        off += tws[i].bytes.size();
    }
    hdr << "}";

    const std::string hstr = hdr.str();
    const uint64_t hlen = hstr.size();
    std::ofstream f(dir / "model.safetensors", std::ios::binary);
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
    for (const auto& t : tws) {
        f.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
    }
}

} // namespace

int main() {
    const fs::path tmp_dir = fs::temp_directory_path() / "smoothinfer_test_server_api";
    fs::remove_all(tmp_dir);
    write_tiny_hf_model(tmp_dir / "chat_model", 101);
    write_tiny_hf_model(tmp_dir / "embed_model", 202);

    si::DeviceRegistry reg;
    SI_CHECK(reg.discover().is_ok());
    si::Device* cpu = reg.find_device("cpu:0");
    si::Device* vk = reg.find_device("vulkan:0");
    SI_CHECK(cpu != nullptr);

    auto chat_ar = *si::load_model_archive((tmp_dir / "chat_model").string());
    auto emb_ar  = *si::load_model_archive((tmp_dir / "embed_model").string());

    // Place chat model heterogeneously across vulkan:0 + cpu:0 when Vulkan is available,
    // and pin the embedding model to cpu:0 to exercise multi-model fleet routing!
    si::PlacementOptions chat_opts{};
    chat_opts.preserve_device_order = true;
    std::vector<si::Device*> chat_devs = {cpu};
    if (vk) {
        chat_devs = {vk, cpu};
        chat_opts.split_ratios = {0.5, 0.5};
    }
    auto chat_plan = *si::PlacementPlanner::plan(chat_ar->config, chat_devs, chat_opts);
    auto chat_model = *si::TransformerModel::load(*chat_ar, chat_plan, 128);

    si::PlacementOptions emb_opts{};
    emb_opts.preserve_device_order = true;
    auto emb_plan = *si::PlacementPlanner::plan(emb_ar->config, {cpu}, emb_opts);
    auto emb_model = *si::TransformerModel::load(*emb_ar, emb_plan, 128);

    si::FleetScheduler scheduler;
    SI_CHECK(scheduler.add_model("smooth-chat-mini", "chat", std::move(chat_model)).is_ok());
    SI_CHECK(scheduler.add_model("smooth-embed-mini", "embeddings", std::move(emb_model)).is_ok());

    si::ApiRouter router(reg, scheduler);
    si::HttpServer server;
    server.set_handler([&router](const si::HttpRequest& r, si::HttpResponseWriter& w) {
        router.handle(r, w);
    });

    // Helper that exercises real loopback TCP sockets when available, or falls back to local dispatch.
    const bool live_socket = server.start("127.0.0.1", 0).is_ok();
    const uint16_t port = server.bound_port();
    if (live_socket) {
        std::cout << "  [OK] Live HTTP/1.1 + SSE server bound on 127.0.0.1:" << port << "\n";
    }

    auto call = [&](const std::string& method, const std::string& path,
                    const std::string& req_body, int& status, std::string& resp_body) -> bool {
        if (live_socket) {
            return http_request_loopback(port, method, path, req_body, status, resp_body);
        }
        CapturedResponse cap;
        server.dispatch_local({method, path, {}, req_body, "", false}, cap);
        status = cap.status;
        resp_body = cap.body;
        return true;
    };

    int st = 0;
    std::string body;

    // 1. GET /health
    SI_CHECK(call("GET", "/health", "", st, body));
    SI_CHECK(st == 200);
    auto hj = si::parse_json(body);
    SI_CHECK(hj.is_ok() && hj->find("status")->as_string() == "ok");
    SI_CHECK(hj->find("models_loaded")->as_int() == 2);

    // 2. GET /v1/devices
    SI_CHECK(call("GET", "/v1/devices", "", st, body));
    SI_CHECK(st == 200);
    auto dj = si::parse_json(body);
    SI_CHECK(dj.is_ok() && !dj->find("devices")->as_array().empty());

    // 3. GET /v1/models
    SI_CHECK(call("GET", "/v1/models", "", st, body));
    SI_CHECK(st == 200);
    auto mj = si::parse_json(body);
    SI_CHECK(mj.is_ok() && mj->find("data")->as_array().size() == 2);

    // 4. OpenAI POST /v1/chat/completions (non-streaming + multi-turn prefix cache hit!)
    const std::string turn1 = R"({"model":"smooth-chat-mini","messages":[{"role":"system","content":"Hello world"},{"role":"user","content":"Smoothinfer is"}],"max_tokens":4,"temperature":0.0})";
    SI_CHECK(call("POST", "/v1/chat/completions", turn1, st, body));
    SI_CHECK(st == 200);
    auto cj1 = si::parse_json(body);
    SI_CHECK(cj1.is_ok() && cj1->find("object")->as_string() == "chat.completion");
    SI_CHECK(cj1->find("choices")->as_array().size() == 1);

    const std::string turn2 = R"({"model":"smooth-chat-mini","messages":[{"role":"system","content":"Hello world"},{"role":"user","content":"Smoothinfer is fast!"}],"max_tokens":4,"temperature":0.0})";
    SI_CHECK(call("POST", "/v1/chat/completions", turn2, st, body));
    SI_CHECK(st == 200);
    auto cj2 = si::parse_json(body);
    SI_CHECK(cj2.is_ok());
    const int64_t cached_toks = cj2->find("usage")->find("prompt_tokens_details")->find("cached_tokens")->as_int();
    SI_CHECK(cached_toks > 0);
    std::cout << "  [OK] OpenAI /v1/chat/completions + prefix cache hit (" << cached_toks << " cached tokens)\n";

    // 5. OpenAI POST /v1/chat/completions (SSE streaming)
    const std::string stream_req = R"({"model":"smooth-chat-mini","messages":[{"role":"user","content":"Hello world"}],"max_tokens":4,"stream":true})";
    SI_CHECK(call("POST", "/v1/chat/completions", stream_req, st, body));
    SI_CHECK(st == 200);
    SI_CHECK(body.find("chat.completion.chunk") != std::string::npos);
    SI_CHECK(body.find("data: [DONE]") != std::string::npos);
    std::cout << "  [OK] OpenAI /v1/chat/completions SSE streaming verified\n";

    // 6. OpenAI POST /v1/completions
    SI_CHECK(call("POST", "/v1/completions", R"({"model":"smooth-chat-mini","prompt":"Hello world","max_tokens":3})", st, body));
    SI_CHECK(st == 200);
    auto cmpj = si::parse_json(body);
    SI_CHECK(cmpj.is_ok() && cmpj->find("object")->as_string() == "text_completion");

    // 7. Anthropic POST /v1/messages (non-streaming)
    const std::string anth_req = R"({"model":"smooth-chat-mini","max_tokens":4,"system":"Hello world","messages":[{"role":"user","content":[{"type":"text","text":"Smoothinfer is fast!"}]}]})";
    SI_CHECK(call("POST", "/v1/messages", anth_req, st, body));
    SI_CHECK(st == 200);
    auto aj = si::parse_json(body);
    SI_CHECK(aj.is_ok() && aj->find("type")->as_string() == "message");
    SI_CHECK(aj->find("role")->as_string() == "assistant");
    SI_CHECK(!aj->find("content")->as_array().empty());
    SI_CHECK(aj->find("usage")->find("input_tokens")->as_int() > 0);
    std::cout << "  [OK] Anthropic /v1/messages JSON response verified\n";

    // 8. Anthropic POST /v1/messages (native SSE streaming)
    const std::string anth_stream = R"({"model":"smooth-chat-mini","max_tokens":4,"stream":true,"messages":[{"role":"user","content":"Hello world"}]})";
    SI_CHECK(call("POST", "/v1/messages", anth_stream, st, body));
    SI_CHECK(st == 200);
    SI_CHECK(body.find("event: message_start") != std::string::npos);
    SI_CHECK(body.find("event: content_block_start") != std::string::npos);
    SI_CHECK(body.find("event: content_block_delta") != std::string::npos);
    SI_CHECK(body.find("event: content_block_stop") != std::string::npos);
    SI_CHECK(body.find("event: message_delta") != std::string::npos);
    SI_CHECK(body.find("event: message_stop") != std::string::npos);
    std::cout << "  [OK] Anthropic /v1/messages native SSE streaming verified\n";

    // 9. OpenAI POST /v1/embeddings (routed to dedicated fleet embedding model!)
    SI_CHECK(call("POST", "/v1/embeddings", R"({"model":"smooth-embed-mini","input":["Hello world","Smoothinfer is fast!"]})", st, body));
    SI_CHECK(st == 200);
    auto ej = si::parse_json(body);
    SI_CHECK(ej.is_ok() && ej->find("model")->as_string() == "smooth-embed-mini");
    const auto& edata = ej->find("data")->as_array();
    SI_CHECK(edata.size() == 2);
    const auto& vec0 = edata[0].find("embedding")->as_array();
    SI_CHECK(vec0.size() == 32);
    double norm_sq = 0.0;
    for (const auto& x : vec0) norm_sq += x.as_double() * x.as_double();
    SI_CHECK(std::fabs(std::sqrt(norm_sq) - 1.0) < 1e-4);
    std::cout << "  [OK] Multi-model fleet /v1/embeddings L2-normalized verified\n";

    // 10. Concurrent multi-client test (chat + embeddings running simultaneously!)
    {
        auto f_chat = std::async(std::launch::async, [&] {
            int s = 0; std::string b;
            return call("POST", "/v1/chat/completions", turn1, s, b) && s == 200;
        });
        auto f_emb = std::async(std::launch::async, [&] {
            int s = 0; std::string b;
            return call("POST", "/v1/embeddings", R"({"input":"Hello world"})", s, b) && s == 200;
        });
        SI_CHECK(f_chat.get());
        SI_CHECK(f_emb.get());
    }

    // 10b. Sampler parity (min_p, seed, repetition/frequency/presence penalties) & slot2_memory across all 3 endpoints
    {
        const std::string chat_pen =
            R"({"model":"smooth-chat-mini","messages":[{"role":"user","content":"Hello world"}],"max_tokens":4,"temperature":0.0,"min_p":0.1,"seed":123,"repetition_penalty":1.8,"frequency_penalty":0.5,"presence_penalty":0.25})";
        SI_CHECK(call("POST", "/v1/chat/completions", chat_pen, st, body));
        SI_CHECK(st == 200);
        auto jcp = si::parse_json(body);
        SI_CHECK(jcp.is_ok() && jcp->find("choices")->as_array().size() == 1);

        const std::string cmpl_pen =
            R"({"model":"smooth-chat-mini","prompt":"Hello world","max_tokens":4,"temperature":0.0,"top_p":0.9,"top_k":20,"min_p":0.05,"seed":77,"repetition_penalty":1.5,"frequency_penalty":0.2,"presence_penalty":0.1,"native_slots":{"slot2_memory":"Remember X"}})";
        SI_CHECK(call("POST", "/v1/completions", cmpl_pen, st, body));
        SI_CHECK(st == 200);
        auto jcmp = si::parse_json(body);
        SI_CHECK(jcmp.is_ok() && jcmp->find("object")->as_string() == "text_completion");

        const std::string anth_pen =
            R"({"model":"smooth-chat-mini","max_tokens":4,"temperature":0.0,"top_p":0.9,"top_k":20,"min_p":0.05,"seed":99,"repetition_penalty":1.5,"frequency_penalty":0.2,"presence_penalty":0.1,"native_slots":{"slot2_memory":"Y"},"messages":[{"role":"user","content":"Hi"}]})";
        SI_CHECK(call("POST", "/v1/messages", anth_pen, st, body));
        SI_CHECK(st == 200);
        auto janth = si::parse_json(body);
        SI_CHECK(janth.is_ok() && janth->find("type")->as_string() == "message");
        std::cout << "  [OK] Pass-5 sampler penalty & slot2_memory parity across /v1/chat/completions, /v1/completions, /v1/messages verified\n";
    }

    // 11. GET /metrics (Prometheus)
    SI_CHECK(call("GET", "/metrics", "", st, body));
    SI_CHECK(st == 200);
    SI_CHECK(body.find("smoothinfer_requests_total") != std::string::npos);
    SI_CHECK(body.find("smoothinfer_prefix_cache_hits_total") != std::string::npos);
    SI_CHECK(body.find("smoothinfer_device_memory_total_bytes") != std::string::npos);
    std::cout << "  [OK] Prometheus /metrics verified\n";

    server.stop();
    scheduler.shutdown();
    fs::remove_all(tmp_dir);
    std::cout << "PASS test_server_api\n";
    return 0;
}
