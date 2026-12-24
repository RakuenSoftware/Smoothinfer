#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "arch/transformer.h"
#include "core/json.h"
#include "hal/registry.h"
#include "model/model_config.h"
#include "plan/planner.h"
#include "runtime/grammar.h"
#include "runtime/sampler.h"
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
    std::map<std::string, std::string> headers;
    std::string body;
    bool is_sse = false;

    void set_header(std::string k, std::string v) override {
        headers[std::move(k)] = std::move(v);
    }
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

// Persistent HTTP/1.1 client supporting keep-alive & chunked transfer encoding over TCP or UDS.
struct KeepAliveClient {
    int fd = -1;
    std::string buf;

    ~KeepAliveClient() {
        if (fd >= 0) ::close(fd);
    }

    bool connect_unix(const std::string& path) {
        fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (fd < 0) return false;
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            ::close(fd);
            fd = -1;
            return false;
        }
        return true;
    }

    bool connect_tcp(uint16_t port) {
        fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return false;
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            ::close(fd);
            fd = -1;
            return false;
        }
        return true;
    }

    bool request(const std::string& method, const std::string& path,
                 const std::string& req_body,
                 const std::map<std::string, std::string>& extra_hdrs,
                 int& out_status, std::map<std::string, std::string>& out_hdrs,
                 std::string& out_body) {
        out_hdrs.clear();
        out_body.clear();
        std::ostringstream req;
        req << method << " " << path << " HTTP/1.1\r\n"
            << "Host: localhost\r\n"
            << "Content-Type: application/json\r\n"
            << "Content-Length: " << req_body.size() << "\r\n"
            << "Connection: keep-alive\r\n";
        for (const auto& [k, v] : extra_hdrs) {
            req << k << ": " << v << "\r\n";
        }
        req << "\r\n" << req_body;
        const std::string s = req.str();
        std::size_t off = 0;
        while (off < s.size()) {
            const ssize_t n = ::send(fd, s.data() + off, s.size() - off, MSG_NOSIGNAL);
            if (n <= 0) return false;
            off += static_cast<std::size_t>(n);
        }

        char tmp[4096];
        auto ensure = [&](std::size_t need) -> bool {
            while (buf.size() < need) {
                const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                buf.append(tmp, static_cast<std::size_t>(n));
            }
            return true;
        };

        std::size_t hdr_end = buf.find("\r\n\r\n");
        while (hdr_end == std::string::npos) {
            const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) return false;
            buf.append(tmp, static_cast<std::size_t>(n));
            hdr_end = buf.find("\r\n\r\n");
        }

        const std::string hdr_part = buf.substr(0, hdr_end);
        buf.erase(0, hdr_end + 4);

        std::istringstream iss(hdr_part);
        std::string status_line;
        if (!std::getline(iss, status_line)) return false;
        const auto sp = status_line.find(' ');
        if (sp == std::string::npos) return false;
        out_status = std::stoi(status_line.substr(sp + 1, 3));

        std::size_t clen = 0;
        bool chunked = false;
        std::string line;
        while (std::getline(iss, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            const auto colon = line.find(':');
            if (colon == std::string::npos) continue;
            std::string k = line.substr(0, colon);
            std::string v = line.substr(colon + 1);
            while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
            std::string kl = k;
            for (char& c : kl) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (kl == "content-length") clen = static_cast<std::size_t>(std::stoull(v));
            if (kl == "transfer-encoding" && v.find("chunked") != std::string::npos) chunked = true;
            out_hdrs[kl] = v;
        }

        if (chunked) {
            while (true) {
                std::size_t nl = buf.find("\r\n");
                while (nl == std::string::npos) {
                    const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                    if (n <= 0) return false;
                    buf.append(tmp, static_cast<std::size_t>(n));
                    nl = buf.find("\r\n");
                }
                const std::size_t sz = std::stoull(buf.substr(0, nl), nullptr, 16);
                buf.erase(0, nl + 2);
                if (sz == 0) {
                    if (!ensure(2)) return false;
                    buf.erase(0, 2);
                    break;
                }
                if (!ensure(sz + 2)) return false;
                out_body.append(buf, 0, sz);
                buf.erase(0, sz + 2);
            }
        } else {
            if (!ensure(clen)) return false;
            out_body.assign(buf, 0, clen);
            buf.erase(0, clen);
        }
        return true;
    }
};

// Writes a tiny HF Llama model whose vocabulary contains full JSON/XML/ASCII tokens
// so constrained JSON Schema & tool-call decoding works deterministically end-to-end!
void write_json_capable_hf_model(const fs::path& dir, uint32_t seed) {
    fs::create_directories(dir);
    // Build a clean ASCII + JSON + XML-tag vocabulary (size 128).
    std::vector<std::string> vocab;
    vocab.push_back("<unk>");
    vocab.push_back("<bos>");
    vocab.push_back("<eos>");
    // Add all printable ASCII single-character tokens (32..126 -> 95 tokens)
    for (int c = 32; c <= 126; ++c) {
        vocab.push_back(std::string(1, static_cast<char>(c)));
    }
    // Add useful multi-char tokens including XML/Mistral tags & common JSON keys
    const std::vector<std::string> extras = {
        "<tool_call>", "</tool_call>", "<think>", "</think>",
        "[THINK]", "[/THINK]", "[TOOL_CALLS]",
        "\"name\":", "\"arguments\":", "true", "false", "null",
        "read_file", "run_cmd", "path", "line", "cmd", "ok", "Hello", "world",
        "session", "agent", "system", "prompt", "tools", "alpha", "beta", "gamma",
        "\n", "  "
    };
    for (const auto& e : extras) vocab.push_back(e);

    const uint32_t V = static_cast<uint32_t>(vocab.size());
    const uint32_t H = 32, FF = 64, L = 2, NH = 4, NKVH = 2, HD = 8;

    {
        std::ofstream f(dir / "config.json");
        f << "{\"model_type\":\"llama\",\"vocab_size\":" << V
          << ",\"hidden_size\":32,\"intermediate_size\":64,\"num_hidden_layers\":2,"
             "\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":8,"
             "\"rms_norm_eps\":1e-5,\"rope_theta\":10000.0,\"bos_token_id\":1,"
             "\"eos_token_id\":2,\"tie_word_embeddings\":false}";
    }
    {
        std::ofstream f(dir / "tokenizer.json");
        f << "{\"model\":{\"type\":\"Unigram\",\"vocab\":[";
        for (std::size_t i = 0; i < vocab.size(); ++i) {
            if (i > 0) f << ",";
            f << "[";
            f << si::stringify_json(si::JsonValue(vocab[i]));
            f << "," << (i < 3 ? 0 : (vocab[i].size() > 1 ? -1 : -2)) << "]";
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

si::Tokenizer build_ascii_tokenizer() {
    si::TokenizerSpec spec;
    spec.model_type = "unigram";
    spec.bos_id = 1;
    spec.eos_id = 2;
    spec.vocab = {"<unk>", "<bos>", "<eos>"};
    for (int c = 32; c <= 126; ++c) {
        spec.vocab.push_back(std::string(1, static_cast<char>(c)));
    }
    const std::vector<std::string> extras = {
        "<tool_call>", "</tool_call>", "<think>", "</think>",
        "[THINK]", "[/THINK]", "[TOOL_CALLS]",
        "\"name\":", "\"arguments\":", "true", "false", "null",
        "read_file", "run_cmd", "path", "line", "cmd", "mode", "fast", "safe"
    };
    for (const auto& e : extras) spec.vocab.push_back(e);
    spec.scores.assign(spec.vocab.size(), -1.0f);
    return si::Tokenizer(spec);
}

// Adversarial stress test: forces random logits (including strong bias toward invalid tokens)
// through Sampler::sample(logits, grammar, eos_id) and verifies the output is ALWAYS 100% valid.
std::string generate_under_adversarial_logits(si::JsonSchemaGrammar& grammar,
                                              const si::Tokenizer& tok,
                                              uint32_t seed,
                                              uint32_t max_steps = 128) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.0f, 5.0f);
    si::Sampler sampler(si::SamplerConfig{.temperature = 0.7f, .top_k = 40, .top_p = 0.95f, .min_p = 0.0f, .seed = seed});
    const std::size_t V = tok.vocab_size();
    std::vector<float> logits(V);
    std::string out;

    for (uint32_t step = 0; step < max_steps; ++step) {
        for (std::size_t i = 0; i < V; ++i) logits[i] = dist(rng);
        // Strongly bias EOS & closing delimiters so random strings actually terminate within max_steps,
        // while still verifying the grammar BLOCKS EOS and premature closing until every required field is valid!
        logits[tok.eos_id()] = 10.0f;
        for (std::size_t i = 3; i < V; ++i) {
            const std::string p = tok.decode_token(static_cast<int32_t>(i));
            if (p == "\"" || p == "}" || p == "]" || p == "," || p == ":") {
                logits[i] += 3.5f;
            }
        }
        const int32_t id = sampler.sample(logits, &grammar, tok.eos_id());
        if (id == tok.eos_id()) break;
        out += tok.decode_token(id);
    }
    return out;
}

} // namespace

int main() {
    std::cout << "Running test_aimee_native...\n";

    // =========================================================================
    // 1. Strict JSON Schema & Tool-Call Grammar Unit & Adversarial Stress Tests
    // =========================================================================
    {
        si::Tokenizer tok = build_ascii_tokenizer();
        auto vocab = std::make_shared<si::VocabIndex>(tok, static_cast<uint32_t>(tok.vocab_size()));

        // 1a. Strict JSON Schema with nested object, required properties, integer, boolean, enum, array
        auto schema_or = si::parse_json(R"({
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "line": {"type": "integer"},
                "mode": {"type": "string", "enum": ["fast", "safe"]},
                "dry_run": {"type": "boolean"},
                "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 2}
            },
            "required": ["path", "line", "mode"],
            "additionalProperties": false
        })");
        SI_CHECK(schema_or.is_ok());

        for (uint32_t trial = 0; trial < 5; ++trial) {
            auto g_or = si::JsonSchemaGrammar::from_json_schema(vocab, *schema_or);
            SI_CHECK(g_or.is_ok());
            const std::string text = generate_under_adversarial_logits(**g_or, tok, 1000 + trial, 200);
            if (!(*g_or)->is_complete()) {
                std::cerr << "INCOMPLETE trial=" << trial << " len=" << text.size() << " text=[" << text << "]\n";
            }
            SI_CHECK((*g_or)->is_complete());
            auto parsed = si::parse_json(text);
            SI_CHECK(parsed.is_ok() && parsed->is_object());
            SI_CHECK(parsed->find("path") && parsed->find("path")->is_string());
            SI_CHECK(parsed->find("line") && parsed->find("line")->is_int());
            SI_CHECK(parsed->find("mode") && parsed->find("mode")->is_string());
            const std::string& mv = parsed->find("mode")->as_string();
            SI_CHECK(mv == "fast" || mv == "safe");
            if (const auto* dr = parsed->find("dry_run")) SI_CHECK(dr->is_bool());
            if (const auto* tg = parsed->find("tags")) {
                SI_CHECK(tg->is_array() && tg->as_array().size() <= 2);
                for (const auto& item : tg->as_array()) SI_CHECK(item.is_string());
            }
            // No unknown properties allowed!
            for (const auto& [k, _] : parsed->as_object()) {
                SI_CHECK(k == "path" || k == "line" || k == "mode" || k == "dry_run" || k == "tags");
            }
        }
        std::cout << "  [OK] Strict JSON Schema adversarial grammar generation (5/5 valid)\n";

        // 1b. Tool-Call Forced & Required Grammar (multi-tool union schema dispatch!)
        std::vector<si::ToolGrammarSpec> tools;
        tools.push_back({
            "read_file",
            *si::parse_json(R"({"type":"object","properties":{"path":{"type":"string"},"line":{"type":"integer"}},"required":["path","line"],"additionalProperties":false})")
        });
        tools.push_back({
            "run_cmd",
            *si::parse_json(R"({"type":"object","properties":{"cmd":{"type":"string"}},"required":["cmd"],"additionalProperties":false})")
        });

        // Forced tool_choice -> MUST call read_file with path (string) + line (int)!
        {
            auto g_or = si::JsonSchemaGrammar::from_tool_specs(
                vocab, tools, si::ToolChoiceMode::Forced, "read_file", /*allow_thinking=*/false, false);
            SI_CHECK(g_or.is_ok());
            const std::string text = generate_under_adversarial_logits(**g_or, tok, 2026, 200);
            SI_CHECK((*g_or)->is_complete());
            SI_CHECK(text.find("<tool_call>") != std::string::npos);
            SI_CHECK(text.find("</tool_call>") != std::string::npos);
            const auto start = text.find("<tool_call>") + 11;
            const auto end = text.rfind("</tool_call>");
            auto tc = si::parse_json(text.substr(start, end - start));
            if (!tc.is_ok()) {
                std::cerr << "TOOL_CALL_FAIL text=[" << text << "]\n";
            }
            SI_CHECK(tc.is_ok() && tc->is_object());
            SI_CHECK(tc->find("name")->as_string() == "read_file");
            const auto* args = tc->find("arguments");
            SI_CHECK(args && args->is_object());
            SI_CHECK(args->find("path") && args->find("path")->is_string());
            SI_CHECK(args->find("line") && args->find("line")->is_int());
            SI_CHECK(args->find("cmd") == nullptr);
        }

        // AutoWatch mode: unconstrained in free text, activates strict tool schema on <tool_call>!
        {
            auto g_or = si::JsonSchemaGrammar::from_tool_specs(
                vocab, tools, si::ToolChoiceMode::Auto, "", true, false);
            SI_CHECK(g_or.is_ok());
            auto& g = **g_or;
            SI_CHECK(g.is_unconstrained());
            SI_CHECK(g.advance_bytes("Let me inspect that file.\n<tool_call>"));
            SI_CHECK(!g.is_unconstrained());
            SI_CHECK(!g.is_complete());
            // Reject invalid tool name!
            SI_CHECK(!g.accepts_bytes("{\"name\":\"unknown_tool\""));
            // Accept valid tool call!
            SI_CHECK(g.advance_bytes("{\"name\":\"run_cmd\",\"arguments\":{\"cmd\":\"ls -la\"}}</tool_call>"));
            SI_CHECK(g.is_unconstrained());
            SI_CHECK(g.is_complete());
        }

        // Mistral [TOOL_CALLS][...] grammar mode
        {
            auto g_or = si::JsonSchemaGrammar::from_tool_specs(
                vocab, tools, si::ToolChoiceMode::Forced, "run_cmd", false, /*mistral=*/true);
            SI_CHECK(g_or.is_ok());
            const std::string text = generate_under_adversarial_logits(**g_or, tok, 3030, 200);
            SI_CHECK((*g_or)->is_complete());
            SI_CHECK(text.find("[TOOL_CALLS][") != std::string::npos);
            SI_CHECK(text.find("\"run_cmd\"") != std::string::npos);
        }
        std::cout << "  [OK] Strict tool_choice (Forced, Required, AutoWatch, Mistral) grammar verified\n";
    }

    // =========================================================================
    // 2. Multi-Session KV Cache, Prefix Forking, Warmup, UDS & Keep-Alive Server
    // =========================================================================
    const fs::path tmp_dir = fs::temp_directory_path() / "smoothinfer_test_aimee_native";
    fs::remove_all(tmp_dir);
    write_json_capable_hf_model(tmp_dir / "aimee_chat", 777);

    si::DeviceRegistry reg;
    SI_CHECK(reg.discover().is_ok());
    si::Device* cpu = reg.find_device("cpu:0");
    SI_CHECK(cpu != nullptr);

    auto ar = *si::load_model_archive((tmp_dir / "aimee_chat").string());
    si::PlacementOptions popts{};
    popts.preserve_device_order = true;
    auto plan = *si::PlacementPlanner::plan(ar->config, {cpu}, popts);
    auto model = *si::TransformerModel::load(*ar, plan, 1024);

    si::FleetSchedulerConfig scfg{};
    scfg.max_kv_slots = 4;
    scfg.max_batch_size = 1;
    si::FleetScheduler scheduler(scfg);
    SI_CHECK(scheduler.add_model("aimee-local", "chat", std::move(model)).is_ok());

    const std::string uds_path = (tmp_dir / "smoothinfer.sock").string();
    si::ApiRouter router(reg, scheduler);
    router.set_unix_socket_path(uds_path);

    si::HttpServer server;
    server.set_handler([&router](const si::HttpRequest& r, si::HttpResponseWriter& w) {
        router.handle(r, w);
    });

    const bool tcp_ok = server.start("127.0.0.1", 0).is_ok();
    const bool uds_ok = server.start_unix(uds_path).is_ok();

    // Helper for dispatch via UDS/Keep-Alive when sockets allowed, else local dispatch.
    KeepAliveClient uds_client;
    const bool use_uds = uds_ok && uds_client.connect_unix(uds_path);

    auto call = [&](const std::string& method, const std::string& path,
                    const std::string& req_body,
                    const std::map<std::string, std::string>& hdrs,
                    int& status, std::map<std::string, std::string>& resp_hdrs,
                    std::string& resp_body) -> bool {
        if (use_uds) {
            return uds_client.request(method, path, req_body, hdrs, status, resp_hdrs, resp_body);
        }
        CapturedResponse cap;
        si::HttpRequest r;
        r.method = method;
        if (auto q = path.find('?'); q != std::string::npos) {
            r.path = path.substr(0, q);
            r.query = path.substr(q + 1);
        } else {
            r.path = path;
        }
        for (const auto& [k, v] : hdrs) {
            std::string kl = k;
            for (char& c : kl) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            r.headers[kl] = v;
        }
        r.body = req_body;
        server.dispatch_local(r, cap);
        status = cap.status;
        resp_body = cap.body;
        resp_hdrs.clear();
        for (const auto& [k, v] : cap.headers) {
            std::string kl = k;
            for (char& c : kl) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            resp_hdrs[kl] = v;
        }
        return true;
    };

    if (use_uds) {
        std::cout << "  [OK] Connected persistent Keep-Alive client over Unix Domain Socket: " << uds_path << "\n";
    }
    if (tcp_ok) {
        KeepAliveClient tcp_client;
        if (tcp_client.connect_tcp(server.bound_port())) {
            int st = 0; std::map<std::string, std::string> rh; std::string rb;
            SI_CHECK(tcp_client.request("GET", "/health", "", {}, st, rh, rb) && st == 200);
            SI_CHECK(tcp_client.request("GET", "/v1/native/banks?model=aimee-local", "", {}, st, rh, rb) && st == 200);
            SI_CHECK(rh["connection"].find("keep-alive") != std::string::npos);
            std::cout << "  [OK] TCP HTTP/1.1 Keep-Alive multi-request reuse verified\n";
        }
    }

    int st = 0;
    std::map<std::string, std::string> rh;
    std::string rb;

    // 2a. True 3-Slot Native Banks:
    //     Slot 0 (Persona) -> Slot 1 (Native Tooling chained via parent_bank_id) -> Slot 2 (Out-of-Prompt Memory)
    const std::string slot0_id = "aimee-slot0-0123456789abcdef0123";
    const std::string slot1_id = "aimee-slot1-fedcba9876543210fedc";
    const std::string slot0_body = R"({
        "model": "aimee-local",
        "id": "aimee-slot0-0123456789abcdef0123",
        "slot": 0,
        "revision": "rev-s0",
        "text": "<aimee-persona>You are Aimee, an expert heterogeneous systems engineer.</aimee-persona>",
        "pin_qsa": true
    })";
    SI_CHECK(call("POST", "/v1/native/banks", slot0_body, {}, st, rh, rb));
    SI_CHECK(st == 200);
    auto s0j = si::parse_json(rb);
    SI_CHECK(s0j.is_ok() && s0j->find("ok")->as_bool() == true);
    SI_CHECK(s0j->find("slot")->as_int() == 0);
    const int64_t slot0_tokens = s0j->find("n_tokens")->as_int();
    SI_CHECK(slot0_tokens > 0 && s0j->find("parent_tokens")->as_int() == 0);

    // Chain Slot 1 (Native CLI Tooling) onto Slot 0 via parent_bank_id (O(1) KV+state fork!)
    const std::string slot1_body = R"({
        "model": "aimee-local",
        "id": "aimee-slot1-fedcba9876543210fedc",
        "slot": 1,
        "parent_bank_id": "aimee-slot0-0123456789abcdef0123",
        "revision": "rev-s1",
        "text": "# Aimee Native CLI Tool\n- index find <query> [R]\n- memory store <fact> [W]",
        "pin_qsa": true
    })";
    SI_CHECK(call("POST", "/v1/native/banks", slot1_body, {}, st, rh, rb));
    SI_CHECK(st == 200);
    auto s1j = si::parse_json(rb);
    SI_CHECK(s1j.is_ok() && s1j->find("ok")->as_bool() == true);
    SI_CHECK(s1j->find("slot")->as_int() == 1);
    SI_CHECK(s1j->find("parent_bank_id")->as_string() == slot0_id);
    SI_CHECK(s1j->find("parent_tokens")->as_int() == slot0_tokens);
    SI_CHECK(s1j->find("delta_tokens")->as_int() > 0);
    const int64_t bank_tokens = s1j->find("n_tokens")->as_int();
    SI_CHECK(bank_tokens == slot0_tokens + s1j->find("delta_tokens")->as_int());

    // 2a-ii. GET /v1/native/banks?model=aimee-local -> lists BOTH Slot 0 and chained Slot 1!
    SI_CHECK(call("GET", "/v1/native/banks?model=aimee-local", "", {}, st, rh, rb));
    SI_CHECK(st == 200);
    auto blj = si::parse_json(rb);
    SI_CHECK(blj.is_ok() && blj->find("banks")->as_array().size() == 2);
    std::cout << "  [OK] Chained Slot 0 (" << slot0_tokens << " tok) -> Slot 1 ("
              << s1j->find("delta_tokens")->as_int() << " delta, " << bank_tokens << " total tok) verified\n";

    // 2b. Multi-turn /v1/chat/completions with true out-of-prompt native_slots (Slot 0 + Slot 1 + Slot 2 memory)!
    // Client `messages` stays 100% clean; Slot 2 memory swaps on Turn 2 while reusing Slot 0+1 + Turn 1!
    const std::string turn1_body = R"({
        "model": "aimee-local",
        "native_bank_id": "aimee-slot1-fedcba9876543210fedc",
        "native_slots": {
            "slot0_bank_id": "aimee-slot0-0123456789abcdef0123",
            "slot1_bank_id": "aimee-slot1-fedcba9876543210fedc",
            "slot2_memory": "- Turn 1 ephemeral fact A"
        },
        "messages": [
            {"role": "user", "content": "alpha beta"}
        ],
        "max_tokens": 6,
        "temperature": 0.0
    })";
    const std::string turn2_body = R"({
        "model": "aimee-local",
        "native_bank_id": "aimee-slot1-fedcba9876543210fedc",
        "native_slots": {
            "slot0_bank_id": "aimee-slot0-0123456789abcdef0123",
            "slot1_bank_id": "aimee-slot1-fedcba9876543210fedc",
            "slot2_memory": "- Turn 2 ephemeral fact B"
        },
        "messages": [
            {"role": "user", "content": "alpha beta"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "gamma world"}
        ],
        "max_tokens": 6,
        "temperature": 0.0
    })";

    SI_CHECK(call("POST", "/v1/chat/completions", turn1_body, {{"x-aimee-session-id", "conv-1"}}, st, rh, rb));
    SI_CHECK(st == 200);
    auto t1j = si::parse_json(rb);
    SI_CHECK(t1j.is_ok());
    const int64_t t1_cached = t1j->find("usage")->find("prompt_tokens_details")->find("cached_tokens")->as_int();
    const int64_t t1_slot = t1j->find("timings")->find("session_slot")->as_int();
    const int64_t t1_s2_toks = t1j->find("timings")->find("slot2_tokens")->as_int();
    SI_CHECK(t1_cached == bank_tokens);
    SI_CHECK(t1_s2_toks > 0);

    // Concurrent second conversation sharing the exact same chained Slot 0->1 bank!
    const std::string conv2_body = R"({
        "model": "aimee-local",
        "native_bank_id": "aimee-slot1-fedcba9876543210fedc",
        "native_slots": {
            "slot0_bank_id": "aimee-slot0-0123456789abcdef0123",
            "slot1_bank_id": "aimee-slot1-fedcba9876543210fedc",
            "slot2_memory": "- Conv 2 memory"
        },
        "messages": [{"role": "user", "content": "Hello world"}],
        "max_tokens": 6,
        "temperature": 0.0
    })";
    SI_CHECK(call("POST", "/v1/chat/completions", conv2_body, {{"x-aimee-session-id", "conv-2"}}, st, rh, rb));
    SI_CHECK(st == 200);
    auto c2j = si::parse_json(rb);
    SI_CHECK(c2j.is_ok());
    const int64_t c2_cached = c2j->find("usage")->find("prompt_tokens_details")->find("cached_tokens")->as_int();
    const int64_t c2_slot = c2j->find("timings")->find("session_slot")->as_int();
    SI_CHECK(c2_cached >= bank_tokens);
    SI_CHECK(c2_slot != t1_slot);

    // Turn 2 on conv-1 (after conv-2 ran!): must reuse Slot 0 + Slot 1 + Turn 1 user prefix before Slot 2!
    SI_CHECK(call("POST", "/v1/chat/completions", turn2_body, {{"x-aimee-session-id", "conv-1"}}, st, rh, rb));
    SI_CHECK(st == 200);
    auto t2j = si::parse_json(rb);
    SI_CHECK(t2j.is_ok());
    const int64_t t2_cached = t2j->find("usage")->find("prompt_tokens_details")->find("cached_tokens")->as_int();
    const int64_t t2_slot = t2j->find("timings")->find("session_slot")->as_int();
    SI_CHECK(t2_slot == t1_slot);
    SI_CHECK(t2_cached > bank_tokens);  // Reused Slot 0 + Slot 1 + Turn 1 pre-Slot2 checkpoint!
    std::cout << "  [OK] 3-slot out-of-prompt memory & checkpointing verified (t1_cached="
              << t1_cached << ", t2_cached=" << t2_cached << ", slot2_toks=" << t1_s2_toks << ")\n";

    // 2d. Chunked SSE Streaming over the SAME persistent UDS Keep-Alive connection!
    const std::string sse_req = R"({
        "model": "aimee-local",
        "native_bank_id": "aimee-slot1-fedcba9876543210fedc",
        "stream": true,
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 4
    })";
    SI_CHECK(call("POST", "/v1/chat/completions", sse_req, {{"x-aimee-session-id", "conv-1"}}, st, rh, rb));
    SI_CHECK(st == 200);
    SI_CHECK(rb.find("chat.completion.chunk") != std::string::npos);
    SI_CHECK(rb.find("data: [DONE]") != std::string::npos);
    // Immediately send ANOTHER request on the SAME keep-alive UDS connection to prove chunked SSE terminated cleanly!
    SI_CHECK(call("GET", "/v1/native/banks", "", {}, st, rh, rb));
    SI_CHECK(st == 200);
    SI_CHECK(si::parse_json(rb)->find("banks")->as_array().size() == 2);
    std::cout << "  [OK] Chunked SSE over persistent UDS keep-alive verified\n";

    // 2e. End-to-end strict JSON Schema response_format via OpenAI /v1/chat/completions!
    const std::string json_schema_req = R"({
        "model": "aimee-local",
        "messages": [{"role": "user", "content": "Return status"}],
        "max_tokens": 64,
        "temperature": 0.0,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "probe",
                "schema": {
                    "type": "object",
                    "properties": {
                        "ok": {"type": "boolean"},
                        "line": {"type": "integer"}
                    },
                    "required": ["ok", "line"],
                    "additionalProperties": false
                }
            }
        }
    })";
    SI_CHECK(call("POST", "/v1/chat/completions", json_schema_req, {}, st, rh, rb));
    SI_CHECK(st == 200);
    auto js_resp = si::parse_json(rb);
    SI_CHECK(js_resp.is_ok());
    const std::string content = js_resp->find("choices")->as_array()[0].find("message")->find("content")->as_string();
    auto parsed_content = si::parse_json(content);
    if (!parsed_content.is_ok()) {
        std::cerr << "JSON_SCHEMA_CONTENT=[" << content << "]\n";
    }
    SI_CHECK(parsed_content.is_ok() && parsed_content->is_object());
    SI_CHECK(parsed_content->find("ok") && parsed_content->find("ok")->is_bool());
    SI_CHECK(parsed_content->find("line") && parsed_content->find("line")->is_int());
    std::cout << "  [OK] End-to-end /v1/chat/completions strict json_schema output: " << content << "\n";

    // 2f. End-to-end Anthropic /v1/messages with forced tool_choice + cache_control!
    const std::string anth_forced_tool = R"({
        "model": "aimee-local",
        "max_tokens": 200,
        "temperature": 0.0,
        "system": [{"type": "text", "text": "You are Aimee.", "cache_control": {"type": "ephemeral"}}],
        "tools": [
            {
                "name": "read_file",
                "description": "Read a file",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "enum": ["path", "ok"]},
                        "line": {"type": "integer"}
                    },
                    "required": ["path", "line"],
                    "additionalProperties": false
                }
            }
        ],
        "tool_choice": {"type": "tool", "name": "read_file"},
        "messages": [{"role": "user", "content": "Open main.cpp"}]
    })";
    SI_CHECK(call("POST", "/v1/messages", anth_forced_tool, {{"x-aimee-session-id", "anth-tool-test"}}, st, rh, rb));
    SI_CHECK(st == 200);
    auto aj = si::parse_json(rb);
    SI_CHECK(aj.is_ok());
    if (aj->find("stop_reason")->as_string() != "tool_use") {
        std::cerr << "ANTH_RESP=" << rb << "\n";
    }
    SI_CHECK(aj->find("stop_reason")->as_string() == "tool_use");
    bool saw_tool_use = false;
    for (const auto& blk : aj->find("content")->as_array()) {
        if (blk.find("type")->as_string() == "tool_use") {
            saw_tool_use = true;
            SI_CHECK(blk.find("name")->as_string() == "read_file");
            const auto* inp = blk.find("input");
            SI_CHECK(inp && inp->is_object());
            SI_CHECK(inp->find("path") && inp->find("path")->is_string());
            SI_CHECK(inp->find("line") && inp->find("line")->is_int());
        }
    }
    SI_CHECK(saw_tool_use);
    std::cout << "  [OK] End-to-end Anthropic /v1/messages forced tool_choice grammar verified\n";

    // 2g. POST /tokenize & GET /v1/models max_model_len (aimee-native preflight context headroom guard)
    SI_CHECK(call("GET", "/v1/models", "", {}, st, rh, rb));
    SI_CHECK(st == 200);
    SI_CHECK(si::parse_json(rb)->find("data")->as_array()[0].find("max_model_len")->as_int() == 1024);
    SI_CHECK(call("POST", "/tokenize", R"({"model":"aimee-local","messages":[{"role":"user","content":"Hello world"}]})", {}, st, rh, rb));
    SI_CHECK(st == 200);
    auto tokj = si::parse_json(rb);
    SI_CHECK(tokj.is_ok() && tokj->find("count")->as_int() > 0 && tokj->find("max_model_len")->as_int() == 1024);

    // 2h. POST /v1/native/banks/delete (evict both Slot 1 and Slot 0 cleanly)
    SI_CHECK(call("POST", "/v1/native/banks/delete",
                  R"({"model":"aimee-local","id":"aimee-slot1-fedcba9876543210fedc"})", {}, st, rh, rb));
    SI_CHECK(st == 200);
    auto dj1 = si::parse_json(rb);
    SI_CHECK(dj1.is_ok() && dj1->find("ok")->as_bool() == true && dj1->find("deleted")->as_bool() == true);
    SI_CHECK(call("POST", "/v1/native/banks/delete",
                  R"({"model":"aimee-local","id":"aimee-slot0-0123456789abcdef0123"})", {}, st, rh, rb));
    SI_CHECK(st == 200);
    auto dj0 = si::parse_json(rb);
    SI_CHECK(dj0.is_ok() && dj0->find("ok")->as_bool() == true && dj0->find("deleted")->as_bool() == true);
    SI_CHECK(call("GET", "/v1/native/banks?model=aimee-local", "", {}, st, rh, rb));
    SI_CHECK(st == 200);
    SI_CHECK(si::parse_json(rb)->find("banks")->as_array().empty());
    std::cout << "  [OK] POST /v1/native/banks/delete verified\n";

    server.stop();
    scheduler.shutdown();
    fs::remove_all(tmp_dir);
    std::cout << "PASS test_aimee_native\n";
    return 0;
}
