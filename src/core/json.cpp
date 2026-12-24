#include "core/json.h"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>

namespace si {

namespace {

class Parser {
public:
    explicit Parser(std::string_view s) : s_(s) {}

    StatusOr<JsonValue> parse() {
        skip_ws();
        auto val = parse_value();
        if (!val) return val;
        skip_ws();
        if (pos_ != s_.size()) {
            return Status::invalid_argument("Trailing characters in JSON");
        }
        return val;
    }

private:
    void skip_ws() noexcept {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
            ++pos_;
        }
    }

    char peek() const noexcept { return pos_ < s_.size() ? s_[pos_] : '\0'; }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool read_hex4(uint32_t& out) noexcept {
        if (pos_ + 4 > s_.size()) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else return false;
        }
        out = v;
        return true;
    }

    StatusOr<std::string> parse_string() {
        if (peek() != '"') return Status::invalid_argument("Expected '\"' in JSON");
        ++pos_;
        std::string out;
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos_ >= s_.size()) return Status::invalid_argument("Unterminated escape");
                char e = s_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!read_hex4(cp)) return Status::invalid_argument("Invalid \\u escape");
                        if (cp >= 0xD800u && cp <= 0xDBFFu && pos_ + 2 <= s_.size() &&
                            s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            uint32_t lo = 0;
                            if (!read_hex4(lo)) return Status::invalid_argument("Invalid surrogate");
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        return Status::invalid_argument("Unknown JSON escape");
                }
            } else {
                out.push_back(c);
            }
        }
        return Status::invalid_argument("Unterminated JSON string");
    }

    StatusOr<JsonValue> parse_number() {
        const std::size_t start = pos_;
        bool is_float = false;
        if (peek() == '-') ++pos_;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        std::string num(s_.substr(start, pos_ - start));
        if (num.empty() || num == "-") return Status::invalid_argument("Invalid JSON number");
        char* end = nullptr;
        if (is_float) {
            double d = std::strtod(num.c_str(), &end);
            if (!end || *end != '\0') return Status::invalid_argument("Invalid float: " + num);
            return JsonValue(d);
        }
        long long v = std::strtoll(num.c_str(), &end, 10);
        if (!end || *end != '\0') {
            double d = std::strtod(num.c_str(), &end);
            return JsonValue(d);
        }
        return JsonValue(static_cast<int64_t>(v));
    }

    StatusOr<JsonValue> parse_array() {
        ++pos_;  // '['
        JsonValue::Array arr;
        skip_ws();
        if (peek() == ']') {
            ++pos_;
            return JsonValue(std::move(arr));
        }
        while (true) {
            skip_ws();
            auto v = parse_value();
            if (!v) return v;
            arr.push_back(std::move(*v));
            skip_ws();
            if (peek() == ']') {
                ++pos_;
                return JsonValue(std::move(arr));
            }
            if (peek() != ',') return Status::invalid_argument("Expected ',' or ']' in JSON array");
            ++pos_;
        }
    }

    StatusOr<JsonValue> parse_object() {
        ++pos_;  // '{'
        JsonValue::Object obj;
        skip_ws();
        if (peek() == '}') {
            ++pos_;
            return JsonValue(std::move(obj));
        }
        while (true) {
            skip_ws();
            auto k = parse_string();
            if (!k) return k.status();
            skip_ws();
            if (peek() != ':') return Status::invalid_argument("Expected ':' in JSON object");
            ++pos_;
            skip_ws();
            auto v = parse_value();
            if (!v) return v;
            obj.emplace(std::move(*k), std::move(*v));
            skip_ws();
            if (peek() == '}') {
                ++pos_;
                return JsonValue(std::move(obj));
            }
            if (peek() != ',') return Status::invalid_argument("Expected ',' or '}' in JSON object");
            ++pos_;
        }
    }

    StatusOr<JsonValue> parse_value() {
        skip_ws();
        if (pos_ >= s_.size()) return Status::invalid_argument("Unexpected end of JSON");
        const char c = peek();
        if (c == '"') {
            auto s = parse_string();
            if (!s) return s.status();
            return JsonValue(std::move(*s));
        }
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == 't' && s_.substr(pos_, 4) == "true") {
            pos_ += 4;
            return JsonValue(true);
        }
        if (c == 'f' && s_.substr(pos_, 5) == "false") {
            pos_ += 5;
            return JsonValue(false);
        }
        if (c == 'n' && s_.substr(pos_, 4) == "null") {
            pos_ += 4;
            return JsonValue(nullptr);
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            return parse_number();
        }
        return Status::invalid_argument(std::string("Unexpected token in JSON: ") + c);
    }

    std::string_view s_;
    std::size_t pos_ = 0;
};

} // namespace

StatusOr<JsonValue> parse_json(std::string_view text) {
    Parser p(text);
    return p.parse();
}

namespace {

void write_escaped_json_str(std::string& out, std::string_view s) {
    out.push_back('"');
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
    out.push_back('"');
}

void write_json_value(std::string& out, const JsonValue& v) {
    if (v.is_null()) {
        out += "null";
    } else if (v.is_bool()) {
        out += v.as_bool() ? "true" : "false";
    } else if (v.is_int()) {
        out += std::to_string(v.as_int());
    } else if (v.is_double()) {
        std::ostringstream ss;
        ss << v.as_double();
        out += ss.str();
    } else if (v.is_string()) {
        write_escaped_json_str(out, v.as_string());
    } else if (v.is_array()) {
        out.push_back('[');
        const auto& arr = v.as_array();
        for (std::size_t i = 0; i < arr.size(); ++i) {
            if (i > 0) out.push_back(',');
            write_json_value(out, arr[i]);
        }
        out.push_back(']');
    } else if (v.is_object()) {
        out.push_back('{');
        bool first = true;
        for (const auto& [k, val] : v.as_object()) {
            if (!first) out.push_back(',');
            first = false;
            write_escaped_json_str(out, k);
            out.push_back(':');
            write_json_value(out, val);
        }
        out.push_back('}');
    }
}

} // namespace

std::string stringify_json(const JsonValue& val) {
    std::string out;
    write_json_value(out, val);
    return out;
}

} // namespace si
