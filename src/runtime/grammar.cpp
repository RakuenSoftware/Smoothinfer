#include "runtime/grammar.h"

#include <algorithm>
#include <cctype>
#include <limits>
#include <set>

namespace si {

namespace {

inline bool is_ws(uint8_t b) noexcept {
    return b == ' ' || b == '\t' || b == '\n' || b == '\r';
}

inline bool is_hex(uint8_t b) noexcept {
    return (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F');
}

inline bool is_digit(uint8_t b) noexcept {
    return b >= '0' && b <= '9';
}

bool has_enum_prefix(const std::vector<std::string>& enums, std::string_view prefix) noexcept {
    for (const auto& s : enums) {
        if (s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0) {
            return true;
        }
    }
    return false;
}

bool has_enum_exact(const std::vector<std::string>& enums, std::string_view val) noexcept {
    for (const auto& s : enums) {
        if (s == val) return true;
    }
    return false;
}

} // namespace

// ---------------------------------------------------------------------------
// VocabIndex
// ---------------------------------------------------------------------------

VocabIndex::VocabIndex(const Tokenizer& tokenizer, uint32_t vocab_size) {
    const std::size_t n = tokenizer.valid()
                              ? std::max<std::size_t>(tokenizer.vocab_size(), vocab_size)
                              : static_cast<std::size_t>(vocab_size);
    pieces_.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (tokenizer.valid() && i < tokenizer.vocab_size()) {
            pieces_[i] = tokenizer.decode_token(static_cast<int32_t>(i));
        }
        if (!pieces_[i].empty()) {
            const uint8_t fb = static_cast<uint8_t>(pieces_[i][0]);
            by_first_byte_[fb].push_back(static_cast<int32_t>(i));
        }
    }
}

// ---------------------------------------------------------------------------
// Schema compilation
// ---------------------------------------------------------------------------

uint32_t JsonSchemaGrammar::add_any_schema() {
    SchemaNode node;
    node.kind = SchemaKind::Any;
    const uint32_t idx = static_cast<uint32_t>(nodes_.size());
    nodes_.push_back(std::move(node));
    return idx;
}

uint32_t JsonSchemaGrammar::compile_schema(const JsonValue& schema) {
    if (!schema.is_object()) {
        return any_schema_idx_;
    }

    // const / enum
    if (const auto* c_v = schema.find("const")) {
        if (c_v->is_string()) {
            SchemaNode n;
            n.kind = SchemaKind::String;
            n.enum_values.push_back(c_v->as_string());
            const uint32_t idx = static_cast<uint32_t>(nodes_.size());
            nodes_.push_back(std::move(n));
            return idx;
        }
        if (c_v->is_null()) {
            SchemaNode n;
            n.kind = SchemaKind::Null;
            const uint32_t idx = static_cast<uint32_t>(nodes_.size());
            nodes_.push_back(std::move(n));
            return idx;
        }
        if (c_v->is_bool()) {
            SchemaNode n;
            n.kind = SchemaKind::Boolean;
            const uint32_t idx = static_cast<uint32_t>(nodes_.size());
            nodes_.push_back(std::move(n));
            return idx;
        }
    }

    if (const auto* enum_v = schema.find("enum"); enum_v && enum_v->is_array() && !enum_v->as_array().empty()) {
        bool all_strings = true;
        for (const auto& item : enum_v->as_array()) {
            if (!item.is_string()) {
                all_strings = false;
                break;
            }
        }
        if (all_strings) {
            SchemaNode n;
            n.kind = SchemaKind::String;
            for (const auto& item : enum_v->as_array()) {
                n.enum_values.push_back(item.as_string());
            }
            const uint32_t idx = static_cast<uint32_t>(nodes_.size());
            nodes_.push_back(std::move(n));
            return idx;
        }
    }

    // anyOf / oneOf
    const JsonValue* union_v = schema.find("anyOf");
    if (!union_v) union_v = schema.find("oneOf");
    if (union_v && union_v->is_array() && !union_v->as_array().empty()) {
        const uint32_t idx = static_cast<uint32_t>(nodes_.size());
        SchemaNode un;
        un.kind = SchemaKind::Union;
        nodes_.push_back(std::move(un));
        std::vector<uint32_t> branches;
        for (const auto& br : union_v->as_array()) {
            branches.push_back(compile_schema(br));
        }
        nodes_[idx].union_branches = std::move(branches);
        return idx;
    }

    // Handle type: string | array of strings
    std::string type_str;
    if (const auto* t_v = schema.find("type")) {
        if (t_v->is_string()) {
            type_str = t_v->as_string();
        } else if (t_v->is_array() && !t_v->as_array().empty()) {
            const uint32_t idx = static_cast<uint32_t>(nodes_.size());
            SchemaNode un;
            un.kind = SchemaKind::Union;
            nodes_.push_back(std::move(un));
            std::vector<uint32_t> branches;
            for (const auto& tv : t_v->as_array()) {
                if (!tv.is_string()) continue;
                JsonValue::Object sub = schema.as_object();
                sub["type"] = JsonValue(tv.as_string());
                branches.push_back(compile_schema(JsonValue(std::move(sub))));
            }
            if (branches.empty()) return any_schema_idx_;
            nodes_[idx].union_branches = std::move(branches);
            return idx;
        }
    }

    if (type_str.empty()) {
        if (schema.find("properties") != nullptr) {
            type_str = "object";
        } else if (schema.find("items") != nullptr) {
            type_str = "array";
        } else {
            return any_schema_idx_;
        }
    }

    if (type_str == "string") {
        SchemaNode n;
        n.kind = SchemaKind::String;
        const uint32_t idx = static_cast<uint32_t>(nodes_.size());
        nodes_.push_back(std::move(n));
        return idx;
    }
    if (type_str == "integer") {
        SchemaNode n;
        n.kind = SchemaKind::Integer;
        const uint32_t idx = static_cast<uint32_t>(nodes_.size());
        nodes_.push_back(std::move(n));
        return idx;
    }
    if (type_str == "number") {
        SchemaNode n;
        n.kind = SchemaKind::Number;
        const uint32_t idx = static_cast<uint32_t>(nodes_.size());
        nodes_.push_back(std::move(n));
        return idx;
    }
    if (type_str == "boolean") {
        SchemaNode n;
        n.kind = SchemaKind::Boolean;
        const uint32_t idx = static_cast<uint32_t>(nodes_.size());
        nodes_.push_back(std::move(n));
        return idx;
    }
    if (type_str == "null") {
        SchemaNode n;
        n.kind = SchemaKind::Null;
        const uint32_t idx = static_cast<uint32_t>(nodes_.size());
        nodes_.push_back(std::move(n));
        return idx;
    }
    if (type_str == "array") {
        const uint32_t idx = static_cast<uint32_t>(nodes_.size());
        SchemaNode an;
        an.kind = SchemaKind::Array;
        nodes_.push_back(std::move(an));
        int32_t item_idx = static_cast<int32_t>(any_schema_idx_);
        if (const auto* it_v = schema.find("items"); it_v && it_v->is_object()) {
            item_idx = static_cast<int32_t>(compile_schema(*it_v));
        }
        nodes_[idx].items_schema_idx = item_idx;
        if (const auto* mn = schema.find("minItems"); mn && mn->is_number()) {
            nodes_[idx].min_items = static_cast<uint32_t>(std::max<int64_t>(0, mn->as_int(0)));
        }
        if (const auto* mx = schema.find("maxItems"); mx && mx->is_number()) {
            nodes_[idx].max_items = static_cast<uint32_t>(std::max<int64_t>(0, mx->as_int(1000000)));
        }
        return idx;
    }
    if (type_str == "object") {
        const uint32_t idx = static_cast<uint32_t>(nodes_.size());
        SchemaNode on;
        on.kind = SchemaKind::Object;
        nodes_.push_back(std::move(on));

        std::set<std::string> req_set;
        if (const auto* req_v = schema.find("required"); req_v && req_v->is_array()) {
            for (const auto& rv : req_v->as_array()) {
                if (rv.is_string()) req_set.insert(rv.as_string());
            }
        }

        std::vector<ObjectProp> props;
        if (const auto* props_v = schema.find("properties"); props_v && props_v->is_object()) {
            for (const auto& [k, sub_schema] : props_v->as_object()) {
                const uint32_t s_idx = compile_schema(sub_schema);
                props.push_back(ObjectProp{
                    .name = k,
                    .schema_idx = s_idx,
                    .required = req_set.count(k) > 0,
                });
            }
        }
        // Any required key not listed in properties still becomes a required Any property.
        for (const auto& rk : req_set) {
            bool found = false;
            for (const auto& p : props) {
                if (p.name == rk) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                props.push_back(ObjectProp{
                    .name = rk,
                    .schema_idx = any_schema_idx_,
                    .required = true,
                });
            }
        }

        bool addl = true;
        int32_t addl_idx = static_cast<int32_t>(any_schema_idx_);
        if (const auto* ap_v = schema.find("additionalProperties")) {
            if (ap_v->is_bool()) {
                addl = ap_v->as_bool(true);
            } else if (ap_v->is_object()) {
                addl = true;
                addl_idx = static_cast<int32_t>(compile_schema(*ap_v));
            }
        } else if (!props.empty()) {
            // Strict tool/JSON-schema default: when explicit properties are declared and
            // additionalProperties isn't specified, keep additionalProperties=false for schema safety.
            addl = false;
        }

        nodes_[idx].properties = std::move(props);
        nodes_[idx].additional_properties = addl;
        nodes_[idx].additional_schema_idx = addl_idx;
        return idx;
    }

    return any_schema_idx_;
}

// ---------------------------------------------------------------------------
// Factory constructors
// ---------------------------------------------------------------------------

std::unique_ptr<JsonSchemaGrammar> JsonSchemaGrammar::from_json_object(
    std::shared_ptr<const VocabIndex> vocab) {
    auto g = std::unique_ptr<JsonSchemaGrammar>(new JsonSchemaGrammar());
    g->vocab_ = std::move(vocab);
    g->any_schema_idx_ = g->add_any_schema();

    SchemaNode root;
    root.kind = SchemaKind::Object;
    root.additional_properties = true;
    root.additional_schema_idx = static_cast<int32_t>(g->any_schema_idx_);
    g->root_schema_idx_ = static_cast<uint32_t>(g->nodes_.size());
    g->nodes_.push_back(std::move(root));

    g->state_.outer = OuterPhase::RawJson;
    g->init_json_stack(g->state_, g->root_schema_idx_);
    return g;
}

StatusOr<std::unique_ptr<JsonSchemaGrammar>> JsonSchemaGrammar::from_json_schema(
    std::shared_ptr<const VocabIndex> vocab, const JsonValue& schema) {
    if (!schema.is_object()) {
        return Status::invalid_argument("JSON Schema must be a JSON object");
    }
    auto g = std::unique_ptr<JsonSchemaGrammar>(new JsonSchemaGrammar());
    g->vocab_ = std::move(vocab);
    g->any_schema_idx_ = g->add_any_schema();
    g->root_schema_idx_ = g->compile_schema(schema);

    g->state_.outer = OuterPhase::RawJson;
    g->init_json_stack(g->state_, g->root_schema_idx_);
    return g;
}

StatusOr<std::unique_ptr<JsonSchemaGrammar>> JsonSchemaGrammar::from_tool_specs(
    std::shared_ptr<const VocabIndex> vocab,
    const std::vector<ToolGrammarSpec>& tools,
    ToolChoiceMode mode,
    const std::string& forced_tool_name,
    bool allow_thinking_prefix,
    bool mistral_tool_format) {
    if (tools.empty()) {
        return Status::invalid_argument("from_tool_specs requires at least one tool");
    }
    auto g = std::unique_ptr<JsonSchemaGrammar>(new JsonSchemaGrammar());
    g->vocab_ = std::move(vocab);
    g->tool_mode_ = mode;
    g->allow_thinking_ = allow_thinking_prefix;
    g->mistral_format_ = mistral_tool_format;
    g->open_tag_ = mistral_tool_format ? "[TOOL_CALLS][" : "<tool_call>";
    g->close_tag_ = mistral_tool_format ? "]" : "</tool_call>";
    g->any_schema_idx_ = g->add_any_schema();

    // Compile allowed tool names + per-tool arguments schemas.
    SchemaNode name_node;
    name_node.kind = SchemaKind::String;

    std::map<std::string, uint32_t> tool_arg_schemas;
    for (const auto& t : tools) {
        if (t.name.empty()) continue;
        if (mode == ToolChoiceMode::Forced && t.name != forced_tool_name) continue;
        name_node.enum_values.push_back(t.name);
        uint32_t arg_idx = g->any_schema_idx_;
        if (t.parameters_schema.is_object()) {
            arg_idx = g->compile_schema(t.parameters_schema);
        } else {
            SchemaNode obj;
            obj.kind = SchemaKind::Object;
            obj.additional_properties = true;
            obj.additional_schema_idx = static_cast<int32_t>(g->any_schema_idx_);
            arg_idx = static_cast<uint32_t>(g->nodes_.size());
            g->nodes_.push_back(std::move(obj));
        }
        tool_arg_schemas[t.name] = arg_idx;
    }

    if (name_node.enum_values.empty()) {
        return Status::invalid_argument("Requested forced tool not found in tools list: " + forced_tool_name);
    }

    const uint32_t name_schema_idx = static_cast<uint32_t>(g->nodes_.size());
    g->nodes_.push_back(std::move(name_node));

    // Tool call envelope: ordered {"name": <tool_enum>, "arguments": <tool_specific_schema>}
    SchemaNode env;
    env.kind = SchemaKind::Object;
    env.ordered_keys = true;
    env.is_tool_envelope = true;
    env.additional_properties = false;
    env.tool_arg_schemas = std::move(tool_arg_schemas);
    env.properties.push_back(ObjectProp{"name", name_schema_idx, true});
    env.properties.push_back(ObjectProp{"arguments", g->any_schema_idx_, true});
    const uint32_t env_idx = static_cast<uint32_t>(g->nodes_.size());
    g->nodes_.push_back(std::move(env));

    g->root_schema_idx_ = env_idx;

    if (mode == ToolChoiceMode::Auto) {
        g->state_.outer = OuterPhase::AutoWatch;
    } else {
        g->state_.outer = OuterPhase::WaitThinkOrTool;
    }
    return g;
}

// ---------------------------------------------------------------------------
// Incremental Pushdown Automaton
// ---------------------------------------------------------------------------

void JsonSchemaGrammar::init_json_stack(ParserState& st, uint32_t root_schema) const {
    st.stack.clear();
    st.ws_run = 0;
    st.json_started = false;
    st.json_done = false;
    Frame f;
    f.kind = FrameKind::Value;
    f.schema_idx = root_schema;
    st.stack.push_back(std::move(f));
}

bool JsonSchemaGrammar::step_json_byte(ParserState& st, uint8_t b) const noexcept {
    static constexpr uint8_t kMaxStructuralWs = 4;
    static constexpr uint8_t kMaxNumberDigits = 24;

    auto consume_ws = [&]() noexcept -> bool {
        if (st.ws_run >= kMaxStructuralWs) return false;
        ++st.ws_run;
        return true;
    };

    // Once JSON root completes, disallow trailing whitespace (encourages immediate EOS / close tag).
    if (st.stack.empty()) {
        return false;
    }

    // Re-dispatch loop handles frames that pop on lookahead delimiter (like Number).
    for (int guard = 0; guard < 16; ++guard) {
        if (st.stack.empty()) {
            return false;
        }

        Frame& f = st.stack.back();

        if (f.kind == FrameKind::Value) {
            if (is_ws(b)) return consume_ws();
            st.ws_run = 0;

            const uint32_t s_idx = f.schema_idx;
            const SchemaNode& node = nodes_[s_idx];

            // Resolve Union or Any based on first non-whitespace byte (LL(1) dispatch).
            uint32_t target_idx = s_idx;
            if (node.kind == SchemaKind::Union) {
                int32_t matched = -1;
                for (uint32_t br : node.union_branches) {
                    const auto k = nodes_[br].kind;
                    if (k == SchemaKind::Any) { matched = static_cast<int32_t>(br); break; }
                    if (b == '{' && k == SchemaKind::Object) { matched = static_cast<int32_t>(br); break; }
                    if (b == '[' && k == SchemaKind::Array) { matched = static_cast<int32_t>(br); break; }
                    if (b == '"' && k == SchemaKind::String) { matched = static_cast<int32_t>(br); break; }
                    if ((b == '-' || is_digit(b)) && (k == SchemaKind::Number || k == SchemaKind::Integer)) {
                        matched = static_cast<int32_t>(br); break;
                    }
                    if ((b == 't' || b == 'f') && k == SchemaKind::Boolean) { matched = static_cast<int32_t>(br); break; }
                    if (b == 'n' && k == SchemaKind::Null) { matched = static_cast<int32_t>(br); break; }
                }
                if (matched < 0) return false;
                target_idx = static_cast<uint32_t>(matched);
            }

            const SchemaNode& tnode = nodes_[target_idx];
            st.json_started = true;

            if (tnode.kind == SchemaKind::Any) {
                if (b == '{') {
                    f.kind = FrameKind::Object;
                    f.schema_idx = any_schema_idx_;
                    f.obj_phase = ObjPhase::KeyOrEnd;
                    return true;
                }
                if (b == '[') {
                    f.kind = FrameKind::Array;
                    f.schema_idx = any_schema_idx_;
                    f.arr_phase = ArrPhase::ElemOrEnd;
                    return true;
                }
                if (b == '"') {
                    f.kind = FrameKind::String;
                    f.str_phase = StrPhase::Body;
                    f.str_accum.clear();
                    return true;
                }
                if (b == '-' || is_digit(b)) {
                    f.kind = FrameKind::Number;
                    f.integer_only = false;
                    f.num_digits = is_digit(b) ? 1u : 0u;
                    f.num_phase = (b == '-') ? NumPhase::AfterMinus
                                             : (b == '0' ? NumPhase::AfterZero : NumPhase::IntDigits);
                    return true;
                }
                if (b == 't') {
                    f.kind = FrameKind::Literal;
                    f.literal = "true";
                    f.lit_pos = 1;
                    return true;
                }
                if (b == 'f') {
                    f.kind = FrameKind::Literal;
                    f.literal = "false";
                    f.lit_pos = 1;
                    return true;
                }
                if (b == 'n') {
                    f.kind = FrameKind::Literal;
                    f.literal = "null";
                    f.lit_pos = 1;
                    return true;
                }
                return false;
            }

            if (tnode.kind == SchemaKind::Object) {
                if (b != '{') return false;
                f.kind = FrameKind::Object;
                f.schema_idx = target_idx;
                f.obj_phase = ObjPhase::KeyOrEnd;
                f.ordered_prop_idx = 0;
                f.emitted_keys.clear();
                f.current_key.clear();
                f.selected_tool_name.clear();
                return true;
            }
            if (tnode.kind == SchemaKind::Array) {
                if (b != '[') return false;
                f.kind = FrameKind::Array;
                f.schema_idx = target_idx;
                f.arr_phase = ArrPhase::ElemOrEnd;
                f.arr_count = 0;
                return true;
            }
            if (tnode.kind == SchemaKind::String) {
                if (b != '"') return false;
                const bool cap_tool = f.capture_to_tool_name;
                f.kind = FrameKind::String;
                f.schema_idx = target_idx;
                f.str_phase = StrPhase::Body;
                f.allowed_strings = tnode.enum_values;
                f.capture_to_tool_name = cap_tool;
                f.str_accum.clear();
                return true;
            }
            if (tnode.kind == SchemaKind::Integer || tnode.kind == SchemaKind::Number) {
                if (b != '-' && !is_digit(b)) return false;
                f.kind = FrameKind::Number;
                f.schema_idx = target_idx;
                f.integer_only = (tnode.kind == SchemaKind::Integer);
                f.num_digits = is_digit(b) ? 1u : 0u;
                f.num_phase = (b == '-') ? NumPhase::AfterMinus
                                         : (b == '0' ? NumPhase::AfterZero : NumPhase::IntDigits);
                return true;
            }
            if (tnode.kind == SchemaKind::Boolean) {
                if (b == 't') {
                    f.kind = FrameKind::Literal;
                    f.literal = "true";
                    f.lit_pos = 1;
                    return true;
                }
                if (b == 'f') {
                    f.kind = FrameKind::Literal;
                    f.literal = "false";
                    f.lit_pos = 1;
                    return true;
                }
                return false;
            }
            if (tnode.kind == SchemaKind::Null) {
                if (b != 'n') return false;
                f.kind = FrameKind::Literal;
                f.literal = "null";
                f.lit_pos = 1;
                return true;
            }
            return false;
        }

        if (f.kind == FrameKind::Literal) {
            if (f.lit_pos >= f.literal.size() || b != static_cast<uint8_t>(f.literal[f.lit_pos])) {
                return false;
            }
            ++f.lit_pos;
            if (f.lit_pos == f.literal.size()) {
                st.stack.pop_back();
                if (st.stack.empty()) st.json_done = true;
            }
            return true;
        }

        if (f.kind == FrameKind::String) {
            if (f.str_phase == StrPhase::OpenQuote) {
                if (is_ws(b)) return consume_ws();
                st.ws_run = 0;
                if (b != '"') return false;
                f.str_phase = StrPhase::Body;
                f.str_accum.clear();
                return true;
            }
            st.ws_run = 0;
            if (f.str_phase == StrPhase::Escape) {
                if (b == '"' || b == '\\' || b == '/' || b == 'b' || b == 'f' ||
                    b == 'n' || b == 'r' || b == 't') {
                    char unesc = static_cast<char>(b);
                    if (b == 'n') unesc = '\n';
                    else if (b == 'r') unesc = '\r';
                    else if (b == 't') unesc = '\t';
                    else if (b == 'b') unesc = '\b';
                    else if (b == 'f') unesc = '\f';
                    if (!f.allowed_strings.empty() || f.capture_to_parent_key || f.capture_to_tool_name) {
                        f.str_accum.push_back(unesc);
                        if (!f.allowed_strings.empty() && !has_enum_prefix(f.allowed_strings, f.str_accum)) {
                            return false;
                        }
                    }
                    f.str_phase = StrPhase::Body;
                    return true;
                }
                if (b == 'u') {
                    if (!f.allowed_strings.empty()) return false;
                    f.str_phase = StrPhase::UnicodeHex;
                    f.unicode_hex_left = 4;
                    return true;
                }
                return false;
            }
            if (f.str_phase == StrPhase::UnicodeHex) {
                if (!is_hex(b)) return false;
                if (--f.unicode_hex_left == 0) {
                    f.str_phase = StrPhase::Body;
                }
                return true;
            }
            // StrPhase::Body
            if (b == '"') {
                if (!f.allowed_strings.empty() && !has_enum_exact(f.allowed_strings, f.str_accum)) {
                    return false;
                }
                const bool cap_key = f.capture_to_parent_key;
                const bool cap_tool = f.capture_to_tool_name;
                std::string captured = std::move(f.str_accum);
                st.stack.pop_back();
                if (st.stack.empty()) {
                    st.json_done = true;
                } else {
                    Frame& parent = st.stack.back();
                    if (cap_key && parent.kind == FrameKind::Object) {
                        parent.current_key = std::move(captured);
                        parent.emitted_keys.push_back(parent.current_key);
                        parent.obj_phase = ObjPhase::AfterKey;
                    } else if (cap_tool && parent.kind == FrameKind::Object) {
                        parent.selected_tool_name = std::move(captured);
                    }
                }
                return true;
            }
            if (b == '\\') {
                if (!f.allowed_strings.empty()) {
                    // Only permit an escape inside a constrained enum/key string if at least one
                    // remaining candidate actually contains an escapable character at this index.
                    bool need_esc = false;
                    const std::size_t pos = f.str_accum.size();
                    for (const auto& s : f.allowed_strings) {
                        if (s.size() > pos && s.compare(0, pos, f.str_accum) == 0) {
                            const char nc = s[pos];
                            if (nc == '"' || nc == '\\' || nc == '\n' || nc == '\r' ||
                                nc == '\t' || nc == '\b' || nc == '\f') {
                                need_esc = true;
                                break;
                            }
                        }
                    }
                    if (!need_esc) return false;
                }
                f.str_phase = StrPhase::Escape;
                return true;
            }
            if (b < 0x20) return false;  // Unescaped control char forbidden in JSON strings (RFC 8259)
            if (!f.allowed_strings.empty() || f.capture_to_parent_key || f.capture_to_tool_name) {
                f.str_accum.push_back(static_cast<char>(b));
                if (!f.allowed_strings.empty() && !has_enum_prefix(f.allowed_strings, f.str_accum)) {
                    return false;
                }
            }
            return true;
        }

        if (f.kind == FrameKind::Number) {
            bool consumed = false;
            bool terminal = false;
            switch (f.num_phase) {
                case NumPhase::Start:
                    if (b == '-') { f.num_phase = NumPhase::AfterMinus; consumed = true; }
                    else if (b == '0') { f.num_phase = NumPhase::AfterZero; consumed = true; }
                    else if (b >= '1' && b <= '9') { f.num_phase = NumPhase::IntDigits; consumed = true; }
                    break;
                case NumPhase::AfterMinus:
                    if (b == '0') { f.num_phase = NumPhase::AfterZero; ++f.num_digits; consumed = true; }
                    else if (b >= '1' && b <= '9') { f.num_phase = NumPhase::IntDigits; ++f.num_digits; consumed = true; }
                    break;
                case NumPhase::AfterZero:
                    terminal = true;
                    if (!f.integer_only && b == '.') { f.num_phase = NumPhase::AfterDot; consumed = true; }
                    else if (!f.integer_only && (b == 'e' || b == 'E')) { f.num_phase = NumPhase::AfterExp; consumed = true; }
                    break;
                case NumPhase::IntDigits:
                    terminal = true;
                    if (is_digit(b) && f.num_digits < kMaxNumberDigits) { ++f.num_digits; consumed = true; }
                    else if (!f.integer_only && b == '.') { f.num_phase = NumPhase::AfterDot; consumed = true; }
                    else if (!f.integer_only && (b == 'e' || b == 'E')) { f.num_phase = NumPhase::AfterExp; consumed = true; }
                    break;
                case NumPhase::AfterDot:
                    if (is_digit(b) && f.num_digits < kMaxNumberDigits) { f.num_phase = NumPhase::FracDigits; ++f.num_digits; consumed = true; }
                    break;
                case NumPhase::FracDigits:
                    terminal = true;
                    if (is_digit(b) && f.num_digits < kMaxNumberDigits) { ++f.num_digits; consumed = true; }
                    else if (b == 'e' || b == 'E') { f.num_phase = NumPhase::AfterExp; consumed = true; }
                    break;
                case NumPhase::AfterExp:
                    if (b == '+' || b == '-') { f.num_phase = NumPhase::AfterExpSign; consumed = true; }
                    else if (is_digit(b) && f.num_digits < kMaxNumberDigits) { f.num_phase = NumPhase::ExpDigits; ++f.num_digits; consumed = true; }
                    break;
                case NumPhase::AfterExpSign:
                    if (is_digit(b) && f.num_digits < kMaxNumberDigits) { f.num_phase = NumPhase::ExpDigits; ++f.num_digits; consumed = true; }
                    break;
                case NumPhase::ExpDigits:
                    terminal = true;
                    if (is_digit(b) && f.num_digits < kMaxNumberDigits) { ++f.num_digits; consumed = true; }
                    break;
            }
            if (consumed) return true;
            if (!terminal) return false;
            // Number ended cleanly on delimiter byte `b`: pop and re-dispatch `b` to parent!
            st.stack.pop_back();
            if (st.stack.empty()) st.json_done = true;
            continue;
        }

        if (f.kind == FrameKind::Object) {
            if (is_ws(b)) return consume_ws();
            st.ws_run = 0;

            const SchemaNode& node = nodes_[f.schema_idx];
            auto all_required_emitted = [&]() -> bool {
                for (const auto& p : node.properties) {
                    if (!p.required) continue;
                    if (std::find(f.emitted_keys.begin(), f.emitted_keys.end(), p.name) ==
                        f.emitted_keys.end()) {
                        return false;
                    }
                }
                return true;
            };
            auto remaining_declared_keys = [&]() -> std::vector<std::string> {
                std::vector<std::string> out;
                if (node.ordered_keys) {
                    if (f.ordered_prop_idx < node.properties.size()) {
                        out.push_back(node.properties[f.ordered_prop_idx].name);
                    }
                    return out;
                }
                for (const auto& p : node.properties) {
                    if (std::find(f.emitted_keys.begin(), f.emitted_keys.end(), p.name) ==
                        f.emitted_keys.end()) {
                        out.push_back(p.name);
                    }
                }
                return out;
            };

            if (f.obj_phase == ObjPhase::KeyOrEnd || f.obj_phase == ObjPhase::KeyNext) {
                if (f.obj_phase == ObjPhase::KeyOrEnd && b == '}') {
                    if (!all_required_emitted()) return false;
                    st.stack.pop_back();
                    if (st.stack.empty()) st.json_done = true;
                    return true;
                }
                if (b != '"') return false;

                std::vector<std::string> allowed_keys;
                if (node.ordered_keys) {
                    allowed_keys = remaining_declared_keys();
                    if (allowed_keys.empty()) return false;
                } else if (!node.additional_properties) {
                    allowed_keys = remaining_declared_keys();
                    if (allowed_keys.empty()) return false;
                }

                Frame key_frame;
                key_frame.kind = FrameKind::String;
                key_frame.str_phase = StrPhase::Body;
                key_frame.capture_to_parent_key = true;
                key_frame.allowed_strings = std::move(allowed_keys);
                st.stack.push_back(std::move(key_frame));
                return true;
            }

            if (f.obj_phase == ObjPhase::AfterKey) {
                if (b != ':') return false;
                f.obj_phase = ObjPhase::CommaOrEnd;
                if (node.ordered_keys) {
                    ++f.ordered_prop_idx;
                }

                // Determine schema for this property's value.
                uint32_t val_schema = (node.additional_schema_idx >= 0)
                                          ? static_cast<uint32_t>(node.additional_schema_idx)
                                          : any_schema_idx_;
                bool cap_tool = false;
                if (node.is_tool_envelope && f.current_key == "name") {
                    cap_tool = true;
                    val_schema = node.properties[0].schema_idx;
                } else if (node.is_tool_envelope && f.current_key == "arguments") {
                    auto it = node.tool_arg_schemas.find(f.selected_tool_name);
                    if (it != node.tool_arg_schemas.end()) {
                        val_schema = it->second;
                    }
                } else {
                    for (const auto& p : node.properties) {
                        if (p.name == f.current_key) {
                            val_schema = p.schema_idx;
                            break;
                        }
                    }
                }

                Frame val_frame;
                val_frame.kind = FrameKind::Value;
                val_frame.schema_idx = val_schema;
                val_frame.capture_to_tool_name = cap_tool;
                st.stack.push_back(std::move(val_frame));
                return true;
            }

            if (f.obj_phase == ObjPhase::CommaOrEnd) {
                if (b == '}') {
                    if (!all_required_emitted()) return false;
                    st.stack.pop_back();
                    if (st.stack.empty()) st.json_done = true;
                    return true;
                }
                if (b == ',') {
                    // Check if another key is even possible!
                    if (node.ordered_keys && f.ordered_prop_idx >= node.properties.size()) {
                        return false;
                    }
                    if (!node.additional_properties && remaining_declared_keys().empty()) {
                        return false;
                    }
                    f.obj_phase = ObjPhase::KeyNext;
                    return true;
                }
                return false;
            }
            return false;
        }

        if (f.kind == FrameKind::Array) {
            if (is_ws(b)) return consume_ws();
            st.ws_run = 0;
            const SchemaNode& node = nodes_[f.schema_idx];
            const uint32_t elem_schema = (node.items_schema_idx >= 0)
                                             ? static_cast<uint32_t>(node.items_schema_idx)
                                             : any_schema_idx_;

            if (f.arr_phase == ArrPhase::ElemOrEnd) {
                if (b == ']') {
                    if (f.arr_count < node.min_items) return false;
                    st.stack.pop_back();
                    if (st.stack.empty()) st.json_done = true;
                    return true;
                }
                if (f.arr_count >= node.max_items) return false;
                ++f.arr_count;
                f.arr_phase = ArrPhase::CommaOrEnd;
                Frame ef;
                ef.kind = FrameKind::Value;
                ef.schema_idx = elem_schema;
                st.stack.push_back(std::move(ef));
                continue;  // Re-dispatch `b` to newly pushed element Value frame!
            }
            if (f.arr_phase == ArrPhase::CommaOrEnd) {
                if (b == ']') {
                    if (f.arr_count < node.min_items) return false;
                    st.stack.pop_back();
                    if (st.stack.empty()) st.json_done = true;
                    return true;
                }
                if (b == ',') {
                    if (f.arr_count >= node.max_items) return false;
                    ++f.arr_count;
                    f.arr_phase = ArrPhase::CommaOrEnd;
                    Frame ef;
                    ef.kind = FrameKind::Value;
                    ef.schema_idx = elem_schema;
                    st.stack.push_back(std::move(ef));
                    return true;
                }
                return false;
            }
            return false;
        }

        return false;
    }
    return false;
}

bool JsonSchemaGrammar::step_byte(ParserState& st, uint8_t b) const noexcept {
    switch (st.outer) {
        case OuterPhase::RawJson:
            return step_json_byte(st, b);

        case OuterPhase::AutoWatch: {
            // Accept every byte freely while watching for <tool_call> or [TOOL_CALLS][
            st.watch_tail.push_back(static_cast<char>(b));
            if (st.watch_tail.size() > 32) {
                st.watch_tail.erase(0, st.watch_tail.size() - 32);
            }
            auto ends_with = [&](std::string_view suffix) {
                return st.watch_tail.size() >= suffix.size() &&
                       st.watch_tail.compare(st.watch_tail.size() - suffix.size(), suffix.size(), suffix) == 0;
            };
            if (ends_with("<tool_call>")) {
                st.outer = OuterPhase::InToolPayload;
                st.pending_tag = "</tool_call>";
                st.tag_pos = 0;
                st.watch_tail.clear();
                init_json_stack(st, root_schema_idx_);
            } else if (ends_with("[TOOL_CALLS][")) {
                st.outer = OuterPhase::InToolPayload;
                st.pending_tag = "]";
                st.tag_pos = 0;
                st.watch_tail.clear();
                init_json_stack(st, root_schema_idx_);
            }
            return true;
        }

        case OuterPhase::WaitThinkOrTool: {
            if (is_ws(b)) {
                if (st.ws_run >= 4) return false;
                ++st.ws_run;
                return true;
            }
            st.ws_run = 0;
            const bool can_think = allow_thinking_ && !st.think_done;
            // Allow at most one optional thinking block before mandatory tool call
            if (can_think && b == '<' && open_tag_[0] != '<') {
                st.pending_tag = "<think>";
                st.tag_pos = 1;
                st.outer = OuterPhase::InToolOpenTag;
                return true;
            }
            if (can_think && b == '<' && open_tag_ == "<tool_call>") {
                // Disambiguate "<think>" vs "<tool_call>" after '<' via watch_tail!
                st.watch_tail = "<";
                st.outer = OuterPhase::InToolOpenTag;
                st.pending_tag.clear();
                st.tag_pos = 0;
                return true;
            }
            if (can_think && b == '[' && open_tag_ == "[TOOL_CALLS][") {
                st.watch_tail = "[";
                st.outer = OuterPhase::InToolOpenTag;
                st.pending_tag.clear();
                st.tag_pos = 0;
                return true;
            }
            if (can_think && b == '[') {
                st.pending_tag = "[THINK]";
                st.tag_pos = 1;
                st.outer = OuterPhase::InToolOpenTag;
                return true;
            }
            if (b == static_cast<uint8_t>(open_tag_[0])) {
                st.pending_tag = open_tag_;
                st.tag_pos = 1;
                st.outer = OuterPhase::InToolOpenTag;
                if (st.tag_pos >= st.pending_tag.size()) {
                    st.outer = OuterPhase::InToolPayload;
                    st.pending_tag = close_tag_;
                    st.tag_pos = 0;
                    init_json_stack(st, root_schema_idx_);
                }
                return true;
            }
            return false;
        }

        case OuterPhase::InToolOpenTag: {
            if (st.pending_tag.empty()) {
                // Disambiguating <think> vs <tool_call> (or [THINK] vs [TOOL_CALLS][)
                st.watch_tail.push_back(static_cast<char>(b));
                const std::string think_tag = (st.watch_tail[0] == '[') ? "[THINK]" : "<think>";
                const bool match_think = think_tag.starts_with(st.watch_tail);
                const bool match_open = open_tag_.starts_with(st.watch_tail);
                if (!match_think && !match_open) return false;
                if (st.watch_tail == think_tag) {
                    st.outer = (st.watch_tail[0] == '[') ? OuterPhase::InThinkMistral : OuterPhase::InThinkXml;
                    st.watch_tail.clear();
                    return true;
                }
                if (st.watch_tail == open_tag_) {
                    st.outer = OuterPhase::InToolPayload;
                    st.pending_tag = close_tag_;
                    st.tag_pos = 0;
                    st.watch_tail.clear();
                    init_json_stack(st, root_schema_idx_);
                    return true;
                }
                return true;
            }

            if (st.tag_pos >= st.pending_tag.size() || b != static_cast<uint8_t>(st.pending_tag[st.tag_pos])) {
                return false;
            }
            ++st.tag_pos;
            if (st.tag_pos == st.pending_tag.size()) {
                if (st.pending_tag == "<think>") {
                    st.outer = OuterPhase::InThinkXml;
                    st.watch_tail.clear();
                } else if (st.pending_tag == "[THINK]") {
                    st.outer = OuterPhase::InThinkMistral;
                    st.watch_tail.clear();
                } else {
                    st.outer = OuterPhase::InToolPayload;
                    st.pending_tag = close_tag_;
                    st.tag_pos = 0;
                    init_json_stack(st, root_schema_idx_);
                }
            }
            return true;
        }

        case OuterPhase::InThinkXml: {
            st.watch_tail.push_back(static_cast<char>(b));
            if (st.watch_tail.size() > 16) st.watch_tail.erase(0, st.watch_tail.size() - 16);
            if (st.watch_tail.ends_with("</think>")) {
                st.watch_tail.clear();
                st.think_done = true;
                st.outer = OuterPhase::WaitThinkOrTool;
            }
            return true;
        }

        case OuterPhase::InThinkMistral: {
            st.watch_tail.push_back(static_cast<char>(b));
            if (st.watch_tail.size() > 16) st.watch_tail.erase(0, st.watch_tail.size() - 16);
            if (st.watch_tail.ends_with("[/THINK]")) {
                st.watch_tail.clear();
                st.think_done = true;
                st.outer = OuterPhase::WaitThinkOrTool;
            }
            return true;
        }

        case OuterPhase::InToolPayload: {
            if (!st.json_done) {
                if (step_json_byte(st, b)) return true;
                // Check if a top-level Number just finished on the first byte of close_tag!
                if (!st.json_done) return false;
            }
            if (is_ws(b)) {
                if (st.ws_run >= 4) return false;
                ++st.ws_run;
                return true;
            }
            st.ws_run = 0;
            // After JSON payload completes, match close_tag (e.g. "</tool_call>" or "]")
            if (st.pending_tag.empty()) st.pending_tag = close_tag_;
            if (b != static_cast<uint8_t>(st.pending_tag[0])) {
                // For Mistral [TOOL_CALLS][{...}, {...}], allow comma for next tool call!
                if (mistral_format_ && st.pending_tag == "]" && b == ',') {
                    init_json_stack(st, root_schema_idx_);
                    return true;
                }
                return false;
            }
            st.tag_pos = 1;
            if (st.tag_pos >= st.pending_tag.size()) {
                ++st.completed_tools;
                st.outer = (tool_mode_ == ToolChoiceMode::Auto) ? OuterPhase::AutoWatch
                                                                : OuterPhase::AfterToolCall;
            } else {
                st.outer = OuterPhase::InToolCloseTag;
            }
            return true;
        }

        case OuterPhase::InToolCloseTag: {
            if (st.tag_pos >= st.pending_tag.size() || b != static_cast<uint8_t>(st.pending_tag[st.tag_pos])) {
                return false;
            }
            ++st.tag_pos;
            if (st.tag_pos == st.pending_tag.size()) {
                ++st.completed_tools;
                st.outer = (tool_mode_ == ToolChoiceMode::Auto) ? OuterPhase::AutoWatch
                                                                : OuterPhase::AfterToolCall;
            }
            return true;
        }

        case OuterPhase::AfterToolCall: {
            if (is_ws(b)) {
                if (st.ws_run >= 4) return false;
                ++st.ws_run;
                return true;
            }
            st.ws_run = 0;
            // Allow emitting a second consecutive <tool_call> in Required mode (parallel tool calls!).
            if (tool_mode_ == ToolChoiceMode::Required && b == static_cast<uint8_t>(open_tag_[0])) {
                st.pending_tag = open_tag_;
                st.tag_pos = 1;
                st.outer = OuterPhase::InToolOpenTag;
                return true;
            }
            return false;
        }
    }
    return false;
}

bool JsonSchemaGrammar::is_state_complete(const ParserState& st) const noexcept {
    switch (st.outer) {
        case OuterPhase::RawJson: {
            if (st.json_done && st.stack.empty()) return true;
            // Root number is complete if in a terminal digit state.
            if (st.stack.size() == 1 && st.stack[0].kind == FrameKind::Number) {
                const auto p = st.stack[0].num_phase;
                return p == NumPhase::AfterZero || p == NumPhase::IntDigits ||
                       p == NumPhase::FracDigits || p == NumPhase::ExpDigits;
            }
            return false;
        }
        case OuterPhase::AutoWatch:
            return true;
        case OuterPhase::AfterToolCall:
            return st.completed_tools > 0;
        default:
            return false;
    }
}

void JsonSchemaGrammar::compute_allowed_first_bytes(
    const ParserState& st, std::array<bool, 256>& allowed) const noexcept {
    allowed.fill(false);
    if (st.outer == OuterPhase::AutoWatch ||
        st.outer == OuterPhase::InThinkXml ||
        st.outer == OuterPhase::InThinkMistral) {
        allowed.fill(true);
        return;
    }
    // Probe each of the 256 possible first bytes (copies lightweight ParserState; 256 iterations
    // takes < 15 us and guarantees 100% zero false negatives across all schema/escape states!).
    for (int c = 0; c < 256; ++c) {
        ParserState probe = st;
        if (step_byte(probe, static_cast<uint8_t>(c))) {
            allowed[static_cast<std::size_t>(c)] = true;
        }
    }
}

// ---------------------------------------------------------------------------
// GrammarConstraint interface
// ---------------------------------------------------------------------------

bool JsonSchemaGrammar::is_unconstrained() const noexcept {
    return state_.outer == OuterPhase::AutoWatch ||
           state_.outer == OuterPhase::InThinkXml ||
           state_.outer == OuterPhase::InThinkMistral;
}

bool JsonSchemaGrammar::is_complete() const noexcept {
    return is_state_complete(state_);
}

bool JsonSchemaGrammar::accepts_bytes(std::string_view piece) const noexcept {
    if (piece.empty()) return false;
    if (is_unconstrained()) return true;
    // Prevent a special closing tag token (e.g. "</tool_call>") from being emitted inside a
    // JSON string value before the tool-call JSON object itself has completed.
    if (state_.outer == OuterPhase::InToolPayload && !state_.json_done &&
        !close_tag_.empty() && close_tag_.size() > 1 &&
        piece.find(close_tag_) != std::string_view::npos) {
        return false;
    }
    ParserState probe = state_;
    for (unsigned char c : piece) {
        if (!step_byte(probe, c)) return false;
    }
    return true;
}

bool JsonSchemaGrammar::advance_bytes(std::string_view piece) {
    ParserState next = state_;
    for (unsigned char c : piece) {
        if (!step_byte(next, c)) return false;
    }
    state_ = std::move(next);
    return true;
}

namespace {
inline bool is_grammar_eos(int32_t token_id, int32_t eos_id, std::span<const int32_t> extra_eos_ids) noexcept {
    if (token_id == eos_id) return true;
    for (int32_t id : extra_eos_ids) {
        if (token_id == id) return true;
    }
    return false;
}
} // namespace

bool JsonSchemaGrammar::accepts_token(int32_t token_id, int32_t eos_id,
                                      std::span<const int32_t> extra_eos_ids) const noexcept {
    if (is_grammar_eos(token_id, eos_id, extra_eos_ids)) {
        return is_complete();
    }
    if (is_unconstrained()) return true;
    if (!vocab_ || token_id < 0 || static_cast<std::size_t>(token_id) >= vocab_->size()) {
        return false;
    }
    const std::string& p = vocab_->piece(token_id);
    if (p.empty()) return false;
    return accepts_bytes(p);
}

void JsonSchemaGrammar::mask_logits(std::span<float> logits, int32_t eos_id,
                                    std::span<const int32_t> extra_eos_ids) const {
    if (is_unconstrained() || !vocab_) return;

    const float neg_inf = -std::numeric_limits<float>::infinity();
    std::array<bool, 256> first_ok{};
    compute_allowed_first_bytes(state_, first_ok);

    // Pre-mark everything disallowed, then selectively restore valid tokens via first-byte buckets!
    std::vector<uint8_t> keep(logits.size(), 0u);
    uint32_t kept_count = 0;

    if (is_complete()) {
        auto allow_eos = [&](int32_t id) {
            if (id >= 0 && static_cast<std::size_t>(id) < logits.size() && !keep[static_cast<std::size_t>(id)]) {
                keep[static_cast<std::size_t>(id)] = 1u;
                ++kept_count;
            }
        };
        allow_eos(eos_id);
        for (int32_t id : extra_eos_ids) allow_eos(id);
    }

    for (uint32_t b = 0; b < 256; ++b) {
        if (!first_ok[b]) continue;
        const auto& bucket = vocab_->tokens_starting_with(static_cast<uint8_t>(b));
        for (int32_t id : bucket) {
            if (id < 0 || static_cast<std::size_t>(id) >= logits.size()) continue;
            if (is_grammar_eos(id, eos_id, extra_eos_ids)) continue;
            if (accepts_bytes(vocab_->piece(id))) {
                keep[static_cast<std::size_t>(id)] = 1u;
                ++kept_count;
            }
        }
    }

    // Safety guard: never mask out 100% of tokens (avoids NaN/inf stall if tokenizer lacks a piece).
    if (kept_count == 0) return;

    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (!keep[i]) logits[i] = neg_inf;
    }
}

void JsonSchemaGrammar::commit_token(int32_t token_id, int32_t eos_id,
                                     std::span<const int32_t> extra_eos_ids) {
    if (is_grammar_eos(token_id, eos_id, extra_eos_ids)) return;
    if (!vocab_ || token_id < 0 || static_cast<std::size_t>(token_id) >= vocab_->size()) return;
    const std::string& p = vocab_->piece(token_id);
    if (!p.empty()) {
        (void)advance_bytes(p);
    }
}

} // namespace si
