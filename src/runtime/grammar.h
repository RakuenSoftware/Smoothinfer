#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/json.h"
#include "model/tokenizer.h"
#include "smoothinfer/status.h"

namespace si {

// Pre-indexed decoded vocabulary for ultra-fast grammar token filtering (built once per Tokenizer).
class VocabIndex {
public:
    VocabIndex() = default;
    explicit VocabIndex(const Tokenizer& tokenizer, uint32_t vocab_size);

    bool valid() const noexcept { return !pieces_.empty(); }
    std::size_t size() const noexcept { return pieces_.size(); }
    const std::string& piece(int32_t id) const noexcept {
        return pieces_[static_cast<std::size_t>(id)];
    }
    const std::vector<int32_t>& tokens_starting_with(uint8_t byte) const noexcept {
        return by_first_byte_[byte];
    }

private:
    std::vector<std::string> pieces_;
    std::array<std::vector<int32_t>, 256> by_first_byte_;
};

enum class ToolChoiceMode : uint8_t {
    None = 0,      // Tools disabled
    Auto,          // Passive watch: enforces strict tool schema the moment <tool_call> or [TOOL_CALLS] starts
    Required,      // Must emit a valid tool call (optionally preceded by a thinking block)
    Forced,        // Must emit a valid call to one specific tool (`forced_tool_name`)
};

struct ToolGrammarSpec {
    std::string name;
    JsonValue parameters_schema;  // JSON Schema object for the tool's `arguments`
};

// Abstract token-level grammar constraint consumed by Sampler::sample().
class GrammarConstraint {
public:
    virtual ~GrammarConstraint() = default;

    // Returns true when no masking is needed on this step (e.g. Auto tool mode in free text).
    virtual bool is_unconstrained() const noexcept = 0;

    // Returns true if the grammar is currently in an accepting terminal state (EOS allowed).
    virtual bool is_complete() const noexcept = 0;

    // Returns true if emitting `token_id` (or `eos_id` / any `extra_eos_ids`) is valid from the current state.
    virtual bool accepts_token(int32_t token_id, int32_t eos_id,
                               std::span<const int32_t> extra_eos_ids = {}) const noexcept = 0;

    // Masks all disallowed tokens in `logits` to -infinity in-place.
    virtual void mask_logits(std::span<float> logits, int32_t eos_id,
                             std::span<const int32_t> extra_eos_ids = {}) const = 0;

    // Commits the sampled token and advances grammar state.
    virtual void commit_token(int32_t token_id, int32_t eos_id,
                              std::span<const int32_t> extra_eos_ids = {}) = 0;
};

// Zero-dependency incremental JSON Schema + Tool-Call pushdown grammar engine.
// Guarantees 100% syntactically & schema-valid JSON objects and MCP/Aimee tool payloads.
class JsonSchemaGrammar final : public GrammarConstraint {
public:
    // Arbitrary valid JSON object (`response_format: {"type": "json_object"}`).
    static std::unique_ptr<JsonSchemaGrammar> from_json_object(
        std::shared_ptr<const VocabIndex> vocab);

    // Strict JSON Schema (`response_format: {"type": "json_schema", ...}`).
    static StatusOr<std::unique_ptr<JsonSchemaGrammar>> from_json_schema(
        std::shared_ptr<const VocabIndex> vocab, const JsonValue& schema);

    // Strict tool-calling grammar (`tools` + `tool_choice`: auto / required / forced).
    static StatusOr<std::unique_ptr<JsonSchemaGrammar>> from_tool_specs(
        std::shared_ptr<const VocabIndex> vocab,
        const std::vector<ToolGrammarSpec>& tools,
        ToolChoiceMode mode,
        const std::string& forced_tool_name = "",
        bool allow_thinking_prefix = true,
        bool mistral_tool_format = false);

    bool is_unconstrained() const noexcept override;
    bool is_complete() const noexcept override;
    bool accepts_token(int32_t token_id, int32_t eos_id,
                       std::span<const int32_t> extra_eos_ids = {}) const noexcept override;
    void mask_logits(std::span<float> logits, int32_t eos_id,
                     std::span<const int32_t> extra_eos_ids = {}) const override;
    void commit_token(int32_t token_id, int32_t eos_id,
                      std::span<const int32_t> extra_eos_ids = {}) override;

    // Direct byte-string helpers (used for deterministic unit tests and inspection).
    bool accepts_bytes(std::string_view piece) const noexcept;
    bool advance_bytes(std::string_view piece);

private:
    enum class SchemaKind : uint8_t {
        Any = 0,
        Object,
        Array,
        String,
        Integer,
        Number,
        Boolean,
        Null,
        Union,
    };

    struct ObjectProp {
        std::string name;
        uint32_t schema_idx = 0;
        bool required = false;
    };

    struct SchemaNode {
        SchemaKind kind = SchemaKind::Any;
        // Object fields
        std::vector<ObjectProp> properties;
        bool additional_properties = true;
        int32_t additional_schema_idx = -1;
        bool ordered_keys = false;
        bool is_tool_envelope = false;
        std::map<std::string, uint32_t> tool_arg_schemas;
        // Array fields
        int32_t items_schema_idx = -1;
        uint32_t min_items = 0;
        uint32_t max_items = 1000000u;
        // String fields
        std::vector<std::string> enum_values;
        // Union fields (anyOf / oneOf / multi-type)
        std::vector<uint32_t> union_branches;
    };

    enum class FrameKind : uint8_t {
        Value = 0,
        Object,
        Array,
        String,
        Number,
        Literal,
        TagSequence,
    };

    enum class ObjPhase : uint8_t {
        StartBrace = 0,
        KeyOrEnd,
        AfterKey,
        AfterColon,
        CommaOrEnd,
        KeyNext,
    };

    enum class ArrPhase : uint8_t {
        StartBracket = 0,
        ElemOrEnd,
        CommaOrEnd,
        ElemNext,
    };

    enum class StrPhase : uint8_t {
        OpenQuote = 0,
        Body,
        Escape,
        UnicodeHex,
    };

    enum class NumPhase : uint8_t {
        Start = 0,
        AfterMinus,
        AfterZero,
        IntDigits,
        AfterDot,
        FracDigits,
        AfterExp,
        AfterExpSign,
        ExpDigits,
    };

    struct Frame {
        FrameKind kind = FrameKind::Value;
        uint32_t schema_idx = 0;

        // Object state
        ObjPhase obj_phase = ObjPhase::StartBrace;
        std::vector<std::string> emitted_keys;
        std::string current_key;
        std::string selected_tool_name;
        uint32_t ordered_prop_idx = 0;

        // Array state
        ArrPhase arr_phase = ArrPhase::StartBracket;
        uint32_t arr_count = 0;

        // String state
        StrPhase str_phase = StrPhase::OpenQuote;
        uint8_t unicode_hex_left = 0;
        bool capture_to_parent_key = false;
        bool capture_to_tool_name = false;
        std::vector<std::string> allowed_strings;
        std::string str_accum;

        // Number state
        NumPhase num_phase = NumPhase::Start;
        bool integer_only = false;
        uint8_t num_digits = 0;

        // Literal / TagSequence state
        std::string literal;
        uint32_t lit_pos = 0;
    };

    enum class OuterPhase : uint8_t {
        RawJson = 0,          // Direct JSON schema
        AutoWatch,            // Unconstrained text/thinking until tool tag opens
        WaitThinkOrTool,      // Required/Forced: optional <think>/[THINK] then mandatory tool tag
        InThinkXml,           // Inside <think> ... </think>
        InThinkMistral,       // Inside [THINK] ... [/THINK]
        InToolOpenTag,        // Matching remaining bytes of open tag
        InToolPayload,        // Inside JSON tool call payload
        InToolCloseTag,       // Matching remaining bytes of close tag
        AfterToolCall,        // Tool call finished; allow EOS or another tool call
    };

    struct ParserState {
        OuterPhase outer = OuterPhase::RawJson;
        std::vector<Frame> stack;
        std::string watch_tail;     // Rolling tail buffer for detecting <tool_call> / [TOOL_CALLS] / </think>
        std::string pending_tag;
        uint32_t tag_pos = 0;
        uint32_t completed_tools = 0;
        uint8_t ws_run = 0;
        bool think_done = false;
        bool json_started = false;
        bool json_done = false;
    };

    uint32_t compile_schema(const JsonValue& schema);
    uint32_t add_any_schema();
    void init_json_stack(ParserState& st, uint32_t root_schema) const;
    bool step_byte(ParserState& st, uint8_t b) const noexcept;
    bool step_json_byte(ParserState& st, uint8_t b) const noexcept;
    bool is_state_complete(const ParserState& st) const noexcept;
    void compute_allowed_first_bytes(const ParserState& st, std::array<bool, 256>& allowed) const noexcept;

    std::shared_ptr<const VocabIndex> vocab_;
    std::vector<SchemaNode> nodes_;
    uint32_t root_schema_idx_ = 0;
    uint32_t any_schema_idx_ = 0;
    ToolChoiceMode tool_mode_ = ToolChoiceMode::None;
    bool allow_thinking_ = true;
    bool mistral_format_ = false;
    std::string open_tag_ = "<tool_call>";
    std::string close_tag_ = "</tool_call>";
    ParserState state_;
};

} // namespace si
