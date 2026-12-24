#include "runtime/disagg.h"

#include "core/timer.h"

namespace si {

StatusOr<std::vector<int32_t>> DisaggregatedEngine::generate(
    std::span<const int32_t> prompt_tokens,
    uint32_t max_new_tokens,
    const SamplerConfig& sampler_cfg,
    const std::function<void(int32_t)>& on_token) {
    if (prompt_tokens.empty()) {
        return Status::invalid_argument("DisaggregatedEngine::generate requires non-empty prompt");
    }

    stats_ = {};
    stats_.prompt_tokens = static_cast<uint32_t>(prompt_tokens.size());
    stats_.prefill_kv_dtype = prefill_model_.kv_cache().kv_dtype();
    stats_.decode_kv_dtype = decode_model_.kv_cache().kv_dtype();

    prefill_model_.reset_kv();
    decode_model_.reset_kv();

    // 1. Compute-bound prompt prefill on prefill_model_
    Timer t_pre;
    auto logits_or = prefill_model_.forward(prompt_tokens, 0);
    stats_.prefill_ms = t_pre.elapsed_ms();
    if (!logits_or) return logits_or.status();

    // 2. Compressed KV cache handoff: prefill_model_ -> decode_model_
    Timer t_xfer;
    uint64_t xfer_bytes = 0;
    Status st = decode_model_.mutable_kv_cache().copy_from(
        prefill_model_.kv_cache(), static_cast<uint32_t>(prompt_tokens.size()), &xfer_bytes);
    stats_.kv_transfer_ms = t_xfer.elapsed_ms();
    stats_.kv_transfer_bytes = xfer_bytes;
    if (!st) return st;

    std::vector<int32_t> generated;
    generated.reserve(max_new_tokens);
    if (max_new_tokens == 0) return generated;

    Sampler sampler(sampler_cfg);
    int32_t next_tok = sampler.sample(*logits_or);
    const int32_t eos = decode_model_.config().eos_token_id;

    // 3. Memory-bandwidth-bound autoregressive decode on decode_model_
    Timer t_dec;
    for (uint32_t step = 0; step < max_new_tokens; ++step) {
        if (next_tok == eos) break;
        generated.push_back(next_tok);
        if (on_token) on_token(next_tok);
        if (step + 1u >= max_new_tokens) break;

        const uint32_t pos = static_cast<uint32_t>(prompt_tokens.size()) + step;
        auto step_logits = decode_model_.forward(std::span<const int32_t>(&next_tok, 1), pos);
        if (!step_logits) return step_logits.status();
        next_tok = sampler.sample(*step_logits);
    }
    stats_.decode_ms = t_dec.elapsed_ms();
    stats_.generated_tokens = static_cast<uint32_t>(generated.size());
    return generated;
}

} // namespace si
