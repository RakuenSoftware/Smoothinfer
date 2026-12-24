#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "smoothinfer/hal.h"
#include "smoothinfer/status.h"

namespace si {

// Hot-swappable runtime LoRA adapter (HuggingFace PEFT Safetensors format):
//   y += scale * (x @ A^T) @ B^T   where A: [rank, K], B: [N, rank], scale = alpha / rank.
class LoraAdapter {
public:
    struct HostPair {
        uint32_t rank = 0;
        uint32_t in_dim = 0;
        uint32_t out_dim = 0;
        float scale = 1.0f;
        std::vector<float> a_f32;  // [rank, in_dim]
        std::vector<float> b_f32;  // [out_dim, rank]
    };

    struct DevicePair {
        uint32_t rank = 0;
        float scale = 1.0f;
        BufferPtr a_buf;  // [rank, in_dim] F32 on target Device
        BufferPtr b_buf;  // [out_dim, rank] F32 on target Device
    };

    static StatusOr<std::shared_ptr<LoraAdapter>> load(const std::string& path);

    // Programmatic builder for unit tests or in-memory adapters.
    static std::shared_ptr<LoraAdapter> create_empty(const std::string& name, float default_scale = 1.0f);
    void add_host_pair(const std::string& canonical_target, HostPair pair);

    const std::string& name() const noexcept { return name_; }
    std::size_t num_targets() const noexcept { return host_pairs_.size(); }

    // Canonicalizes HF/GGUF target tensor names (e.g. "blk.0.attn_q.weight" -> "layers.0.q_proj").
    static std::string canonical_target_name(const std::string& tensor_name);

    // Returns device-uploaded (A, B) pair for canonical_target on dev (lazily uploaded & cached).
    // Returns nullptr if this adapter does not modify canonical_target.
    StatusOr<const DevicePair*> get_for_device(Device& dev, const std::string& canonical_target);

    // Returns host-side (A, B) pair for permanent weight merging (nullptr if target not adapted).
    const HostPair* find_host_pair(const std::string& canonical_target) const noexcept {
        auto it = host_pairs_.find(canonical_target);
        return it != host_pairs_.end() ? &it->second : nullptr;
    }

private:
    std::string name_;
    float default_scale_ = 1.0f;
    std::unordered_map<std::string, HostPair> host_pairs_;

    std::mutex cache_mu_;
    // Key: device_id + "|" + canonical_target
    std::unordered_map<std::string, DevicePair> dev_cache_;
};

} // namespace si
