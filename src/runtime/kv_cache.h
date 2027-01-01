#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "model/model_config.h"
#include "plan/planner.h"
#include "smoothinfer/hal.h"
#include "smoothinfer/status.h"

namespace si {

// Paged KV cache with per-layer residency on each layer's assigned heterogeneous Device.
// Movable/swappable so ContinuousBatchScheduler can bind per-request KV pools in O(1).
class PagedKVCache {
public:
    static constexpr uint32_t kBlockSize = 16;

    PagedKVCache() : block_mu_(std::make_unique<std::mutex>()) {}
    PagedKVCache(PagedKVCache&&) noexcept = default;
    PagedKVCache& operator=(PagedKVCache&&) noexcept = default;
    PagedKVCache(const PagedKVCache&) = delete;
    PagedKVCache& operator=(const PagedKVCache&) = delete;

    Status init(const ModelConfig& cfg, const PlacementPlan& plan, uint32_t max_seq_len,
                KVDType kv_dtype = KVDType::F32,
                const std::vector<KVDType>& layer_kv_dtypes = {});

    void reset() noexcept;
    void truncate(uint32_t new_len) noexcept;

    KVDType kv_dtype() const noexcept { return kv_dtype_; }
    KVDType layer_kv_dtype(uint32_t layer) const noexcept {
        const uint32_t pl = phys_layer(layer);
        return (pl < layers_.size() && !layers_[pl].shards.empty()) ? layers_[pl].kv_dtype : kv_dtype_;
    }
    std::vector<KVDType> layer_kv_dtypes() const {
        std::vector<KVDType> out(layers_.size(), kv_dtype_);
        for (std::size_t i = 0u; i < layers_.size(); ++i) out[i] = layers_[i].kv_dtype;
        return out;
    }
    bool is_heterogeneous() const noexcept {
        for (const auto& l : layers_) {
            if (!l.shards.empty() && l.kv_dtype != kv_dtype_) return true;
        }
        return false;
    }
    // Reallocates a single active layer's KV pools to new_kv_dtype on a fresh cache (current_len_ == 0).
    Status reallocate_layer(uint32_t layer, KVDType new_kv_dtype);
    // Refreshes kv_dtype_ representative to the modal active QS integer tier after live per-layer adaptation.
    void update_representative_kv_dtype() noexcept;
    uint32_t kv_layout_version() const noexcept { return kv_layout_version_; }
    KVBinaryLayoutDescriptor layout_descriptor() const noexcept {
        return kv_make_layout_descriptor(kv_dtype_, head_dim_, num_layers(), n_kv_heads_, current_len_);
    }
    uint32_t seq_len() const noexcept { return current_len_; }
    uint32_t max_seq_len() const noexcept { return max_seq_len_; }
    uint32_t num_layers() const noexcept { return static_cast<uint32_t>(layers_.size()); }
    uint32_t phys_layer(uint32_t layer) const noexcept {
        return (layer < kv_source_.size()) ? kv_source_[layer] : layer;
    }
    uint32_t num_shards(uint32_t layer) const noexcept {
        const uint32_t pl = phys_layer(layer);
        return pl < layers_.size() ? static_cast<uint32_t>(layers_[pl].shards.size()) : 0u;
    }
    Device* shard_device(uint32_t layer, uint32_t shard_idx = 0) const noexcept {
        const uint32_t pl = phys_layer(layer);
        if (pl >= layers_.size() || shard_idx >= layers_[pl].shards.size()) return nullptr;
        return layers_[pl].shards[shard_idx].device;
    }
    uint32_t num_allocated_blocks() const noexcept { return static_cast<uint32_t>(block_table_.size()); }
    uint64_t total_kv_bytes() const noexcept;

    // Ensures physical block table covers at least required_tokens (OOB check & graph-capture pre-size).
    Status ensure_blocks_for(uint32_t required_tokens);

    // Appends K[seq_q, n_kv_heads, head_dim] and V[seq_q, n_kv_heads, head_dim] at pos_offset.
    // shard_idx == 0 for non-TP layers; 0..tp_shards.size()-1 for Hetero-TP layers.
    Status append(uint32_t layer, uint32_t pos_offset, uint32_t seq_q,
                  const Buffer& k_new, const Buffer& v_new, uint32_t shard_idx = 0);

    // Ensures current_len_ reflects appended tokens after all layers finish a step.
    void advance(uint32_t seq_q) noexcept { current_len_ += seq_q; }
    void set_seq_len(uint32_t new_len) noexcept { current_len_ = new_len; }

    // Transfers populated KV cache [0..num_tokens) from another PagedKVCache (possibly on
    // completely different heterogeneous devices and/or different KVDType — used by
    // DisaggregatedEngine for prefill -> decode handoff!).
    Status copy_from(const PagedKVCache& src, uint32_t num_tokens,
                     uint64_t* out_transferred_bytes = nullptr);

    // Persists / restores populated KV cache [0..seq_len) using versioned SIKV binary headers.
    // Fails closed if kv_dtype, kv_layout_version (e.g. legacy v1 208B vs v2 212B Q8_NVFP4),
    // or per-layer K/V byte strides do not match!
    Status save_to_file(const std::string& path) const;
    Status load_from_file(const std::string& path);

    // Returns device-resident contiguous K and V buffers covering [0..total_len) on layer's device.
    const Buffer& k_buffer(uint32_t layer, uint32_t shard_idx = 0) const noexcept {
        return *layers_[phys_layer(layer)].shards[shard_idx].k_pool;
    }
    const Buffer& v_buffer(uint32_t layer, uint32_t shard_idx = 0) const noexcept {
        return *layers_[phys_layer(layer)].shards[shard_idx].v_pool;
    }
    Buffer& k_buffer_mut(uint32_t layer, uint32_t shard_idx = 0) noexcept {
        return *layers_[phys_layer(layer)].shards[shard_idx].k_pool;
    }
    Buffer& v_buffer_mut(uint32_t layer, uint32_t shard_idx = 0) noexcept {
        return *layers_[phys_layer(layer)].shards[shard_idx].v_pool;
    }

    const std::vector<uint32_t>& block_table() const noexcept { return block_table_; }

private:
    struct ShardKV {
        Device* device = nullptr;
        uint32_t n_kv_heads = 0;
        BufferPtr k_pool;  // [num_blocks, kBlockSize, n_kv_heads, head_stride]
        BufferPtr v_pool;
    };
    struct LayerKV {
        uint32_t head_dim = 0;
        KVDType kv_dtype = KVDType::F32;
        std::vector<ShardKV> shards;
    };

    KVDType kv_dtype_ = KVDType::F32;
    uint32_t kv_layout_version_ = kKVLayoutVersionLegacy;
    uint32_t n_kv_heads_ = 0;
    uint32_t head_dim_ = 0;
    uint32_t max_seq_len_ = 0;
    uint32_t max_blocks_ = 0;
    uint32_t current_len_ = 0;
    std::unique_ptr<std::mutex> block_mu_;
    std::vector<uint32_t> block_table_;
    std::vector<uint32_t> kv_source_;
    std::vector<LayerKV> layers_;
};

} // namespace si
