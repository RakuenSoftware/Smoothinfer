#include "runtime/kv_cache.h"

#include <algorithm>
#include <cstring>

#include "comm/transfer.h"

namespace si {

Status PagedKVCache::init(const ModelConfig& cfg, const PlacementPlan& plan, uint32_t max_seq_len) {
    n_kv_heads_ = cfg.num_kv_heads;
    head_dim_ = cfg.head_dim;
    max_seq_len_ = std::max<uint32_t>(kBlockSize, max_seq_len);
    max_blocks_ = (max_seq_len_ + kBlockSize - 1) / kBlockSize;
    current_len_ = 0;
    block_table_.clear();

    const std::size_t elems_per_layer =
        static_cast<std::size_t>(max_blocks_) * kBlockSize * n_kv_heads_ * head_dim_;
    const std::size_t bytes_per_layer = elems_per_layer * sizeof(float);

    layers_.resize(cfg.num_layers);
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        Device* dev = plan.layers[l].attn_device;
        if (!dev) {
            return Status::invalid_argument("Null attn_device in PlacementPlan at layer " + std::to_string(l));
        }
        auto k_or = dev->allocate(bytes_per_layer, MemDomain::DeviceLocal);
        if (!k_or) return k_or.status();
        auto v_or = dev->allocate(bytes_per_layer, MemDomain::DeviceLocal);
        if (!v_or) return v_or.status();
        layers_[l] = LayerKV{.device = dev, .k_pool = std::move(*k_or), .v_pool = std::move(*v_or)};
    }
    return Status::ok();
}

void PagedKVCache::reset() noexcept {
    current_len_ = 0;
    block_table_.clear();
}

void PagedKVCache::truncate(uint32_t new_len) noexcept {
    if (new_len >= current_len_) return;
    current_len_ = new_len;
    const uint32_t needed_blocks = (new_len + kBlockSize - 1) / kBlockSize;
    if (needed_blocks < block_table_.size()) {
        block_table_.resize(needed_blocks);
    }
}

uint64_t PagedKVCache::total_kv_bytes() const noexcept {
    uint64_t total = 0;
    for (const auto& l : layers_) {
        if (l.k_pool) total += l.k_pool->size_bytes();
        if (l.v_pool) total += l.v_pool->size_bytes();
    }
    return total;
}

Status PagedKVCache::ensure_blocks_for(uint32_t required_tokens) {
    if (required_tokens > max_seq_len_) {
        return Status::out_of_memory("KV cache exceeded max_seq_len (" + std::to_string(max_seq_len_) + ")");
    }
    const uint32_t needed_blocks = (required_tokens + kBlockSize - 1) / kBlockSize;
    while (block_table_.size() < needed_blocks) {
        const uint32_t next_phys = static_cast<uint32_t>(block_table_.size());
        block_table_.push_back(next_phys);
    }
    return Status::ok();
}

Status PagedKVCache::append(uint32_t layer, uint32_t pos_offset, uint32_t seq_q,
                            const Buffer& k_new, const Buffer& v_new) {
    if (layer >= layers_.size()) {
        return Status::invalid_argument("PagedKVCache layer out of bounds");
    }
    Status st = ensure_blocks_for(pos_offset + seq_q);
    if (!st) return st;

    auto& lk = layers_[layer];
    const std::size_t token_bytes = static_cast<std::size_t>(n_kv_heads_) * head_dim_ * sizeof(float);

    // Copy each token into its mapped physical block slot (coalesced when contiguous).
    uint32_t t = 0;
    while (t < seq_q) {
        const uint32_t pos = pos_offset + t;
        const uint32_t log_blk = pos / kBlockSize;
        const uint32_t blk_off = pos % kBlockSize;
        const uint32_t phys_blk = block_table_[log_blk];

        const uint32_t run = std::min(seq_q - t, kBlockSize - blk_off);
        const std::size_t dst_byte =
            (static_cast<std::size_t>(phys_blk) * kBlockSize + blk_off) * token_bytes;
        const std::size_t src_byte = static_cast<std::size_t>(t) * token_bytes;
        const std::size_t chunk_bytes = static_cast<std::size_t>(run) * token_bytes;

        st = TransferEngine::copy(k_new.device(), k_new, src_byte, *lk.device, *lk.k_pool, dst_byte, chunk_bytes);
        if (!st) return st;
        st = TransferEngine::copy(v_new.device(), v_new, src_byte, *lk.device, *lk.v_pool, dst_byte, chunk_bytes);
        if (!st) return st;
        t += run;
    }
    return Status::ok();
}

} // namespace si
