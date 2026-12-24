#include "runtime/kv_cache.h"

#include <algorithm>
#include <cstring>

#include "comm/transfer.h"
#include "runtime/kv_quant.h"

namespace si {

Status PagedKVCache::init(const ModelConfig& cfg, const PlacementPlan& plan, uint32_t max_seq_len,
                          KVDType kv_dtype) {
    kv_dtype_ = kv_dtype;
    n_kv_heads_ = cfg.num_kv_heads;
    head_dim_ = cfg.head_dim;
    max_seq_len_ = std::max<uint32_t>(kBlockSize, max_seq_len);
    max_blocks_ = (max_seq_len_ + kBlockSize - 1) / kBlockSize;
    current_len_ = 0;
    block_table_.clear();

    const std::size_t head_stride = kv_head_stride_bytes(kv_dtype_, head_dim_);
    layers_.resize(cfg.num_layers);
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        const auto& lp = plan.layers[l];
        if (!lp.tp_shards.empty()) {
            layers_[l].shards.reserve(lp.tp_shards.size());
            for (const auto& sh : lp.tp_shards) {
                const std::size_t bytes =
                    static_cast<std::size_t>(max_blocks_) * kBlockSize * sh.kv_head_count * head_stride;
                auto k_or = sh.device->allocate(bytes, MemDomain::DeviceLocal);
                if (!k_or) return k_or.status();
                auto v_or = sh.device->allocate(bytes, MemDomain::DeviceLocal);
                if (!v_or) return v_or.status();
                layers_[l].shards.push_back(ShardKV{
                    .device = sh.device,
                    .n_kv_heads = sh.kv_head_count,
                    .k_pool = std::move(*k_or),
                    .v_pool = std::move(*v_or),
                });
            }
        } else {
            Device* dev = lp.attn_device;
            if (!dev) {
                return Status::invalid_argument("Null attn_device in PlacementPlan at layer " + std::to_string(l));
            }
            const std::size_t bytes =
                static_cast<std::size_t>(max_blocks_) * kBlockSize * n_kv_heads_ * head_stride;
            auto k_or = dev->allocate(bytes, MemDomain::DeviceLocal);
            if (!k_or) return k_or.status();
            auto v_or = dev->allocate(bytes, MemDomain::DeviceLocal);
            if (!v_or) return v_or.status();
            layers_[l].shards.push_back(ShardKV{
                .device = dev,
                .n_kv_heads = n_kv_heads_,
                .k_pool = std::move(*k_or),
                .v_pool = std::move(*v_or),
            });
        }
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
        for (const auto& s : l.shards) {
            if (s.k_pool) total += s.k_pool->size_bytes();
            if (s.v_pool) total += s.v_pool->size_bytes();
        }
    }
    return total;
}

Status PagedKVCache::ensure_blocks_for(uint32_t required_tokens) {
    std::lock_guard<std::mutex> lock(block_mu_);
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
                            const Buffer& k_new, const Buffer& v_new, uint32_t shard_idx) {
    if (layer >= layers_.size() || shard_idx >= layers_[layer].shards.size()) {
        return Status::invalid_argument("PagedKVCache layer/shard out of bounds");
    }
    Status st = ensure_blocks_for(pos_offset + seq_q);
    if (!st) return st;

    auto& lk = layers_[layer].shards[shard_idx];
    const std::size_t head_stride = kv_head_stride_bytes(kv_dtype_, head_dim_);
    const std::size_t dst_token_bytes = static_cast<std::size_t>(lk.n_kv_heads) * head_stride;

    // Fast path: 100% on-device GPU/CPU KV quantize/rotate/store (zero host round-trip!)
    // when k_new/v_new reside on the KV pool's device and logical blocks are identity-mapped.
    if (kv_dtype_ != KVDType::F32 && &k_new.device() == lk.device && &v_new.device() == lk.device) {
        Status dev_st = lk.device->op_kv_store(
            lk.device->default_stream(), k_new, v_new, *lk.k_pool, *lk.v_pool,
            KvStoreParams{
                .seq_q = seq_q,
                .n_kv_heads = lk.n_kv_heads,
                .head_dim = head_dim_,
                .dst_pos_offset = pos_offset,
                .kv_dtype = kv_dtype_,
            });
        if (dev_st.is_ok()) return Status::ok();
    }

    if (kv_dtype_ != KVDType::F32) {
        const std::size_t total_heads = static_cast<std::size_t>(seq_q) * lk.n_kv_heads;
        const std::size_t src_bytes = total_heads * head_dim_ * sizeof(float);
        std::vector<float> k_f32(total_heads * head_dim_);
        std::vector<float> v_f32(total_heads * head_dim_);
        st = k_new.device().copy_from_device(k_f32.data(), k_new, 0, src_bytes);
        if (!st) return st;
        st = v_new.device().copy_from_device(v_f32.data(), v_new, 0, src_bytes);
        if (!st) return st;

        std::vector<uint8_t> k_enc(total_heads * head_stride);
        std::vector<uint8_t> v_enc(total_heads * head_stride);
        kv_encode_heads(kv_dtype_, k_f32.data(), k_enc.data(), static_cast<uint32_t>(total_heads), head_dim_);
        kv_encode_heads(kv_dtype_, v_f32.data(), v_enc.data(), static_cast<uint32_t>(total_heads), head_dim_);

        uint32_t t = 0;
        while (t < seq_q) {
            const uint32_t pos = pos_offset + t;
            const uint32_t log_blk = pos / kBlockSize;
            const uint32_t blk_off = pos % kBlockSize;
            uint32_t phys_blk = 0;
            {
                std::lock_guard<std::mutex> lock(block_mu_);
                phys_blk = block_table_[log_blk];
            }
            const uint32_t run = std::min(seq_q - t, kBlockSize - blk_off);
            const std::size_t dst_byte =
                (static_cast<std::size_t>(phys_blk) * kBlockSize + blk_off) * dst_token_bytes;
            const std::size_t src_byte = static_cast<std::size_t>(t) * dst_token_bytes;
            const std::size_t chunk_bytes = static_cast<std::size_t>(run) * dst_token_bytes;
            st = lk.device->copy_to_device(*lk.k_pool, dst_byte, k_enc.data() + src_byte, chunk_bytes);
            if (!st) return st;
            st = lk.device->copy_to_device(*lk.v_pool, dst_byte, v_enc.data() + src_byte, chunk_bytes);
            if (!st) return st;
            t += run;
        }
        return Status::ok();
    }

    const std::size_t token_bytes = static_cast<std::size_t>(lk.n_kv_heads) * head_dim_ * sizeof(float);

    // Copy each token into its mapped physical block slot (coalesced when contiguous).
    uint32_t t = 0;
    while (t < seq_q) {
        const uint32_t pos = pos_offset + t;
        const uint32_t log_blk = pos / kBlockSize;
        const uint32_t blk_off = pos % kBlockSize;
        uint32_t phys_blk = 0;
        {
            std::lock_guard<std::mutex> lock(block_mu_);
            phys_blk = block_table_[log_blk];
        }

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
