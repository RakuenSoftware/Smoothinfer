#include "runtime/kv_cache.h"

#include <algorithm>
#include <cstring>

#include "comm/transfer.h"
#include "runtime/kv_quant.h"

namespace si {

Status PagedKVCache::init(const ModelConfig& cfg, const PlacementPlan& plan, uint32_t max_seq_len,
                          KVDType kv_dtype) {
    if (!block_mu_) block_mu_ = std::make_unique<std::mutex>();
    kv_dtype_ = kv_dtype;
    n_kv_heads_ = cfg.num_kv_heads;
    head_dim_ = cfg.head_dim;
    max_seq_len_ = std::max<uint32_t>(kBlockSize, max_seq_len);
    max_blocks_ = (max_seq_len_ + kBlockSize - 1) / kBlockSize;
    current_len_ = 0;
    block_table_.clear();
    layers_.clear();
    const uint32_t n_kv_slots = cfg.has_loop() ? cfg.num_layer_apps() : cfg.num_layers;
    kv_source_.resize(n_kv_slots);
    for (uint32_t l = 0; l < n_kv_slots; ++l) {
        kv_source_[l] = cfg.has_loop() ? l : cfg.layer_kv_src(l);
    }

    layers_.resize(n_kv_slots);
    for (uint32_t l = 0; l < n_kv_slots; ++l) {
        const uint32_t phys = cfg.has_loop() ? cfg.app_to_phys_layer(l) : l;
        // Hybrid GDN / SSM layers, shared-KV layers (Gemma 4 E2B/E4B), and Hy4.1-flash (which manages its own
        // 56x-smaller compressed MLA latent cache + IndexPool cache) do not own standard uncompressed KV pools.
        if (cfg.is_hy4_flash() || cfg.is_gdn_layer(phys) || cfg.layer_num_kv_heads(phys) == 0u || kv_source_[l] != l) continue;
        const uint32_t layer_hd = cfg.layer_hd(phys);
        layers_[l].head_dim = layer_hd;
        const std::size_t k_head_stride = kv_k_head_stride_bytes(kv_dtype_, layer_hd);
        const std::size_t v_head_stride = kv_v_head_stride_bytes(kv_dtype_, layer_hd);
        const uint32_t layer_kvh = cfg.layer_num_kv_heads(phys);
        const auto& lp = plan.layers[phys];
        if (!lp.tp_shards.empty()) {
            layers_[l].shards.reserve(lp.tp_shards.size());
            for (const auto& sh : lp.tp_shards) {
                const std::size_t k_bytes =
                    static_cast<std::size_t>(max_blocks_) * kBlockSize * sh.kv_head_count * k_head_stride;
                const std::size_t v_bytes =
                    static_cast<std::size_t>(max_blocks_) * kBlockSize * sh.kv_head_count * v_head_stride;
                auto k_or = sh.device->allocate(k_bytes, MemDomain::DeviceLocal);
                if (!k_or) return k_or.status();
                auto v_or = sh.device->allocate(v_bytes, MemDomain::DeviceLocal);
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
            const std::size_t k_bytes =
                static_cast<std::size_t>(max_blocks_) * kBlockSize * layer_kvh * k_head_stride;
            const std::size_t v_bytes =
                static_cast<std::size_t>(max_blocks_) * kBlockSize * layer_kvh * v_head_stride;
            auto k_or = dev->allocate(k_bytes, MemDomain::DeviceLocal);
            if (!k_or) return k_or.status();
            auto v_or = dev->allocate(v_bytes, MemDomain::DeviceLocal);
            if (!v_or) return v_or.status();
            layers_[l].shards.push_back(ShardKV{
                .device = dev,
                .n_kv_heads = layer_kvh,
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
    if (!block_mu_) block_mu_ = std::make_unique<std::mutex>();
    std::lock_guard<std::mutex> lock(*block_mu_);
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
    const uint32_t pl = phys_layer(layer);
    if (pl >= layers_.size() || shard_idx >= layers_[pl].shards.size()) {
        return Status::invalid_argument("PagedKVCache layer/shard out of bounds");
    }
    Status st = ensure_blocks_for(pos_offset + seq_q);
    if (!st) return st;

    auto& lk = layers_[pl].shards[shard_idx];
    const uint32_t lhd = (layers_[pl].head_dim > 0u) ? layers_[pl].head_dim : head_dim_;
    const std::size_t k_head_stride = kv_k_head_stride_bytes(kv_dtype_, lhd);
    const std::size_t v_head_stride = kv_v_head_stride_bytes(kv_dtype_, lhd);
    const std::size_t dst_k_token_bytes = static_cast<std::size_t>(lk.n_kv_heads) * k_head_stride;
    const std::size_t dst_v_token_bytes = static_cast<std::size_t>(lk.n_kv_heads) * v_head_stride;

    // Fast path: 100% on-device GPU/CPU KV quantize/rotate/store (zero host round-trip!)
    // Also accelerates single-token F32 appends by replacing 2 D2D memcpys with 1 kernel launch!
    if ((kv_dtype_ != KVDType::F32 || seq_q <= 16u) &&
        &k_new.device() == lk.device && &v_new.device() == lk.device) {
        Status dev_st = lk.device->op_kv_store(
            lk.device->default_stream(), k_new, v_new, *lk.k_pool, *lk.v_pool,
            KvStoreParams{
                .seq_q = seq_q,
                .n_kv_heads = lk.n_kv_heads,
                .head_dim = lhd,
                .dst_pos_offset = pos_offset,
                .kv_dtype = kv_dtype_,
            });
        if (dev_st.is_ok()) return Status::ok();
    }

    if (kv_dtype_ != KVDType::F32) {
        const std::size_t total_heads = static_cast<std::size_t>(seq_q) * lk.n_kv_heads;
        const std::size_t src_bytes = total_heads * lhd * sizeof(float);
        std::vector<float> k_f32(total_heads * lhd);
        std::vector<float> v_f32(total_heads * lhd);
        st = k_new.device().copy_from_device(k_f32.data(), k_new, 0, src_bytes);
        if (!st) return st;
        st = v_new.device().copy_from_device(v_f32.data(), v_new, 0, src_bytes);
        if (!st) return st;

        std::vector<uint8_t> k_enc(total_heads * k_head_stride);
        std::vector<uint8_t> v_enc(total_heads * v_head_stride);
        kv_encode_k_heads(kv_dtype_, k_f32.data(), k_enc.data(), static_cast<uint32_t>(total_heads), lhd);
        kv_encode_v_heads(kv_dtype_, v_f32.data(), v_enc.data(), static_cast<uint32_t>(total_heads), lhd);

        uint32_t t = 0;
        while (t < seq_q) {
            const uint32_t pos = pos_offset + t;
            const uint32_t log_blk = pos / kBlockSize;
            const uint32_t blk_off = pos % kBlockSize;
            uint32_t phys_blk = 0;
            {
                std::lock_guard<std::mutex> lock(*block_mu_);
                phys_blk = block_table_[log_blk];
            }
            const uint32_t run = std::min(seq_q - t, kBlockSize - blk_off);
            const std::size_t tok_idx = static_cast<std::size_t>(phys_blk) * kBlockSize + blk_off;
            st = lk.device->copy_to_device(*lk.k_pool, tok_idx * dst_k_token_bytes,
                                           k_enc.data() + static_cast<std::size_t>(t) * dst_k_token_bytes,
                                           static_cast<std::size_t>(run) * dst_k_token_bytes);
            if (!st) return st;
            st = lk.device->copy_to_device(*lk.v_pool, tok_idx * dst_v_token_bytes,
                                           v_enc.data() + static_cast<std::size_t>(t) * dst_v_token_bytes,
                                           static_cast<std::size_t>(run) * dst_v_token_bytes);
            if (!st) return st;
            t += run;
        }
        return Status::ok();
    }

    const std::size_t token_bytes = static_cast<std::size_t>(lk.n_kv_heads) * lhd * sizeof(float);

    // Coalesce contiguous physical blocks into a single async D2D copy!
    uint32_t t = 0;
    while (t < seq_q) {
        const uint32_t pos = pos_offset + t;
        const uint32_t log_blk = pos / kBlockSize;
        const uint32_t blk_off = pos % kBlockSize;
        uint32_t phys_blk = 0;
        uint32_t run = 0;
        {
            std::lock_guard<std::mutex> lock(*block_mu_);
            phys_blk = block_table_[log_blk];
            run = std::min(seq_q - t, kBlockSize - blk_off);
            uint32_t cur_log = log_blk;
            uint32_t cur_phys = phys_blk;
            while (t + run < seq_q && (cur_log + 1u) < block_table_.size() &&
                   block_table_[cur_log + 1u] == cur_phys + 1u) {
                ++cur_log;
                ++cur_phys;
                run += std::min(seq_q - (t + run), kBlockSize);
            }
        }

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

Status PagedKVCache::copy_from(const PagedKVCache& src, uint32_t num_tokens,
                               uint64_t* out_transferred_bytes) {
    if (layers_.size() != src.layers_.size() || head_dim_ != src.head_dim_) {
        return Status::invalid_argument("PagedKVCache::copy_from shape mismatch");
    }
    if (num_tokens > max_seq_len_ || num_tokens > src.max_seq_len_) {
        return Status::invalid_argument("PagedKVCache::copy_from num_tokens exceeds capacity");
    }
    reset();
    if (num_tokens == 0) {
        if (out_transferred_bytes) *out_transferred_bytes = 0;
        return Status::ok();
    }
    Status st = ensure_blocks_for(num_tokens);
    if (!st) return st;

    uint64_t total_bytes = 0;

    for (uint32_t l = 0; l < layers_.size(); ++l) {
        const auto& sl = src.layers_[l];
        auto& dl = layers_[l];
        const uint32_t lhd = (dl.head_dim > 0u) ? dl.head_dim : head_dim_;
        const std::size_t src_k_stride = kv_k_head_stride_bytes(src.kv_dtype_, lhd);
        const std::size_t src_v_stride = kv_v_head_stride_bytes(src.kv_dtype_, lhd);
        const std::size_t dst_k_stride = kv_k_head_stride_bytes(kv_dtype_, lhd);
        const std::size_t dst_v_stride = kv_v_head_stride_bytes(kv_dtype_, lhd);
        if (sl.shards.size() == dl.shards.size() && kv_dtype_ == src.kv_dtype_) {
            // Fast path: bit-preserving compressed wire transfer via TransferEngine (UMA / peer P2P / host-staged)
            for (std::size_t s = 0; s < dl.shards.size(); ++s) {
                const auto& ss = sl.shards[s];
                auto& ds = dl.shards[s];
                if (ss.n_kv_heads != ds.n_kv_heads) {
                    return Status::invalid_argument("PagedKVCache::copy_from shard head count mismatch");
                }
                const std::size_t k_bytes =
                    static_cast<std::size_t>(num_tokens) * ds.n_kv_heads * dst_k_stride;
                const std::size_t v_bytes =
                    static_cast<std::size_t>(num_tokens) * ds.n_kv_heads * dst_v_stride;
                st = ss.device->synchronize();
                if (!st) return st;
                st = TransferEngine::copy(*ss.device, *ss.k_pool, 0, *ds.device, *ds.k_pool, 0, k_bytes);
                if (!st) return st;
                st = TransferEngine::copy(*ss.device, *ss.v_pool, 0, *ds.device, *ds.v_pool, 0, v_bytes);
                if (!st) return st;
                total_bytes += k_bytes + v_bytes;
            }
        } else {
            // Cross-dtype or cross-TP-shard conversion path: gather source heads -> F32 -> re-encode to dst
            const std::size_t total_heads = static_cast<std::size_t>(num_tokens) * n_kv_heads_;
            std::vector<float> k_f32(total_heads * lhd);
            std::vector<float> v_f32(total_heads * lhd);

            uint32_t head_off = 0;
            for (const auto& ss : sl.shards) {
                const std::size_t shard_k_bytes =
                    static_cast<std::size_t>(num_tokens) * ss.n_kv_heads * src_k_stride;
                const std::size_t shard_v_bytes =
                    static_cast<std::size_t>(num_tokens) * ss.n_kv_heads * src_v_stride;
                std::vector<uint8_t> k_raw(shard_k_bytes), v_raw(shard_v_bytes);
                st = ss.device->copy_from_device(k_raw.data(), *ss.k_pool, 0, shard_k_bytes);
                if (!st) return st;
                st = ss.device->copy_from_device(v_raw.data(), *ss.v_pool, 0, shard_v_bytes);
                if (!st) return st;
                total_bytes += shard_k_bytes + shard_v_bytes;

                for (uint32_t t = 0; t < num_tokens; ++t) {
                    for (uint32_t h = 0; h < ss.n_kv_heads; ++h) {
                        const std::size_t src_k_idx = (static_cast<std::size_t>(t) * ss.n_kv_heads + h) * src_k_stride;
                        const std::size_t src_v_idx = (static_cast<std::size_t>(t) * ss.n_kv_heads + h) * src_v_stride;
                        const std::size_t dst_idx = (static_cast<std::size_t>(t) * n_kv_heads_ + (head_off + h)) * lhd;
                        kv_decode_k_head(src.kv_dtype_, k_raw.data() + src_k_idx, k_f32.data() + dst_idx, lhd, true);
                        kv_decode_v_head(src.kv_dtype_, v_raw.data() + src_v_idx, v_f32.data() + dst_idx, lhd, true);
                    }
                }
                head_off += ss.n_kv_heads;
            }

            head_off = 0;
            for (auto& ds : dl.shards) {
                const std::size_t shard_heads = static_cast<std::size_t>(num_tokens) * ds.n_kv_heads;
                std::vector<float> sk(shard_heads * lhd), sv(shard_heads * lhd);
                for (uint32_t t = 0; t < num_tokens; ++t) {
                    for (uint32_t h = 0; h < ds.n_kv_heads; ++h) {
                        const std::size_t g_idx = (static_cast<std::size_t>(t) * n_kv_heads_ + (head_off + h)) * lhd;
                        const std::size_t l_idx = (static_cast<std::size_t>(t) * ds.n_kv_heads + h) * lhd;
                        std::memcpy(sk.data() + l_idx, k_f32.data() + g_idx, lhd * sizeof(float));
                        std::memcpy(sv.data() + l_idx, v_f32.data() + g_idx, lhd * sizeof(float));
                    }
                }
                std::vector<uint8_t> k_enc(shard_heads * dst_k_stride), v_enc(shard_heads * dst_v_stride);
                kv_encode_k_heads(kv_dtype_, sk.data(), k_enc.data(), static_cast<uint32_t>(shard_heads), lhd);
                kv_encode_v_heads(kv_dtype_, sv.data(), v_enc.data(), static_cast<uint32_t>(shard_heads), lhd);
                st = ds.device->copy_to_device(*ds.k_pool, 0, k_enc.data(), k_enc.size());
                if (!st) return st;
                st = ds.device->copy_to_device(*ds.v_pool, 0, v_enc.data(), v_enc.size());
                if (!st) return st;
                head_off += ds.n_kv_heads;
            }
        }
    }

    current_len_ = num_tokens;
    if (out_transferred_bytes) *out_transferred_bytes = total_bytes;
    return Status::ok();
}

} // namespace si
