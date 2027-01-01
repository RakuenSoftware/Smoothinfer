#include "runtime/kv_cache.h"

#include <algorithm>
#include <cstring>
#include <fstream>

#include "comm/transfer.h"
#include "runtime/kv_quant.h"

namespace si {

Status PagedKVCache::init(const ModelConfig& cfg, const PlacementPlan& plan, uint32_t max_seq_len,
                          KVDType kv_dtype, const std::vector<KVDType>& layer_kv_dtypes) {
    if (!block_mu_) block_mu_ = std::make_unique<std::mutex>();
    kv_dtype_ = kv_dtype;
    kv_layout_version_ = kv_dtype_layout_version(kv_dtype);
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
        const KVDType layer_dt = (l < layer_kv_dtypes.size()) ? layer_kv_dtypes[l] : kv_dtype_;
        layers_[l].head_dim = layer_hd;
        layers_[l].kv_dtype = layer_dt;
        const std::size_t k_head_stride = kv_k_head_stride_bytes(layer_dt, layer_hd);
        const std::size_t v_head_stride = kv_v_head_stride_bytes(layer_dt, layer_hd);
        const uint32_t layer_kvh = cfg.layer_num_kv_heads(phys);
        const auto& lp = plan.layers[phys];
        if (!lp.tp_shards.empty()) {
            layers_[l].shards.reserve(lp.tp_shards.size());
            for (const auto& sh : lp.tp_shards) {
                const std::size_t k_bytes = kv_dtype_is_kpc(layer_dt)
                    ? (static_cast<std::size_t>(kv_kpc_num_pages(max_blocks_ * kBlockSize)) * sh.kv_head_count * kv_kpc_page_head_bytes(layer_dt, layer_hd))
                    : (static_cast<std::size_t>(max_blocks_) * kBlockSize * sh.kv_head_count * k_head_stride);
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
            const std::size_t k_bytes = kv_dtype_is_kpc(layer_dt)
                ? (static_cast<std::size_t>(kv_kpc_num_pages(max_blocks_ * kBlockSize)) * layer_kvh * kv_kpc_page_head_bytes(layer_dt, layer_hd))
                : (static_cast<std::size_t>(max_blocks_) * kBlockSize * layer_kvh * k_head_stride);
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


Status PagedKVCache::reallocate_layer(uint32_t layer, KVDType new_kv_dtype) {
    const uint32_t pl = phys_layer(layer);
    if (pl >= layers_.size() || layers_[pl].shards.empty()) return Status::ok();
    auto& dl = layers_[pl];
    if (dl.kv_dtype == new_kv_dtype) return Status::ok();
    if (current_len_ != 0u) {
        return Status::invalid_argument("PagedKVCache::reallocate_layer requires an empty KV cache");
    }
    const uint32_t lhd = (dl.head_dim > 0u) ? dl.head_dim : head_dim_;
    const std::size_t k_head_stride = kv_k_head_stride_bytes(new_kv_dtype, lhd);
    const std::size_t v_head_stride = kv_v_head_stride_bytes(new_kv_dtype, lhd);
    std::vector<BufferPtr> new_k, new_v;
    new_k.reserve(dl.shards.size());
    new_v.reserve(dl.shards.size());
    for (const auto& sh : dl.shards) {
        const std::size_t k_bytes = kv_dtype_is_kpc(new_kv_dtype)
            ? (static_cast<std::size_t>(kv_kpc_num_pages(max_blocks_ * kBlockSize)) * sh.n_kv_heads * kv_kpc_page_head_bytes(new_kv_dtype, lhd))
            : (static_cast<std::size_t>(max_blocks_) * kBlockSize * sh.n_kv_heads * k_head_stride);
        const std::size_t v_bytes =
            static_cast<std::size_t>(max_blocks_) * kBlockSize * sh.n_kv_heads * v_head_stride;
        auto k_or = sh.device->allocate(k_bytes, MemDomain::DeviceLocal);
        if (!k_or) return k_or.status();
        auto v_or = sh.device->allocate(v_bytes, MemDomain::DeviceLocal);
        if (!v_or) return v_or.status();
        new_k.push_back(std::move(*k_or));
        new_v.push_back(std::move(*v_or));
    }
    for (std::size_t s = 0u; s < dl.shards.size(); ++s) {
        dl.shards[s].k_pool = std::move(new_k[s]);
        dl.shards[s].v_pool = std::move(new_v[s]);
    }
    dl.kv_dtype = new_kv_dtype;
    return Status::ok();
}

void PagedKVCache::update_representative_kv_dtype() noexcept {
    if (kv_dtype_ != KVDType::Q8_INT4 && kv_dtype_ != KVDType::Q8_INT5 &&
        kv_dtype_ != KVDType::Q8_INT6 && kv_dtype_ != KVDType::Q8_INT8 &&
        !kv_dtype_is_kpc(kv_dtype_)) return;
    uint32_t cnts[7] = {};
    const KVDType order[7] = {
        KVDType::Q8_INT8, KVDType::Q8_INT6, KVDType::K6_INT6,
        KVDType::Q8_INT5, KVDType::K5_INT5, KVDType::Q8_INT4, KVDType::K4_INT4
    };
    for (const auto& l : layers_) {
        if (l.shards.empty()) continue;
        for (int k = 0; k < 7; ++k) if (l.kv_dtype == order[k]) ++cnts[k];
    }
    uint32_t best_c = 0u;
    int best_k = -1;
    for (int k = 0; k < 7; ++k) {
        if (cnts[k] > best_c) { best_c = cnts[k]; best_k = k; }
    }
    if (best_k < 0) return;
    kv_dtype_ = order[best_k];
    kv_layout_version_ = kv_dtype_layout_version(kv_dtype_);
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
    const KVDType ldt = layers_[pl].kv_dtype;
    const uint32_t lhd = (layers_[pl].head_dim > 0u) ? layers_[pl].head_dim : head_dim_;
    const std::size_t k_head_stride = kv_k_head_stride_bytes(ldt, lhd);
    const std::size_t v_head_stride = kv_v_head_stride_bytes(ldt, lhd);
    const std::size_t dst_k_token_bytes = static_cast<std::size_t>(lk.n_kv_heads) * k_head_stride;
    const std::size_t dst_v_token_bytes = static_cast<std::size_t>(lk.n_kv_heads) * v_head_stride;

    // Fast path: 100% on-device GPU/CPU KV quantize/rotate/store (zero host round-trip!)
    // Also accelerates single-token F32 appends by replacing 2 D2D memcpys with 1 kernel launch!
    if ((ldt != KVDType::F32 || seq_q <= 16u) &&
        &k_new.device() == lk.device && &v_new.device() == lk.device) {
        Status dev_st = lk.device->op_kv_store(
            lk.device->default_stream(), k_new, v_new, *lk.k_pool, *lk.v_pool,
            KvStoreParams{
                .seq_q = seq_q,
                .n_kv_heads = lk.n_kv_heads,
                .head_dim = lhd,
                .dst_pos_offset = pos_offset,
                .kv_dtype = ldt,
            });
        if (dev_st.is_ok()) return Status::ok();
    }

    if (ldt != KVDType::F32) {
        const std::size_t total_heads = static_cast<std::size_t>(seq_q) * lk.n_kv_heads;
        const std::size_t src_bytes = total_heads * lhd * sizeof(float);
        std::vector<float> k_f32(total_heads * lhd);
        std::vector<float> v_f32(total_heads * lhd);
        st = k_new.device().copy_from_device(k_f32.data(), k_new, 0, src_bytes);
        if (!st) return st;
        st = v_new.device().copy_from_device(v_f32.data(), v_new, 0, src_bytes);
        if (!st) return st;

        if (kv_dtype_is_kpc(ldt)) {
            const uint32_t pg_beg = kv_kpc_tok_page(pos_offset);
            const uint32_t pg_end = kv_kpc_tok_page(pos_offset + seq_q - 1u) + 1u;
            const std::size_t pg_row_bytes = static_cast<std::size_t>(lk.n_kv_heads) * kv_kpc_page_head_bytes(ldt, lhd);
            std::vector<uint8_t> k_pages(static_cast<std::size_t>(pg_end - pg_beg) * pg_row_bytes, 0u);
            if (kv_kpc_tok_slot(pos_offset) != 0u) {
                st = lk.device->copy_from_device(k_pages.data(), *lk.k_pool, static_cast<std::size_t>(pg_beg) * pg_row_bytes, pg_row_bytes);
                if (!st) return st;
            }
            kv_store_kpc_pages(ldt, k_f32.data(), k_pages.data(), pos_offset, seq_q, lk.n_kv_heads, lhd, pg_beg);
            st = lk.device->copy_to_device(*lk.k_pool, static_cast<std::size_t>(pg_beg) * pg_row_bytes, k_pages.data(), k_pages.size());
            if (!st) return st;
            std::vector<uint8_t> v_enc(total_heads * v_head_stride);
            kv_encode_v_heads(ldt, v_f32.data(), v_enc.data(), static_cast<uint32_t>(total_heads), lhd);
            return lk.device->copy_to_device(*lk.v_pool, static_cast<std::size_t>(pos_offset) * dst_v_token_bytes, v_enc.data(), v_enc.size());
        }
        std::vector<uint8_t> k_enc(total_heads * k_head_stride);
        std::vector<uint8_t> v_enc(total_heads * v_head_stride);
        kv_encode_k_heads(ldt, k_f32.data(), k_enc.data(), static_cast<uint32_t>(total_heads), lhd);
        kv_encode_v_heads(ldt, v_f32.data(), v_enc.data(), static_cast<uint32_t>(total_heads), lhd);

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
        const KVDType src_dt = sl.shards.empty() ? src.kv_dtype_ : sl.kv_dtype;
        const KVDType dst_dt = dl.shards.empty() ? kv_dtype_ : dl.kv_dtype;
        const uint32_t lhd = (dl.head_dim > 0u) ? dl.head_dim : head_dim_;
        const std::size_t src_k_stride = kv_k_head_stride_bytes(src_dt, lhd);
        const std::size_t src_v_stride = kv_v_head_stride_bytes(src_dt, lhd);
        const std::size_t dst_k_stride = kv_k_head_stride_bytes(dst_dt, lhd);
        const std::size_t dst_v_stride = kv_v_head_stride_bytes(dst_dt, lhd);
        if (dst_dt == src_dt &&
            (kv_dtype_layout_version(dst_dt) != kv_dtype_layout_version(src_dt) ||
             src_k_stride != dst_k_stride || src_v_stride != dst_v_stride)) {
            return Status::invalid_argument(
                "PagedKVCache::copy_from incompatible KV binary layout version/stride");
        }
        if (sl.shards.size() == dl.shards.size() && dst_dt == src_dt) {
            // Fast path: bit-preserving compressed wire transfer via TransferEngine (UMA / peer P2P / host-staged)
            for (std::size_t s = 0; s < dl.shards.size(); ++s) {
                const auto& ss = sl.shards[s];
                auto& ds = dl.shards[s];
                if (ss.n_kv_heads != ds.n_kv_heads) {
                    return Status::invalid_argument("PagedKVCache::copy_from shard head count mismatch");
                }
                const std::size_t k_bytes = kv_dtype_is_kpc(dst_dt)
                    ? (static_cast<std::size_t>(kv_kpc_num_pages(num_tokens)) * ds.n_kv_heads * kv_kpc_page_head_bytes(dst_dt, lhd))
                    : (static_cast<std::size_t>(num_tokens) * ds.n_kv_heads * dst_k_stride);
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
        } else if (dst_dt == src_dt) {
            // Same-dtype cross-TP-shard redistribution: bit-preserving raw packed head-slice gather/scatter
            // (zero dequantization, zero requantization — preserves exact SIKV v2 packed bytes across TP topologies).
            uint32_t src_total_kvh = 0u, dst_total_kvh = 0u;
            for (const auto& ss : sl.shards) src_total_kvh += ss.n_kv_heads;
            for (const auto& ds : dl.shards) dst_total_kvh += ds.n_kv_heads;
            if (src_total_kvh != dst_total_kvh) {
                return Status::invalid_argument("PagedKVCache::copy_from total KV head count mismatch");
            }
            const uint32_t k_units = kv_dtype_is_kpc(dst_dt) ? kv_kpc_num_pages(num_tokens) : num_tokens;
            const std::size_t k_unit_stride = kv_dtype_is_kpc(dst_dt) ? kv_kpc_page_head_bytes(dst_dt, lhd) : dst_k_stride;
            const std::size_t layer_k_bytes = static_cast<std::size_t>(k_units) * src_total_kvh * k_unit_stride;
            const std::size_t layer_v_bytes = static_cast<std::size_t>(num_tokens) * src_total_kvh * dst_v_stride;
            std::vector<uint8_t> k_all(layer_k_bytes), v_all(layer_v_bytes);

            uint32_t head_off = 0u;
            for (const auto& ss : sl.shards) {
                const std::size_t sk_bytes = static_cast<std::size_t>(k_units) * ss.n_kv_heads * k_unit_stride;
                const std::size_t sv_bytes = static_cast<std::size_t>(num_tokens) * ss.n_kv_heads * src_v_stride;
                std::vector<uint8_t> sk(sk_bytes), sv(sv_bytes);
                st = ss.device->synchronize();
                if (!st) return st;
                st = ss.device->copy_from_device(sk.data(), *ss.k_pool, 0, sk_bytes);
                if (!st) return st;
                st = ss.device->copy_from_device(sv.data(), *ss.v_pool, 0, sv_bytes);
                if (!st) return st;
                for (uint32_t u = 0u; u < k_units; ++u) {
                    std::memcpy(k_all.data() + (static_cast<std::size_t>(u) * src_total_kvh + head_off) * k_unit_stride,
                                sk.data() + static_cast<std::size_t>(u) * ss.n_kv_heads * k_unit_stride,
                                static_cast<std::size_t>(ss.n_kv_heads) * k_unit_stride);
                }
                for (uint32_t t = 0u; t < num_tokens; ++t) {
                    std::memcpy(v_all.data() + (static_cast<std::size_t>(t) * src_total_kvh + head_off) * dst_v_stride,
                                sv.data() + static_cast<std::size_t>(t) * ss.n_kv_heads * src_v_stride,
                                static_cast<std::size_t>(ss.n_kv_heads) * src_v_stride);
                }
                head_off += ss.n_kv_heads;
            }

            head_off = 0u;
            for (auto& ds : dl.shards) {
                const std::size_t dk_bytes = static_cast<std::size_t>(k_units) * ds.n_kv_heads * k_unit_stride;
                const std::size_t dv_bytes = static_cast<std::size_t>(num_tokens) * ds.n_kv_heads * dst_v_stride;
                std::vector<uint8_t> dk(dk_bytes), dv(dv_bytes);
                for (uint32_t u = 0u; u < k_units; ++u) {
                    std::memcpy(dk.data() + static_cast<std::size_t>(u) * ds.n_kv_heads * k_unit_stride,
                                k_all.data() + (static_cast<std::size_t>(u) * dst_total_kvh + head_off) * k_unit_stride,
                                static_cast<std::size_t>(ds.n_kv_heads) * k_unit_stride);
                }
                for (uint32_t t = 0u; t < num_tokens; ++t) {
                    std::memcpy(dv.data() + static_cast<std::size_t>(t) * ds.n_kv_heads * dst_v_stride,
                                v_all.data() + (static_cast<std::size_t>(t) * dst_total_kvh + head_off) * dst_v_stride,
                                static_cast<std::size_t>(ds.n_kv_heads) * dst_v_stride);
                }
                st = ds.device->copy_to_device(*ds.k_pool, 0, dk.data(), dk_bytes);
                if (!st) return st;
                st = ds.device->copy_to_device(*ds.v_pool, 0, dv.data(), dv_bytes);
                if (!st) return st;
                total_bytes += dk_bytes + dv_bytes;
                head_off += ds.n_kv_heads;
            }
        } else {
            // Cross-dtype conversion path: gather source heads -> F32 -> re-encode to dst
            uint32_t layer_kvh = 0u, dst_layer_kvh = 0u;
            for (const auto& ss : sl.shards) layer_kvh += ss.n_kv_heads;
            for (const auto& ds : dl.shards) dst_layer_kvh += ds.n_kv_heads;
            if (layer_kvh != dst_layer_kvh) {
                return Status::invalid_argument("PagedKVCache::copy_from total KV head count mismatch");
            }
            if (layer_kvh == 0u) continue;
            const std::size_t total_heads = static_cast<std::size_t>(num_tokens) * layer_kvh;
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

                if (kv_dtype_is_kpc(src_dt)) {
                    k_raw.resize(static_cast<std::size_t>(kv_kpc_num_pages(num_tokens)) * ss.n_kv_heads * kv_kpc_page_head_bytes(src_dt, lhd));
                    st = ss.device->copy_from_device(k_raw.data(), *ss.k_pool, 0, k_raw.size());
                    if (!st) return st;
                }
                for (uint32_t t = 0; t < num_tokens; ++t) {
                    for (uint32_t h = 0; h < ss.n_kv_heads; ++h) {
                        const std::size_t src_v_idx = (static_cast<std::size_t>(t) * ss.n_kv_heads + h) * src_v_stride;
                        const std::size_t dst_idx = (static_cast<std::size_t>(t) * layer_kvh + (head_off + h)) * lhd;
                        if (kv_dtype_is_kpc(src_dt)) {
                            kv_decode_kpc_head(src_dt, k_raw.data(), t, h, ss.n_kv_heads, lhd, k_f32.data() + dst_idx);
                        } else {
                            const std::size_t src_k_idx = (static_cast<std::size_t>(t) * ss.n_kv_heads + h) * src_k_stride;
                            kv_decode_k_head(src_dt, k_raw.data() + src_k_idx, k_f32.data() + dst_idx, lhd, true);
                        }
                        kv_decode_v_head(src_dt, v_raw.data() + src_v_idx, v_f32.data() + dst_idx, lhd, true);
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
                        const std::size_t g_idx = (static_cast<std::size_t>(t) * layer_kvh + (head_off + h)) * lhd;
                        const std::size_t l_idx = (static_cast<std::size_t>(t) * ds.n_kv_heads + h) * lhd;
                        std::memcpy(sk.data() + l_idx, k_f32.data() + g_idx, lhd * sizeof(float));
                        std::memcpy(sv.data() + l_idx, v_f32.data() + g_idx, lhd * sizeof(float));
                    }
                }
                const std::size_t k_enc_bytes = kv_dtype_is_kpc(dst_dt)
                    ? (static_cast<std::size_t>(kv_kpc_num_pages(num_tokens)) * ds.n_kv_heads * kv_kpc_page_head_bytes(dst_dt, lhd))
                    : (static_cast<std::size_t>(num_tokens) * ds.n_kv_heads * dst_k_stride);
                std::vector<uint8_t> k_enc(k_enc_bytes, 0u);
                std::vector<uint8_t> v_enc(shard_heads * dst_v_stride);
                if (kv_dtype_is_kpc(dst_dt)) {
                    kv_store_kpc_pages(dst_dt, sk.data(), k_enc.data(), 0u, num_tokens, ds.n_kv_heads, lhd);
                } else {
                    kv_encode_k_heads(dst_dt, sk.data(), k_enc.data(), static_cast<uint32_t>(shard_heads), lhd);
                }
                kv_encode_v_heads(dst_dt, sv.data(), v_enc.data(), static_cast<uint32_t>(shard_heads), lhd);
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

namespace {
struct KVLayerFileHeader {
    uint32_t layer_idx = 0u;
    uint32_t head_dim = 0u;
    uint32_t n_kv_heads = 0u;
    uint32_t k_head_stride_bytes = 0u;
    uint32_t v_head_stride_bytes = 0u;
    uint32_t active = 0u;
};
} // namespace

Status PagedKVCache::save_to_file(const std::string& path) const {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return Status::io_error("PagedKVCache::save_to_file failed to open " + path);
    const KVBinaryLayoutDescriptor hdr = layout_descriptor();
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    for (uint32_t l = 0; l < layers_.size(); ++l) {
        const auto& dl = layers_[l];
        const bool active = !dl.shards.empty();
        const uint32_t lhd = (dl.head_dim > 0u) ? dl.head_dim : head_dim_;
        uint32_t total_kvh = 0u;
        for (const auto& sh : dl.shards) total_kvh += sh.n_kv_heads;
        const KVDType ldt = active ? dl.kv_dtype : kv_dtype_;
        const std::size_t k_stride = kv_k_head_stride_bytes(ldt, lhd);
        const std::size_t v_stride = kv_v_head_stride_bytes(ldt, lhd);
        KVLayerFileHeader lh{
            .layer_idx = l,
            .head_dim = lhd,
            .n_kv_heads = total_kvh,
            .k_head_stride_bytes = static_cast<uint32_t>(k_stride),
            .v_head_stride_bytes = static_cast<uint32_t>(v_stride),
            .active = active ? 1u : 0u,
        };
        ofs.write(reinterpret_cast<const char*>(&lh), sizeof(lh));
        if (!active || current_len_ == 0u) continue;
        // Gather across shards in contiguous [token][head][stride] order (portable across TP topologies!)
        const uint32_t k_units = kv_dtype_is_kpc(ldt) ? kv_kpc_num_pages(current_len_) : current_len_;
        const std::size_t k_unit_stride = kv_dtype_is_kpc(ldt) ? kv_kpc_page_head_bytes(ldt, lhd) : k_stride;
        const std::size_t layer_k_bytes = static_cast<std::size_t>(k_units) * total_kvh * k_unit_stride;
        const std::size_t layer_v_bytes = static_cast<std::size_t>(current_len_) * total_kvh * v_stride;
        std::vector<uint8_t> k_all(layer_k_bytes), v_all(layer_v_bytes);
        uint32_t h_off = 0u;
        for (const auto& sh : dl.shards) {
            const std::size_t sk_bytes = static_cast<std::size_t>(k_units) * sh.n_kv_heads * k_unit_stride;
            const std::size_t sv_bytes = static_cast<std::size_t>(current_len_) * sh.n_kv_heads * v_stride;
            std::vector<uint8_t> sk(sk_bytes), sv(sv_bytes);
            Status st = sh.device->copy_from_device(sk.data(), *sh.k_pool, 0, sk_bytes);
            if (!st) return st;
            st = sh.device->copy_from_device(sv.data(), *sh.v_pool, 0, sv_bytes);
            if (!st) return st;
            for (uint32_t u = 0; u < k_units; ++u) {
                std::memcpy(k_all.data() + (static_cast<std::size_t>(u) * total_kvh + h_off) * k_unit_stride,
                            sk.data() + static_cast<std::size_t>(u) * sh.n_kv_heads * k_unit_stride,
                            static_cast<std::size_t>(sh.n_kv_heads) * k_unit_stride);
            }
            for (uint32_t t = 0; t < current_len_; ++t) {
                std::memcpy(v_all.data() + (static_cast<std::size_t>(t) * total_kvh + h_off) * v_stride,
                            sv.data() + static_cast<std::size_t>(t) * sh.n_kv_heads * v_stride,
                            static_cast<std::size_t>(sh.n_kv_heads) * v_stride);
            }
            h_off += sh.n_kv_heads;
        }
        ofs.write(reinterpret_cast<const char*>(k_all.data()), static_cast<std::streamsize>(k_all.size()));
        ofs.write(reinterpret_cast<const char*>(v_all.data()), static_cast<std::streamsize>(v_all.size()));
    }
    if (!ofs.good()) return Status::io_error("PagedKVCache::save_to_file write failed for " + path);
    return Status::ok();
}

Status PagedKVCache::load_from_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return Status::io_error("PagedKVCache::load_from_file failed to open " + path);
    KVBinaryLayoutDescriptor hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs.good()) return Status::invalid_argument("PagedKVCache::load_from_file truncated SIKV header");
    if (hdr.magic != kKVBinaryMagic) {
        return Status::invalid_argument("PagedKVCache::load_from_file invalid magic (expected SIKV)");
    }
    const KVBinaryLayoutDescriptor expected = layout_descriptor();
    if (!kv_layout_descriptor_matches(hdr, expected)) {
        return Status::invalid_argument(
            "PagedKVCache::load_from_file incompatible KV binary layout: file(fmt=" +
            std::to_string(hdr.format_version) + ", dt=" + std::to_string(hdr.kv_dtype) +
            ", layout_ver=" + std::to_string(hdr.kv_layout_version) +
            ", k_stride=" + std::to_string(hdr.k_head_stride_bytes) +
            ", v_stride=" + std::to_string(hdr.v_head_stride_bytes) +
            ") != runtime(fmt=" + std::to_string(expected.format_version) +
            ", dt=" + std::to_string(expected.kv_dtype) +
            ", layout_ver=" + std::to_string(expected.kv_layout_version) +
            ", k_stride=" + std::to_string(expected.k_head_stride_bytes) +
            ", v_stride=" + std::to_string(expected.v_head_stride_bytes) + ")");
    }
    if (hdr.seq_len > max_seq_len_) {
        return Status::out_of_memory("PagedKVCache::load_from_file seq_len exceeds max_seq_len");
    }
    reset();
    if (hdr.seq_len > 0u) {
        Status st = ensure_blocks_for(hdr.seq_len);
        if (!st) return st;
    }
    for (uint32_t l = 0; l < layers_.size(); ++l) {
        KVLayerFileHeader lh{};
        ifs.read(reinterpret_cast<char*>(&lh), sizeof(lh));
        if (!ifs.good()) return Status::invalid_argument("PagedKVCache::load_from_file truncated layer header");
        auto& dl = layers_[l];
        const bool active = !dl.shards.empty();
        const uint32_t lhd = (dl.head_dim > 0u) ? dl.head_dim : head_dim_;
        uint32_t total_kvh = 0u;
        for (const auto& sh : dl.shards) total_kvh += sh.n_kv_heads;
        const KVDType ldt = active ? dl.kv_dtype : kv_dtype_;
        const std::size_t k_stride = kv_k_head_stride_bytes(ldt, lhd);
        const std::size_t v_stride = kv_v_head_stride_bytes(ldt, lhd);
        if (lh.layer_idx != l || lh.active != (active ? 1u : 0u) || lh.head_dim != lhd ||
            lh.n_kv_heads != total_kvh || lh.k_head_stride_bytes != k_stride || lh.v_head_stride_bytes != v_stride) {
            return Status::invalid_argument("PagedKVCache::load_from_file layer " + std::to_string(l) +
                                            " binary layout/stride mismatch");
        }
        if (!active || hdr.seq_len == 0u) continue;
        const uint32_t k_units = kv_dtype_is_kpc(ldt) ? kv_kpc_num_pages(hdr.seq_len) : hdr.seq_len;
        const std::size_t k_unit_stride = kv_dtype_is_kpc(ldt) ? kv_kpc_page_head_bytes(ldt, lhd) : k_stride;
        const std::size_t layer_k_bytes = static_cast<std::size_t>(k_units) * total_kvh * k_unit_stride;
        const std::size_t layer_v_bytes = static_cast<std::size_t>(hdr.seq_len) * total_kvh * v_stride;
        std::vector<uint8_t> k_all(layer_k_bytes), v_all(layer_v_bytes);
        ifs.read(reinterpret_cast<char*>(k_all.data()), static_cast<std::streamsize>(k_all.size()));
        ifs.read(reinterpret_cast<char*>(v_all.data()), static_cast<std::streamsize>(v_all.size()));
        if (!ifs.good()) return Status::invalid_argument("PagedKVCache::load_from_file truncated KV payload");
        uint32_t h_off = 0u;
        for (auto& sh : dl.shards) {
            const std::size_t sk_bytes = static_cast<std::size_t>(k_units) * sh.n_kv_heads * k_unit_stride;
            const std::size_t sv_bytes = static_cast<std::size_t>(hdr.seq_len) * sh.n_kv_heads * v_stride;
            std::vector<uint8_t> sk(sk_bytes), sv(sv_bytes);
            for (uint32_t u = 0; u < k_units; ++u) {
                std::memcpy(sk.data() + static_cast<std::size_t>(u) * sh.n_kv_heads * k_unit_stride,
                            k_all.data() + (static_cast<std::size_t>(u) * total_kvh + h_off) * k_unit_stride,
                            static_cast<std::size_t>(sh.n_kv_heads) * k_unit_stride);
            }
            for (uint32_t t = 0; t < hdr.seq_len; ++t) {
                std::memcpy(sv.data() + static_cast<std::size_t>(t) * sh.n_kv_heads * v_stride,
                            v_all.data() + (static_cast<std::size_t>(t) * total_kvh + h_off) * v_stride,
                            static_cast<std::size_t>(sh.n_kv_heads) * v_stride);
            }
            Status st = sh.device->copy_to_device(*sh.k_pool, 0, sk.data(), sk_bytes);
            if (!st) return st;
            st = sh.device->copy_to_device(*sh.v_pool, 0, sv.data(), sv_bytes);
            if (!st) return st;
            h_off += sh.n_kv_heads;
        }
    }
    current_len_ = hdr.seq_len;
    return Status::ok();
}

} // namespace si
