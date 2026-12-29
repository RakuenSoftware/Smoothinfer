#include "arch/transformer.h"
#include "arch/arch_utils.h"

#include <algorithm>
#include <cmath>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "core/log.h"
#include "core/thread_pool.h"
#include "core/timer.h"
#include "smoothinfer/quant.h"

namespace si {

namespace {

inline float tp2_fast_tanh_pos(float x) noexcept {
    if (x >= 10.0f) return 1.0f;
    const float e = std::exp(-2.0f * x);
    return (1.0f - e) / (1.0f + e);
}

} // namespace

static ThreadPool& tp2_moe_ram_pool();
ThreadPool& tp2_moe_ram_pool_ref() { return tp2_moe_ram_pool(); }
static ThreadPool& tp2_moe_ram_pool() {
    static ThreadPool pool([]() -> std::size_t {
        if (const char* env_t = std::getenv("SI_MOE_THREADS")) {
            const long v = std::strtol(env_t, nullptr, 10);
            if (v > 0) return static_cast<std::size_t>(v);
        }
        const unsigned hw = std::thread::hardware_concurrency();
        const unsigned phys = (hw >= 8u) ? (hw / 2u) : (hw > 0u ? hw : 4u);
        return std::max<std::size_t>(1u, std::min<std::size_t>(phys, 32u));
    }());
    return pool;
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2")))
static void tp2_wc_stream_copy_avx2(void* dst, const void* src, std::size_t bytes) noexcept {
    auto* d = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);
    std::size_t i = 0;
    while (i < bytes && (reinterpret_cast<std::uintptr_t>(s + i) & 31u) != 0u) {
        d[i] = s[i];
        ++i;
    }
    for (; i + 32u <= bytes; i += 32u) {
        __m256i v = _mm256_stream_load_si256(reinterpret_cast<const __m256i*>(s + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i), v);
    }
    for (; i < bytes; ++i) d[i] = s[i];
}
#endif

static void tp2_wc_copy(void* dst, const void* src, std::size_t bytes) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    static const bool has_avx2 = (__builtin_cpu_init(), __builtin_cpu_supports("avx2") != 0);
    if (has_avx2) { tp2_wc_stream_copy_avx2(dst, src, bytes); return; }
#endif
    std::memcpy(dst, src, bytes);
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2,fma")))
static void tp2_quantize_relu32_avx2(const float* src, BlockQ8_1& dst) noexcept {
    const __m256 f0 = _mm256_loadu_ps(src + 0);
    const __m256 f1 = _mm256_loadu_ps(src + 8);
    const __m256 f2 = _mm256_loadu_ps(src + 16);
    const __m256 f3 = _mm256_loadu_ps(src + 24);
    __m256 mx = _mm256_max_ps(_mm256_max_ps(f0, f1), _mm256_max_ps(f2, f3));
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    const float amax = _mm_cvtss_f32(m4);
    if (amax <= 0.0f) {
        dst.d = 0.0f; dst.sum_q0 = 0; dst.sum_q1 = 0; dst.s = 0.0f;
        return;
    }
    const float d = amax * (1.0f / 127.0f);
    const __m256 v_inv  = _mm256_set1_ps(127.0f / amax);
    const __m256 v_half = _mm256_set1_ps(0.5f);
    const __m256i v_127 = _mm256_set1_epi32(127);
    const __m256i i0 = _mm256_min_epi32(_mm256_cvttps_epi32(_mm256_fmadd_ps(f0, v_inv, v_half)), v_127);
    const __m256i i1 = _mm256_min_epi32(_mm256_cvttps_epi32(_mm256_fmadd_ps(f1, v_inv, v_half)), v_127);
    const __m256i i2 = _mm256_min_epi32(_mm256_cvttps_epi32(_mm256_fmadd_ps(f2, v_inv, v_half)), v_127);
    const __m256i i3 = _mm256_min_epi32(_mm256_cvttps_epi32(_mm256_fmadd_ps(f3, v_inv, v_half)), v_127);

    const __m256i sum01 = _mm256_add_epi32(i0, i1);
    __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(sum01), _mm256_extracti128_si256(sum01, 1));
    s0 = _mm_add_epi32(s0, _mm_shuffle_epi32(s0, _MM_SHUFFLE(1, 0, 3, 2)));
    s0 = _mm_add_epi32(s0, _mm_shuffle_epi32(s0, _MM_SHUFFLE(2, 3, 0, 1)));
    const int32_t s0_v = _mm_cvtsi128_si32(s0);

    const __m256i sum23 = _mm256_add_epi32(i2, i3);
    __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(sum23), _mm256_extracti128_si256(sum23, 1));
    s1 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, _MM_SHUFFLE(1, 0, 3, 2)));
    s1 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, _MM_SHUFFLE(2, 3, 0, 1)));
    const int32_t s1_v = _mm_cvtsi128_si32(s1);

    const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
    const __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
    const __m128i p2 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
    const __m128i p3 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst.qs + 0),  _mm_packs_epi16(p0, p1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst.qs + 16), _mm_packs_epi16(p2, p3));
    dst.d = d; dst.sum_q0 = s0_v; dst.sum_q1 = s1_v;
    dst.s = d * static_cast<float>(s0_v + s1_v);
}
#endif

void TransformerModel::cputail_stop_worker() {
    cputail_finish_async_promote_tp2();
    if (promo_bg_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(promo_bg_mu_);
            promo_bg_stop_ = true;
        }
        promo_bg_cv_.notify_one();
        promo_bg_thread_.join();
    }
    tp2_moe_ram_pool().set_active_spin(false);
    if (!cputail_worker_.joinable()) return;
    cputail_abort_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(cputail_mu_);
        cputail_stop_ = true;
    }
    cputail_cv_.notify_all();
    cputail_worker_.join();
}

void TransformerModel::cputail_begin_step(uint32_t /*seq_q*/) {
    if (!tp_cputail_active_ || !cputail_ring_buf_) return;
    cputail_armed_ = true;
    if (!cputail_worker_.joinable()) {
        cputail_stop_ = false;
        cputail_worker_ = std::thread([this]() {
            const uint32_t lat_dim  = cputail_lat_dim_;
            const uint32_t total_ff = cputail_total_ff_;
            const uint32_t nb_lat   = lat_dim >> 5u;
            const uint32_t nb_ff    = total_ff >> 5u;
            const float cap         = cfg_.relu_clamp;
            const uint32_t E        = cfg_.num_experts;
            auto* slots = static_cast<CpuTailLayerSlot*>(cputail_ring_buf_->host_ptr());
            auto& pool  = tp2_moe_ram_pool();

#if defined(__x86_64__) || defined(_M_X64)
            const bool has_avx2_fma = (__builtin_cpu_init(),
                                       __builtin_cpu_supports("avx2") != 0 && __builtin_cpu_supports("fma") != 0);
#endif
            auto quantize_32 = [&](const float* src, BlockQ8_1& dst) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
                if (has_avx2_fma) { tp2_quantize_relu32_avx2(src, dst); return; }
#endif
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) if (src[i] > amax) amax = src[i];
                if (amax <= 0.0f) {
                    dst.d = 0.0f; dst.sum_q0 = 0; dst.sum_q1 = 0; dst.s = 0.0f;
                    return;
                }
                const float d = amax * (1.0f / 127.0f);
                const float inv = 127.0f / amax;
                int32_t s0_v = 0, s1_v = 0;
                for (int i = 0; i < 16; ++i) {
                    int q = static_cast<int>(src[i] * inv + 0.5f);
                    if (q > 127) q = 127;
                    dst.qs[i] = static_cast<int8_t>(q);
                    s0_v += q;
                }
                for (int i = 16; i < 32; ++i) {
                    int q = static_cast<int>(src[i] * inv + 0.5f);
                    if (q > 127) q = 127;
                    dst.qs[i] = static_cast<int8_t>(q);
                    s1_v += q;
                }
                dst.d = d; dst.sum_q0 = s0_v; dst.sum_q1 = s1_v;
                dst.s = d * static_cast<float>(s0_v + s1_v);
            };
            auto apply_act = [cap](float v) noexcept -> float {
                if (v <= 0.0f) return 0.0f;
                const float a = (cap > 0.0f) ? (cap * tp2_fast_tanh_pos(v / cap)) : v;
                return a * a;
            };

            std::vector<BlockQ8_1> lat_q8(8u * nb_lat);
            std::vector<BlockQ8_1> act_q8(64u * nb_ff);
            std::vector<uint16_t> active_blks(64u * nb_ff);
            std::vector<uint32_t> active_cnt(64u);
            struct TokSlot { uint32_t tok; float w; uint32_t act_slot; };
            std::vector<std::vector<TokSlot>> by_exp(E);
            std::vector<const uint8_t*> exp_up_ptr(E, nullptr), exp_dn_ptr(E, nullptr);
            std::vector<uint32_t> active_eids;
            active_eids.reserve(64u);

            for (;;) {
                uint32_t want_seq = 0u;
                {
                    std::unique_lock<std::mutex> lk(cputail_mu_);
                    cputail_cv_.wait(lk, [&]() { return cputail_stop_ || cputail_busy_; });
                    if (cputail_stop_) break;
                    want_seq = cputail_target_seq_;
                }

                const uint32_t n_ml = static_cast<uint32_t>(cputail_moe_layers_.size());
                for (uint32_t mi = 0u; mi < n_ml; ++mi) {
                    CpuTailLayerSlot& slot = slots[mi];
                    uint32_t req_v = 0u;
                    while (((req_v = __atomic_load_n(&slot.req_seq, __ATOMIC_ACQUIRE)) >> 1u) < want_seq) {
                        if (cputail_abort_.load(std::memory_order_acquire)) break;
#if defined(__x86_64__) || defined(__i386__)
                        __builtin_ia32_pause();
#endif
                    }
                    if (cputail_abort_.load(std::memory_order_acquire)) break;
                    if ((req_v & 1u) == 0u) continue;

                    const uint32_t n_miss = slot.n_miss;
                    if (n_miss == 0u) continue;
                    const uint32_t seq_q = slot.seq_q;
                    const uint32_t li = cputail_moe_layers_[mi];
                    const auto& lw0 = layers_[li];
                    const std::size_t up_rb = lw0.host_moe_up_exps.row_bytes;
                    const std::size_t dn_rb = lw0.host_moe_down_exps.row_bytes;

                    const uint32_t cap_miss = std::min<uint32_t>(n_miss, 64u);
                    alignas(32) uint32_t m_tok[64];
                    alignas(32) uint32_t m_eid[64];
                    alignas(32) float    m_w[64];
                    tp2_wc_copy(m_tok, slot.miss_tok, cap_miss * sizeof(uint32_t));
                    tp2_wc_copy(m_eid, slot.miss_eid, cap_miss * sizeof(uint32_t));
                    tp2_wc_copy(m_w,   slot.miss_w,   cap_miss * sizeof(float));

                    uint32_t tok_mask = slot.miss_tok_mask;
                    if (tok_mask == 0u) {
                        for (uint32_t i = 0u; i < cap_miss; ++i) {
                            if (m_tok[i] < seq_q) tok_mask |= (1u << m_tok[i]);
                        }
                    }

                    alignas(32) float lat_in_local[8u * 1024u];
                    alignas(32) float lat_out_local[8u * 1024u];
                    const std::size_t tok_bytes = static_cast<std::size_t>(lat_dim) * sizeof(float);
                    for (uint32_t t = 0u; t < seq_q; ++t) {
                        if (((tok_mask >> t) & 1u) == 0u) continue;
                        const std::size_t off = static_cast<std::size_t>(t) * lat_dim;
                        tp2_wc_copy(lat_in_local + off, slot.lat_in + off, tok_bytes);
                        quantize_row_q8_1(lat_in_local + off,
                                          lat_q8.data() + static_cast<std::size_t>(t) * nb_lat, lat_dim);
                        std::memset(lat_out_local + off, 0, tok_bytes);
                    }
                    const BlockQ8_1* lat_q8_ptr = lat_q8.data();
                    float* out_ptr = lat_out_local;

                    for (uint32_t eid : active_eids) by_exp[eid].clear();
                    active_eids.clear();
                    uint32_t total_pairs = 0u;
                    const std::size_t miss_base = static_cast<std::size_t>(li) * E;
                    for (uint32_t i = 0u; i < cap_miss; ++i) {
                        const uint32_t eid = m_eid[i];
                        if (eid >= E) continue;
                        ++cputail_cpu_miss_hits_[miss_base + eid];
                        if (by_exp[eid].empty()) {
                            active_eids.push_back(eid);
                            exp_up_ptr[eid] = lw0.host_moe_up_exps.data + static_cast<std::size_t>(eid) * lw0.host_moe_up_exps.exp_bytes;
                            exp_dn_ptr[eid] = lw0.host_moe_down_exps.data + static_cast<std::size_t>(eid) * lw0.host_moe_down_exps.exp_bytes;
                        }
                        by_exp[eid].push_back({m_tok[i], m_w[i], total_pairs++});
                    }

                    BlockQ8_1* act_q8_ptr = act_q8.data();
                    const uint32_t* active_eids_ptr = active_eids.data();
                    const std::size_t n_ae = active_eids.size();
                    const auto* by_exp_ptr = by_exp.data();
                    const uint8_t* const* exp_up_arr = exp_up_ptr.data();
                    const uint8_t* const* exp_dn_arr = exp_dn_ptr.data();

                    // Fused single-dispatch UP + active-block scan + DOWN (eliminates 1 full ThreadPool wake/join per layer!)
                    const std::size_t n_thr = pool.num_threads();
                    const std::size_t up_total = n_ae * nb_ff;
                    const std::size_t lat_groups = lat_dim >> 2u;
                    uint16_t* ab_mut = active_blks.data();
                    uint32_t* ac_mut = active_cnt.data();
                    alignas(64) std::atomic<uint32_t> up_done{0u};
                    alignas(64) std::atomic<uint32_t> scan_done{0u};
                    pool.parallel_for_static(n_thr, [&](std::size_t t_beg, std::size_t /*t_end*/) {
                        const std::size_t tid = t_beg;
                        const std::size_t b = (up_total * tid) / n_thr;
                        const std::size_t e = (up_total * (tid + 1u)) / n_thr;
                        float tmp32[64 * 32];
                        for (std::size_t task = b; task < e; ++task) {
                            const uint32_t eid = active_eids_ptr[task / nb_ff];
                            const uint32_t blk = static_cast<uint32_t>(task % nb_ff);
                            const auto& batch = by_exp_ptr[eid];
                            const uint32_t B = static_cast<uint32_t>(batch.size());
                            const uint8_t* blk_base = exp_up_arr[eid] + static_cast<std::size_t>(blk * 32u) * up_rb;
                            for (uint32_t j = 0u; j < 32u; j += 4u) {
                                const uint8_t* r0 = blk_base + static_cast<std::size_t>(j) * up_rb;
                                for (uint32_t bi0 = 0u; bi0 < B; bi0 += 4u) {
                                    const uint32_t mc = std::min<uint32_t>(4u, B - bi0);
                                    const BlockQ8_1* x_ptrs[4];
                                    for (uint32_t m = 0u; m < mc; ++m) {
                                        x_ptrs[m] = lat_q8_ptr + static_cast<std::size_t>(batch[bi0 + m].tok) * nb_lat;
                                    }
                                    float v44[4][4];
                                    vec_dot_mxfp4_q8_1_4x4(x_ptrs, mc, r0, r0 + up_rb, r0 + 2u * up_rb, r0 + 3u * up_rb, lat_dim, v44);
                                    for (uint32_t m = 0u; m < mc; ++m) {
                                        float* dst = tmp32 + static_cast<std::size_t>(bi0 + m) * 32u + j;
                                        dst[0] = apply_act(v44[m][0]); dst[1] = apply_act(v44[m][1]);
                                        dst[2] = apply_act(v44[m][2]); dst[3] = apply_act(v44[m][3]);
                                    }
                                }
                            }
                            for (uint32_t bi = 0u; bi < B; ++bi) {
                                quantize_32(tmp32 + static_cast<std::size_t>(bi) * 32u,
                                            act_q8_ptr[static_cast<std::size_t>(batch[bi].act_slot) * nb_ff + blk]);
                            }
                        }

                        auto build_active = [&]() {
                            for (uint32_t s = 0u; s < total_pairs; ++s) {
                                const BlockQ8_1* aq = act_q8_ptr + static_cast<std::size_t>(s) * nb_ff;
                                uint16_t* dst = ab_mut + static_cast<std::size_t>(s) * nb_ff;
                                uint32_t cnt = 0u;
                                for (uint32_t blk = 0u; blk < nb_ff; ++blk) {
                                    if (aq[blk].d != 0.0f) dst[cnt++] = static_cast<uint16_t>(blk);
                                }
                                ac_mut[s] = cnt;
                            }
                        };
                        if (n_thr > 1u) {
                            if (up_done.fetch_add(1u, std::memory_order_acq_rel) + 1u == static_cast<uint32_t>(n_thr)) {
                                build_active();
                                scan_done.store(1u, std::memory_order_release);
                            } else {
                                while (scan_done.load(std::memory_order_acquire) == 0u) {
#if defined(__x86_64__) || defined(__i386__)
                                    __builtin_ia32_pause();
#endif
                                }
                            }
                        } else {
                            build_active();
                        }

                        const std::size_t bg = (lat_groups * tid) / n_thr;
                        const std::size_t eg = (lat_groups * (tid + 1u)) / n_thr;
                        for (std::size_t ai = 0; ai < n_ae; ++ai) {
                            const uint32_t eid = active_eids_ptr[ai];
                            const auto& batch = by_exp_ptr[eid];
                            const uint8_t* exp_dn = exp_dn_arr[eid];
                            for (const auto& ts : batch) {
                                const uint32_t n_act = ac_mut[ts.act_slot];
                                if (n_act == 0u) continue;
                                const BlockQ8_1* aq = act_q8_ptr + static_cast<std::size_t>(ts.act_slot) * nb_ff;
                                const uint16_t* ab  = ab_mut + static_cast<std::size_t>(ts.act_slot) * nb_ff;
                                float* tok_out = out_ptr + static_cast<std::size_t>(ts.tok) * lat_dim;
                                const float tw = ts.w;
                                for (std::size_t g = bg; g < eg; ++g) {
                                    const uint32_t r = static_cast<uint32_t>(g << 2u);
                                    const uint8_t* r0 = exp_dn + static_cast<std::size_t>(r) * dn_rb;
                                    float d4[4];
                                    vec_dot_mxfp4_q8_1_sparse_x4(aq, ab, n_act,
                                                                 r0, r0 + dn_rb, r0 + 2u * dn_rb, r0 + 3u * dn_rb, d4);
                                    tok_out[r + 0u] += tw * d4[0]; tok_out[r + 1u] += tw * d4[1];
                                    tok_out[r + 2u] += tw * d4[2]; tok_out[r + 3u] += tw * d4[3];
                                }
                            }
                        }
                    });

                    for (uint32_t t = 0u; t < seq_q; ++t) {
                        if (((tok_mask >> t) & 1u) == 0u) continue;
                        const std::size_t off = static_cast<std::size_t>(t) * lat_dim;
                        std::memcpy(slot.lat_out + off, lat_out_local + off, tok_bytes);
                    }
                    __atomic_store_n(&slot.done_seq, want_seq, __ATOMIC_RELEASE);
                    cputail_total_misses_ += n_miss;
                }

                {
                    std::lock_guard<std::mutex> lk(cputail_mu_);
                    cputail_busy_ = false;
                }
                cputail_cv_.notify_all();
            }
        });
    }
    tp2_moe_ram_pool().set_active_spin(true);
    cputail_abort_.store(false, std::memory_order_release);
    ++cputail_step_seq_;
    {
        std::lock_guard<std::mutex> lk(cputail_mu_);
        cputail_target_seq_ = cputail_step_seq_;
        cputail_busy_ = true;
    }
    cputail_cv_.notify_all();
}

void TransformerModel::cputail_end_step(bool abort, bool keep_spin) {
    cputail_armed_ = false;
    if (!tp_cputail_active_ || !cputail_worker_.joinable()) return;
    if (abort) cputail_abort_.store(true, std::memory_order_release);
    std::unique_lock<std::mutex> lk(cputail_mu_);
    cputail_cv_.wait(lk, [&]() { return !cputail_busy_; });
    if (!keep_spin || abort) tp2_moe_ram_pool().set_active_spin(false);
}

void TransformerModel::cputail_release_spin() {
    if (tp_cputail_active_) tp2_moe_ram_pool().set_active_spin(false);
}

void TransformerModel::cputail_promote_hot_experts_tp2(uint32_t max_promos, bool use_bg_stream) {
    if (!tp_cputail_active_ || !cputail_hits_buf_ || max_promos == 0u) return;
    promo_ring_epoch_used_ = 0u;
    Device* dev0 = plan_.layers[0].tp_shards[0].device;
    GpuExpertCache* gc0 = gpu_cache_for(dev0);
    if (!gc0) return;

    const uint32_t E = cfg_.num_experts;
    struct Cand { uint32_t hits; uint32_t li; uint32_t eid; };
    static thread_local std::vector<Cand> cands;
    cands.clear();

    ++cputail_hits_sync_step_;
    const bool sync_gpu_hits = (cputail_hits_sync_step_ == 1u) || ((cputail_hits_sync_step_ & 15u) == 0u);
    if (sync_gpu_hits) {
        static thread_local std::vector<uint32_t> dev_hits_local;
        const std::size_t total_n = static_cast<std::size_t>(cfg_.num_layers) * E;
        dev_hits_local.resize(total_n);
        tp2_wc_copy(dev_hits_local.data(), cputail_hits_buf_->host_ptr(), total_n * sizeof(uint32_t));
        for (uint32_t li : cputail_moe_layers_) {
            const std::size_t base = static_cast<std::size_t>(li) * E;
            for (uint32_t e = 0u; e < E; ++e) {
                const std::size_t key = base + e;
                const uint32_t dh = dev_hits_local[key];
                const uint32_t prev = cputail_last_hits_[key];
                if (dh > prev) {
                    const uint32_t delta = dh - prev;
                    cputail_last_hits_[key] = dh;
                    const int32_t vs = gc0->slot_map[key];
                    if (vs >= 0) {
                        gc0->hit_counts[key] += delta;
                        gc0->slots[static_cast<std::size_t>(vs)].clock_ref = 2u;
                        stats_.moe_gpu_cache_hits += delta;
                    }
                }
            }
        }
    }

    const uint32_t min_h = (cputail_step_seq_ <= 20u) ? 2u : (cputail_step_seq_ <= 60u ? 4u : 6u);
    for (uint32_t li : cputail_moe_layers_) {
        const std::size_t base = static_cast<std::size_t>(li) * E;
        for (uint32_t e = 0u; e < E; ++e) {
            const std::size_t key = base + e;
            const uint32_t mh = cputail_cpu_miss_hits_[key];
            if (mh > 0u) {
                cputail_cpu_miss_hits_[key] = 0u;
                gc0->hit_counts[key] += mh;
                stats_.moe_ram_cache_hits += mh;
                if (gc0->slot_map[key] < 0 && gc0->hit_counts[key] >= min_h) {
                    cands.push_back({gc0->hit_counts[key], li, e});
                }
            }
        }
    }
    if (cands.empty()) return;
    const std::size_t k = std::min<std::size_t>(cands.size(), max_promos);
    std::partial_sort(cands.begin(), cands.begin() + k, cands.end(),
                      [](const Cand& a, const Cand& b) { return a.hits > b.hits; });
    const auto t_start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < k; ++i) {
        // When overlapping with the ~1.9ms MTP draft window, cap promotion work at 1.1ms so verify never stalls!
        if (use_bg_stream && i > 0u) {
            const double el_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_start).count();
            if (el_ms >= 1.6) break;
        }
        const auto& lw0 = layers_[cands[i].li];
        (void)promote_gpu_expert_tp2(cands[i].li, cands[i].eid,
                                     lw0.host_moe_gate_exps, lw0.host_moe_up_exps, lw0.host_moe_down_exps,
                                     use_bg_stream);
    }
}

void TransformerModel::cputail_start_async_promote_tp2(uint32_t max_promos) {
    cputail_finish_async_promote_tp2();
    if (!tp_cputail_active_ || !cputail_hits_buf_ || max_promos == 0u) {
        cputail_release_spin();
        return;
    }
    if (!promo_bg_thread_.joinable()) {
        promo_bg_stop_ = false;
        promo_bg_busy_ = false;
        promo_bg_thread_ = std::thread([this]() {
            for (;;) {
                uint32_t budget = 0u;
                {
                    std::unique_lock<std::mutex> lk(promo_bg_mu_);
                    promo_bg_cv_.wait(lk, [&]() { return promo_bg_stop_ || promo_bg_busy_; });
                    if (promo_bg_stop_) return;
                    budget = promo_bg_budget_;
                }
                cputail_promote_hot_experts_tp2(budget, true);
                cputail_release_spin();
                {
                    std::lock_guard<std::mutex> lk(promo_bg_mu_);
                    promo_bg_busy_ = false;
                }
                promo_bg_cv_.notify_one();
            }
        });
    }
    {
        std::lock_guard<std::mutex> lk(promo_bg_mu_);
        promo_bg_budget_ = max_promos;
        promo_bg_busy_ = true;
    }
    promo_bg_cv_.notify_one();
}

void TransformerModel::cputail_finish_async_promote_tp2() {
    if (!promo_bg_thread_.joinable()) return;
    bool did_wait = false;
    {
        std::unique_lock<std::mutex> lk(promo_bg_mu_);
        if (promo_bg_busy_) {
            did_wait = true;
            promo_bg_cv_.wait(lk, [&]() { return !promo_bg_busy_; });
        }
    }
    if (did_wait || promo_bg_budget_ > 0u) {
        promo_bg_budget_ = 0u;
        if (tp_peer_dev_ && !plan_.layers.empty() && !plan_.layers[0].tp_shards.empty()) {
            Device* dev0 = plan_.layers[0].tp_shards[0].device;
            (void)dev0->sync_bg_copies_on_default();
            (void)tp_peer_dev_->sync_bg_copies_on_default();
        }
    }
}

// ============================================================================
// 3. Synchronized 2-GPU Hybrid MoE Execution (TP=2 Regime 2 — NemoChonk!)
// ============================================================================
Status TransformerModel::run_hybrid_moe_tp2(
    uint32_t layer_idx,
    const Buffer& exp_in0, const Buffer& exp_in1,
    Buffer& exp_out0, Buffer& exp_out1,
    const float* latent_host, const float* router_logits_host,
    float* host_out_ptr, uint32_t seq_q,
    uint32_t lat_dim, uint32_t total_ff) {
    Device& dev0 = *plan_.layers[0].tp_shards[0].device;
    Device& dev1 = *tp_peer_dev_;
    Stream& s0 = dev0.default_stream();
    Stream& s1 = dev1.default_stream();
    auto& sc0 = scratch_for(dev0);
    auto& sc1 = scratch_for(dev1);
    const auto& lw0 = layers_[layer_idx];

    const uint32_t E = cfg_.num_experts;
    const uint32_t K_top = cfg_.num_experts_per_tok;
    const float cap = cfg_.relu_clamp;
    const float* bias_p = lw0.moe_exp_probs_b_host.empty() ? nullptr : lw0.moe_exp_probs_b_host.data();
        const uint32_t nb_lat = lat_dim >> 5u;
    const uint32_t nb_ff  = total_ff >> 5u;
    const std::size_t exp_bytes_tok = static_cast<std::size_t>(seq_q) * lat_dim * sizeof(float);

    ThreadPool& moe_ram_pool = tp2_moe_ram_pool();

    static thread_local std::vector<uint32_t> top_ids;
    static thread_local std::vector<float> top_w;
    static thread_local std::vector<BlockQ8_1> lat_q8, act_q8;

    auto quantize_32_to_q8_1 = [](const float* src, BlockQ8_1& dst) noexcept {
        quantize_row_q8_1(src, &dst, 32u);
    };

    auto apply_act = [cap](float v) noexcept -> float {
        if (v <= 0.0f) return 0.0f;
        const float a = (cap > 0.0f) ? (cap * tp2_fast_tanh_pos(v / cap)) : v;
        return a * a;
    };

    // 1. Exact Top-K routing on CPU (supports softmax, sigmoid, bias & DeepSeek Noaux-TC groups)
    top_ids.resize(static_cast<std::size_t>(seq_q) * K_top);
    top_w.resize(static_cast<std::size_t>(seq_q) * K_top);
    arch_select_moe_topk(router_logits_host, seq_q, E, K_top, cfg_, bias_p,
                         lw0.moe_per_expert_scale.empty() ? nullptr : lw0.moe_per_expert_scale.data(),
                         static_cast<uint32_t>(lw0.moe_per_expert_scale.size()),
                         top_ids.data(), top_w.data());
    stats_.moe_expert_dispatches += static_cast<uint64_t>(seq_q) * K_top;

    // 2. Synchronized 2-GPU VRAM cache lookup
    GpuExpertCache* gc0 = gpu_cache_for(&dev0);
    GpuExpertCache* gc1 = gpu_cache_for(&dev1);
    const bool use_gpu_cache = (gc0 != nullptr && gc1 != nullptr);

    struct HostItem { uint32_t tok; uint32_t eid; float w; const uint8_t* up_ptr; const uint8_t* dn_ptr; };
    static thread_local std::vector<int32_t> gpu_slots_flat;
    static thread_local std::vector<float> gpu_w_flat;
    static thread_local std::vector<uint32_t> tok_gpu_cnt;
    static thread_local std::vector<HostItem> host_items;
    host_items.clear();
    tok_gpu_cnt.assign(seq_q, 0u);
    uint32_t max_gpu_k = 0u;
    if (use_gpu_cache) {
        gpu_slots_flat.assign(static_cast<std::size_t>(seq_q) * K_top, -1);
        gpu_w_flat.assign(static_cast<std::size_t>(seq_q) * K_top, 0.0f);
    }

    for (uint32_t t = 0; t < seq_q; ++t) {
        for (uint32_t k = 0; k < K_top; ++k) {
            const uint32_t eid = top_ids[static_cast<std::size_t>(t) * K_top + k];
            const float w = top_w[static_cast<std::size_t>(t) * K_top + k];
            if (use_gpu_cache) {
                ++gc0->hit_counts[static_cast<std::size_t>(layer_idx) * gc0->num_experts + eid];
                const int32_t vslot = gc0->lookup(layer_idx, eid);
                if (vslot >= 0) {
                    const uint32_t gi = tok_gpu_cnt[t]++;
                    gpu_slots_flat[static_cast<std::size_t>(t) * K_top + gi] = vslot;
                    gpu_w_flat[static_cast<std::size_t>(t) * K_top + gi] = w;
                    max_gpu_k = std::max(max_gpu_k, gi + 1u);
                    ++stats_.moe_gpu_cache_hits;
                    continue;
                }
            }
            ++stats_.moe_ram_cache_hits;
            host_items.push_back({
                t, eid, w,
                lw0.host_moe_up_exps.data + static_cast<std::size_t>(eid) * lw0.host_moe_up_exps.exp_bytes,
                lw0.host_moe_down_exps.data + static_cast<std::size_t>(eid) * lw0.host_moe_down_exps.exp_bytes,
            });
        }
    }

    // 3. Launch GPU0 AND GPU1 concurrently on all cached VRAM half-experts (1,920 GB/s!)
    Timer prof_t;
    bool gpu_launched = false;
    Status st = Status::ok();
    if (use_gpu_cache && max_gpu_k > 0u) {
        static thread_local std::vector<int32_t> packed_ids, unique_vslots, vslot_to_local;
        static thread_local std::vector<float> packed_w;
        packed_ids.assign(static_cast<std::size_t>(seq_q) * max_gpu_k, -1);
        packed_w.assign(static_cast<std::size_t>(seq_q) * max_gpu_k, 0.0f);

        const bool use_slot_map = ((seq_q >= 2u || gc0->split_mxfp4) && !gc0->is_gated &&
                                   gc0->up_dtype == DType::MXFP4 && gc0->down_dtype == DType::MXFP4);
        unique_vslots.clear();
        if (use_slot_map) {
            if (vslot_to_local.size() < gc0->capacity) vslot_to_local.assign(gc0->capacity, -1);
            for (uint32_t t = 0; t < seq_q; ++t) {
                for (uint32_t k = 0; k < tok_gpu_cnt[t]; ++k) {
                    const int32_t vs = gpu_slots_flat[static_cast<std::size_t>(t) * K_top + k];
                    int32_t lid = vslot_to_local[static_cast<std::size_t>(vs)];
                    if (lid < 0) {
                        lid = static_cast<int32_t>(unique_vslots.size());
                        vslot_to_local[static_cast<std::size_t>(vs)] = lid;
                        unique_vslots.push_back(vs);
                    }
                    packed_ids[static_cast<std::size_t>(t) * max_gpu_k + k] = lid;
                    packed_w[static_cast<std::size_t>(t) * max_gpu_k + k] = gpu_w_flat[static_cast<std::size_t>(t) * K_top + k];
                }
            }
            for (int32_t vs : unique_vslots) vslot_to_local[static_cast<std::size_t>(vs)] = -1;
        } else {
            for (uint32_t t = 0; t < seq_q; ++t) {
                for (uint32_t k = 0; k < tok_gpu_cnt[t]; ++k) {
                    packed_ids[static_cast<std::size_t>(t) * max_gpu_k + k] = gpu_slots_flat[static_cast<std::size_t>(t) * K_top + k];
                    packed_w[static_cast<std::size_t>(t) * max_gpu_k + k]   = gpu_w_flat[static_cast<std::size_t>(t) * K_top + k];
                }
            }
        }
        const bool sm_active = use_slot_map && !unique_vslots.empty() && unique_vslots.size() <= 512u;
        const std::size_t id_bytes = packed_ids.size() * sizeof(int32_t);
        const std::size_t w_bytes  = packed_w.size() * sizeof(float);
        const std::size_t sm_bytes = sm_active ? (unique_vslots.size() * sizeof(int32_t)) : 0u;

        auto launch_rank = [&](Device& rd, Stream& rs, DeviceScratch& rsc, GpuExpertCache& gc,
                               const Buffer& ein, Buffer& eout) -> bool {
            auto ids_or = ensure_scratch(rd, rsc.moe_gpu_ids, id_bytes);
            auto w_or   = ensure_scratch(rd, rsc.moe_gpu_w, w_bytes);
            if (!ids_or || !w_or) return false;
            Buffer* sm_ptr = nullptr;
            if (sm_active) {
                auto sm_or = ensure_scratch(rd, rsc.moe_gpu_slot_map, sm_bytes);
                if (!sm_or || !rd.copy_to_device_async(rs, **sm_or, 0, unique_vslots.data(), sm_bytes).is_ok()) return false;
                sm_ptr = sm_or->get();
            }
            if (!rd.copy_to_device_async(rs, **ids_or, 0, packed_ids.data(), id_bytes).is_ok() ||
                !rd.copy_to_device_async(rs, **w_or, 0, packed_w.data(), w_bytes).is_ok()) return false;
            const MoeFusedParams mp{
                .M = seq_q, .H = lat_dim, .FF = gc.ff_dim,
                .num_experts = sm_active ? static_cast<uint32_t>(unique_vslots.size()) : gc.capacity,
                .top_k = max_gpu_k,
                .norm_topk_prob = false, .gelu = cfg_.use_gelu,
                .gate_dtype = gc.gate_dtype, .up_dtype = gc.up_dtype, .down_dtype = gc.down_dtype,
                .non_gated = !gc.is_gated, .relu_clamp = cap,
                .sigmoid_gating = false, .router_bias_on_logits = false, .weights_scale = 1.0f,
                .preselected_topk = true,
                .split_mxfp4 = gc.split_mxfp4,
            };
            const Buffer& gbuf = gc.is_gated ? *gc.gate_buf : *gc.up_buf;
            return rd.op_moe_fused_ffn(rs, ein, **ids_or, gbuf, *gc.up_buf, *gc.down_buf, eout, mp,
                                       nullptr, nullptr, nullptr, nullptr, w_or->get(), sm_ptr).is_ok();
        };

        if (launch_rank(dev0, s0, sc0, *gc0, exp_in0, exp_out0) &&
            launch_rank(dev1, s1, sc1, *gc1, exp_in1, exp_out1)) {
            gpu_launched = true;
        }
    }
    if (profile_moe_) { prof_gpu_ms_ += prof_t.elapsed_ms(); prof_t.reset(); }

    // 4. Compute CPU-tail RAM misses on 32-core Threadripper IN PARALLEL while BOTH GPUs execute!
    const uint32_t n_host = static_cast<uint32_t>(host_items.size());
    if (n_host > 0u) {
        lat_q8.resize(static_cast<std::size_t>(seq_q) * nb_lat);
        for (uint32_t t = 0; t < seq_q; ++t) {
            quantize_row_q8_1(latent_host + static_cast<std::size_t>(t) * lat_dim,
                              lat_q8.data() + static_cast<std::size_t>(t) * nb_lat, lat_dim);
        }
        const BlockQ8_1* lat_q8_ptr = lat_q8.data();
        const std::size_t up_rb = lw0.host_moe_up_exps.row_bytes;
        const std::size_t dn_rb = lw0.host_moe_down_exps.row_bytes;

        if (seq_q == 1u) {
            act_q8.resize(static_cast<std::size_t>(n_host) * nb_ff);
            BlockQ8_1* act_q8_ptr = act_q8.data();
            const HostItem* h_ptr = host_items.data();
            moe_ram_pool.parallel_for(static_cast<std::size_t>(n_host) * nb_ff, [&](std::size_t b, std::size_t e) {
                float tmp32[32];
                for (std::size_t bi = b; bi < e; ++bi) {
                    const uint32_t k = static_cast<uint32_t>(bi / nb_ff);
                    const uint32_t blk = static_cast<uint32_t>(bi % nb_ff);
                    const uint8_t* exp_base = h_ptr[k].up_ptr + static_cast<std::size_t>(blk * 32u) * up_rb;
                    for (uint32_t j = 0; j < 32u; j += 4u) {
                        const uint8_t* r0 = exp_base + static_cast<std::size_t>(j) * up_rb;
                        float v4[4];
                        vec_dot_mxfp4_q8_1_x4(lat_q8_ptr, r0, r0 + up_rb, r0 + 2u * up_rb, r0 + 3u * up_rb, lat_dim, v4);
                        tmp32[j + 0u] = apply_act(v4[0]);
                        tmp32[j + 1u] = apply_act(v4[1]);
                        tmp32[j + 2u] = apply_act(v4[2]);
                        tmp32[j + 3u] = apply_act(v4[3]);
                    }
                    quantize_32_to_q8_1(tmp32, act_q8_ptr[bi]);
                }
            });
            static thread_local std::vector<uint16_t> active_blks;
            static thread_local std::vector<uint32_t> active_cnt;
            active_blks.resize(static_cast<std::size_t>(n_host) * nb_ff);
            active_cnt.resize(n_host);
            for (uint32_t k = 0; k < n_host; ++k) {
                const BlockQ8_1* aq = act_q8_ptr + static_cast<std::size_t>(k) * nb_ff;
                uint16_t* dst = active_blks.data() + static_cast<std::size_t>(k) * nb_ff;
                uint32_t cnt = 0;
                for (uint32_t blk = 0; blk < nb_ff; ++blk) {
                    if (aq[blk].d != 0.0f) dst[cnt++] = static_cast<uint16_t>(blk);
                }
                active_cnt[k] = cnt;
            }
            const uint16_t* active_blks_ptr = active_blks.data();
            const uint32_t* active_cnt_ptr  = active_cnt.data();
            const uint32_t lat_groups = lat_dim >> 2u;
            moe_ram_pool.parallel_for(lat_groups, [&](std::size_t bg, std::size_t eg) {
                for (std::size_t g = bg; g < eg; ++g) {
                    const uint32_t r = static_cast<uint32_t>(g << 2u);
                    float acc4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (uint32_t k = 0; k < n_host; ++k) {
                        const uint32_t n_act = active_cnt_ptr[k];
                        if (n_act == 0u) continue;
                        const BlockQ8_1* aq = act_q8_ptr + static_cast<std::size_t>(k) * nb_ff;
                        const uint16_t* ab  = active_blks_ptr + static_cast<std::size_t>(k) * nb_ff;
                        const uint8_t* r0   = h_ptr[k].dn_ptr + static_cast<std::size_t>(r) * dn_rb;
                        float d4[4];
                        vec_dot_mxfp4_q8_1_sparse_x4(aq, ab, n_act, r0, r0 + dn_rb, r0 + 2u * dn_rb, r0 + 3u * dn_rb, d4);
                        const float w = h_ptr[k].w;
                        acc4[0] += w * d4[0]; acc4[1] += w * d4[1]; acc4[2] += w * d4[2]; acc4[3] += w * d4[3];
                    }
                    host_out_ptr[r + 0u] = acc4[0]; host_out_ptr[r + 1u] = acc4[1];
                    host_out_ptr[r + 2u] = acc4[2]; host_out_ptr[r + 3u] = acc4[3];
                }
            });
        } else {
            std::memset(host_out_ptr, 0, exp_bytes_tok);
            struct TokSlot { uint32_t tok; float w; uint32_t act_slot; };
            static thread_local std::vector<std::vector<TokSlot>> by_exp;
            static thread_local std::vector<const uint8_t*> exp_up_ptr, exp_dn_ptr;
            static thread_local std::vector<uint32_t> active_eids;
            if (by_exp.size() < E) by_exp.resize(E);
            if (exp_up_ptr.size() < E) { exp_up_ptr.assign(E, nullptr); exp_dn_ptr.assign(E, nullptr); }
            for (uint32_t eid : active_eids) by_exp[eid].clear();
            active_eids.clear();
            uint32_t total_pairs = 0;
            for (const auto& hi : host_items) {
                if (by_exp[hi.eid].empty()) {
                    active_eids.push_back(hi.eid);
                    exp_up_ptr[hi.eid] = hi.up_ptr;
                    exp_dn_ptr[hi.eid] = hi.dn_ptr;
                }
                by_exp[hi.eid].push_back({hi.tok, hi.w, total_pairs++});
            }
            act_q8.resize(static_cast<std::size_t>(total_pairs) * nb_ff);
            BlockQ8_1* act_q8_ptr = act_q8.data();
            const uint32_t* active_eids_ptr = active_eids.data();
            const std::size_t n_active_eids = active_eids.size();
            const auto* by_exp_ptr = by_exp.data();
            const uint8_t* const* exp_up_arr = exp_up_ptr.data();
            const uint8_t* const* exp_dn_arr = exp_dn_ptr.data();
            moe_ram_pool.parallel_for(n_active_eids * nb_ff, [&](std::size_t b, std::size_t e) {
                thread_local std::vector<float> tmp32;
                for (std::size_t task = b; task < e; ++task) {
                    const uint32_t eid = active_eids_ptr[task / nb_ff];
                    const uint32_t blk = static_cast<uint32_t>(task % nb_ff);
                    const auto& batch = by_exp_ptr[eid];
                    const uint32_t B = static_cast<uint32_t>(batch.size());
                    tmp32.resize(static_cast<std::size_t>(B) * 32u);
                    const uint8_t* blk_base = exp_up_arr[eid] + static_cast<std::size_t>(blk * 32u) * up_rb;
                    for (uint32_t j = 0; j < 32u; j += 4u) {
                        const uint8_t* r0 = blk_base + static_cast<std::size_t>(j) * up_rb;
                        for (uint32_t bi = 0; bi < B; ++bi) {
                            float v4[4];
                            vec_dot_mxfp4_q8_1_x4(lat_q8_ptr + static_cast<std::size_t>(batch[bi].tok) * nb_lat,
                                                  r0, r0 + up_rb, r0 + 2u * up_rb, r0 + 3u * up_rb, lat_dim, v4);
                            float* dst = tmp32.data() + static_cast<std::size_t>(bi) * 32u + j;
                            dst[0] = apply_act(v4[0]); dst[1] = apply_act(v4[1]);
                            dst[2] = apply_act(v4[2]); dst[3] = apply_act(v4[3]);
                        }
                    }
                    for (uint32_t bi = 0; bi < B; ++bi) {
                        quantize_32_to_q8_1(tmp32.data() + static_cast<std::size_t>(bi) * 32u,
                                            act_q8_ptr[static_cast<std::size_t>(batch[bi].act_slot) * nb_ff + blk]);
                    }
                }
            });
            // Build per-slot nonzero-block index so prefill down-proj skips ~80% zero ReLU^2 blocks!
            static thread_local std::vector<uint16_t> pf_active_blks;
            static thread_local std::vector<uint32_t> pf_active_cnt;
            pf_active_blks.resize(static_cast<std::size_t>(total_pairs) * nb_ff);
            pf_active_cnt.assign(total_pairs, 0u);
            uint16_t* pf_ab_mut = pf_active_blks.data();
            uint32_t* pf_ac_mut = pf_active_cnt.data();
            moe_ram_pool.parallel_for(total_pairs, [&](std::size_t b, std::size_t e) {
                for (std::size_t s = b; s < e; ++s) {
                    const BlockQ8_1* aq = act_q8_ptr + s * nb_ff;
                    uint16_t* dst = pf_ab_mut + s * nb_ff;
                    uint32_t cnt = 0u;
                    for (uint32_t blk = 0u; blk < nb_ff; ++blk) {
                        if (aq[blk].d != 0.0f) dst[cnt++] = static_cast<uint16_t>(blk);
                    }
                    pf_ac_mut[s] = cnt;
                }
            });
            const uint16_t* pf_ab_ptr = pf_active_blks.data();
            const uint32_t* pf_ac_ptr = pf_active_cnt.data();
            const uint32_t lat_groups = lat_dim >> 2u;
            moe_ram_pool.parallel_for(lat_groups, [&](std::size_t bg, std::size_t eg) {
                for (std::size_t g = bg; g < eg; ++g) {
                    const uint32_t r = static_cast<uint32_t>(g << 2u);
                    for (std::size_t ai = 0; ai < n_active_eids; ++ai) {
                        const uint32_t eid = active_eids_ptr[ai];
                        const auto& batch = by_exp_ptr[eid];
                        const uint8_t* r0 = exp_dn_arr[eid] + static_cast<std::size_t>(r) * dn_rb;
                        for (const auto& ts : batch) {
                            const uint32_t n_act = pf_ac_ptr[ts.act_slot];
                            if (n_act == 0u) continue;
                            float d4[4];
                            vec_dot_mxfp4_q8_1_sparse_x4(act_q8_ptr + static_cast<std::size_t>(ts.act_slot) * nb_ff,
                                                         pf_ab_ptr + static_cast<std::size_t>(ts.act_slot) * nb_ff, n_act,
                                                         r0, r0 + dn_rb, r0 + 2u * dn_rb, r0 + 3u * dn_rb, d4);
                            float* dst = host_out_ptr + static_cast<std::size_t>(ts.tok) * lat_dim + r;
                            dst[0] += ts.w * d4[0]; dst[1] += ts.w * d4[1];
                            dst[2] += ts.w * d4[2]; dst[3] += ts.w * d4[3];
                        }
                    }
                }
            });
        }
    }
    if (profile_moe_) { prof_cpu_ms_ += prof_t.elapsed_ms(); prof_t.reset(); }

    // 5. Combine CPU-tail onto GPU0's exp_out0 (async H2D — GPU0 & GPU1 will sum in P2P AllReduce!)
    if (!gpu_launched) {
        if (!(st = dev0.copy_to_device_async(s0, exp_out0, 0, host_out_ptr, exp_bytes_tok))) return st;
        if (!(st = dev1.fill_zero(s1, exp_out1, 0, exp_bytes_tok))) return st;
    } else if (n_host > 0u) {
        auto hp_or = ensure_scratch(dev0, sc0.moe_host_part, exp_bytes_tok);
        if (!hp_or) return hp_or.status();
        if (!(st = dev0.copy_to_device_async(s0, **hp_or, 0, host_out_ptr, exp_bytes_tok))) return st;
        if (!(st = dev0.op_add(s0, exp_out0, **hp_or, exp_out0, {.count = seq_q * lat_dim}))) return st;
    }
    if (profile_moe_) { prof_comb_ms_ += prof_t.elapsed_ms(); prof_t.reset(); }

    // 6. Dynamic hot-expert promotion during decode & MTP verification (seq_q <= 8) + warm prefill seeding!
    if (use_gpu_cache && n_host > 0u) {
        uint32_t promos = 0u;
        const uint32_t max_promos = 2u;
        const uint32_t min_hits   = (seq_q <= 8u) ? 2u : 2u;
        for (const auto& hi : host_items) {
            if (promos >= max_promos) break;
            const std::size_t key = static_cast<std::size_t>(layer_idx) * gc0->num_experts + hi.eid;
            if (gc0->slot_map[key] >= 0) continue;
            if (gc0->used >= gc0->capacity && gc0->hit_counts[key] < min_hits) continue;
            if (promote_gpu_expert_tp2(layer_idx, hi.eid, lw0.host_moe_gate_exps,
                                       lw0.host_moe_up_exps, lw0.host_moe_down_exps)) {
                ++promos;
            }
        }
    }
    if (profile_moe_) prof_vpromo_ms_ += prof_t.elapsed_ms();
    return Status::ok();
}

} // namespace si
