#include "comm/comm_group.h"

#include <algorithm>
#include <cstring>

#include "core/timer.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define SI_COMM_X86_64 1
#else
#define SI_COMM_X86_64 0
#endif

namespace si {

namespace {

#if SI_COMM_X86_64
__attribute__((target("avx512f")))
void add_inplace_avx512(float* dst, const float* src, std::size_t n) noexcept {
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 a = _mm512_loadu_ps(dst + i);
        __m512 b = _mm512_loadu_ps(src + i);
        _mm512_storeu_ps(dst + i, _mm512_add_ps(a, b));
    }
    for (; i < n; ++i) dst[i] += src[i];
}

__attribute__((target("avx2")))
void add_inplace_avx2(float* dst, const float* src, std::size_t n) noexcept {
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 a = _mm256_loadu_ps(dst + i);
        __m256 b = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_add_ps(a, b));
    }
    for (; i < n; ++i) dst[i] += src[i];
}
#endif

void simd_add_inplace(float* dst, const float* src, std::size_t n) noexcept {
#if SI_COMM_X86_64 && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx512 = (__builtin_cpu_init(), __builtin_cpu_supports("avx512f") != 0);
    static const bool has_avx2 = (__builtin_cpu_init(), __builtin_cpu_supports("avx2") != 0);
    if (has_avx512) {
        add_inplace_avx512(dst, src, n);
        return;
    }
    if (has_avx2) {
        add_inplace_avx2(dst, src, n);
        return;
    }
#endif
    for (std::size_t i = 0; i < n; ++i) dst[i] += src[i];
}

} // namespace

CommGroup::CommGroup(std::vector<Device*> devices) : devices_(std::move(devices)) {}

Status CommGroup::all_reduce_sum(const std::vector<Buffer*>& bufs, uint32_t count) {
    if (bufs.size() != devices_.size()) {
        return Status::invalid_argument("CommGroup::all_reduce_sum buffer count mismatch");
    }
    if (devices_.size() <= 1 || count == 0) {
        return Status::ok();
    }

    const std::size_t total_bytes = static_cast<std::size_t>(count) * sizeof(float);
    for (std::size_t i = 0; i < bufs.size(); ++i) {
        if (!bufs[i] || bufs[i]->size_bytes() < total_bytes) {
            return Status::invalid_argument("CommGroup::all_reduce_sum buffer too small");
        }
    }

    // Ultra-fast hardware P2P 2-GPU path (zero host sync, zero PCIe bounce through CPU RAM!).
    if (devices_.size() == 2u && devices_[0]->can_access_peer(*devices_[1])) {
        Status p2p_st = devices_[0]->op_allreduce_peer_pair(*devices_[1], *bufs[0], *bufs[1], count);
        if (p2p_st.is_ok()) {
            ++total_collectives_;
            total_bytes_reduced_ += total_bytes * 2u;
            return Status::ok();
        }
    }

    // Ensure all producing devices have completed prior kernels before reading.
    for (Device* d : devices_) {
        Status st = d->synchronize();
        if (!st) return st;
    }

    // Fast path: every participant has coherent host_ptr (e.g. APU 780M + CPU, or ReBAR).
    bool all_host_mapped = true;
    for (const Buffer* b : bufs) {
        if (!b->host_ptr()) {
            all_host_mapped = false;
            break;
        }
    }

    if (all_host_mapped) {
        float* root = static_cast<float*>(bufs[0]->host_ptr());
        for (std::size_t r = 1; r < bufs.size(); ++r) {
            simd_add_inplace(root, static_cast<const float*>(bufs[r]->host_ptr()), count);
        }
        for (std::size_t r = 1; r < bufs.size(); ++r) {
            std::memcpy(bufs[r]->host_ptr(), root, total_bytes);
        }
    } else {
        // Chunked cross-vendor discrete reduction via host staging ring.
        const std::size_t chunk_elems = std::min<std::size_t>(count, kChunkFloats);
        if (accum_buf_.size() < chunk_elems) accum_buf_.resize(chunk_elems);
        if (stage_buf_.size() < chunk_elems) stage_buf_.resize(chunk_elems);

        std::size_t off = 0;
        while (off < count) {
            const std::size_t n = std::min<std::size_t>(chunk_elems, count - off);
            const std::size_t byte_off = off * sizeof(float);
            const std::size_t byte_n = n * sizeof(float);

            // Rank 0 -> accum_buf_
            if (bufs[0]->host_ptr()) {
                std::memcpy(accum_buf_.data(),
                            static_cast<const uint8_t*>(bufs[0]->host_ptr()) + byte_off, byte_n);
            } else {
                Status st = devices_[0]->copy_from_device(accum_buf_.data(), *bufs[0], byte_off, byte_n);
                if (!st) return st;
            }

            // Ranks 1..W-1 -> stage_buf_ -> SIMD accumulate into accum_buf_
            for (std::size_t r = 1; r < devices_.size(); ++r) {
                if (bufs[r]->host_ptr()) {
                    simd_add_inplace(
                        accum_buf_.data(),
                        reinterpret_cast<const float*>(static_cast<const uint8_t*>(bufs[r]->host_ptr()) + byte_off),
                        n);
                } else {
                    Status st = devices_[r]->copy_from_device(stage_buf_.data(), *bufs[r], byte_off, byte_n);
                    if (!st) return st;
                    simd_add_inplace(accum_buf_.data(), stage_buf_.data(), n);
                }
            }

            // Broadcast reduced chunk back to all ranks.
            for (std::size_t r = 0; r < devices_.size(); ++r) {
                if (bufs[r]->host_ptr()) {
                    std::memcpy(static_cast<uint8_t*>(bufs[r]->host_ptr()) + byte_off,
                                accum_buf_.data(), byte_n);
                } else {
                    Status st = devices_[r]->copy_to_device(*bufs[r], byte_off, accum_buf_.data(), byte_n);
                    if (!st) return st;
                }
            }
            off += n;
        }
    }

    ++total_collectives_;
    total_bytes_reduced_ += total_bytes * devices_.size();
    return Status::ok();
}

StatusOr<double> CommGroup::probe_all_reduce_us(uint32_t count, uint32_t iterations) {
    if (devices_.size() <= 1 || count == 0) return 0.0;

    const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(float);
    std::vector<BufferPtr> owned;
    std::vector<Buffer*> ptrs;
    owned.reserve(devices_.size());
    ptrs.reserve(devices_.size());

    std::vector<float> init(count, 1.0f);
    for (Device* d : devices_) {
        auto b_or = d->allocate(bytes, MemDomain::DeviceLocal);
        if (!b_or) return b_or.status();
        Status st = d->copy_to_device(**b_or, 0, init.data(), bytes);
        if (!st) return st;
        ptrs.push_back(b_or->get());
        owned.push_back(std::move(*b_or));
    }

    // Warmup
    Status st = all_reduce_sum(ptrs, count);
    if (!st) return st;

    double best_us = 1e9;
    const uint32_t iters = std::max<uint32_t>(1u, iterations);
    for (uint32_t i = 0; i < iters; ++i) {
        Timer t;
        st = all_reduce_sum(ptrs, count);
        if (!st) return st;
        best_us = std::min(best_us, t.elapsed_us());
    }
    return best_us;
}

} // namespace si
