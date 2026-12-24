#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "smoothinfer/hal.h"
#include "smoothinfer/status.h"

namespace si {

// Vendor-agnostic collective communication group across heterogeneous devices
// (e.g. CUDA + Vulkan, HIP gfx906 + HIP gfx1100, Vulkan 780M + CPU AVX-512).
class CommGroup {
public:
    explicit CommGroup(std::vector<Device*> devices);

    const std::vector<Device*>& devices() const noexcept { return devices_; }
    std::size_t world_size() const noexcept { return devices_.size(); }

    // In-place F32 all-reduce sum across bufs[0..world_size-1], each containing `count` floats.
    // Uses zero-copy direct pointer SIMD reduction for host-coherent devices and chunked
    // host-staging for discrete cross-vendor GPUs.
    Status all_reduce_sum(const std::vector<Buffer*>& bufs, uint32_t count);

    // Measures live all-reduce latency in microseconds for `count` F32 elements.
    StatusOr<double> probe_all_reduce_us(uint32_t count, uint32_t iterations = 5);

    uint64_t total_collectives() const noexcept { return total_collectives_; }
    uint64_t total_bytes_reduced() const noexcept { return total_bytes_reduced_; }

private:
    static constexpr std::size_t kChunkFloats = 256u * 1024u;  // 1 MiB per chunk

    std::vector<Device*> devices_;
    std::vector<float> accum_buf_;
    std::vector<float> stage_buf_;
    uint64_t total_collectives_ = 0;
    uint64_t total_bytes_reduced_ = 0;
};

} // namespace si
