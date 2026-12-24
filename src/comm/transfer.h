#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "smoothinfer/hal.h"
#include "smoothinfer/status.h"

namespace si {

enum class TransferPath : uint32_t {
    SameDevice = 0,
    ZeroCopyDmaBuf,
    ZeroCopyUnified,
    PeerToPeer,
    PinnedHostStaged,
};

inline const char* transfer_path_name(TransferPath p) noexcept {
    switch (p) {
        case TransferPath::SameDevice: return "same-dev";
        case TransferPath::ZeroCopyDmaBuf: return "zero-copy(dmabuf)";
        case TransferPath::ZeroCopyUnified: return "zero-copy(unified)";
        case TransferPath::PeerToPeer: return "p2p";
        case TransferPath::PinnedHostStaged: return "host-staged";
    }
    return "unknown";
}

class TransferEngine {
public:
    static TransferPath select_path(const Device& src, const Device& dst) noexcept;

    // Copies bytes between any two buffers on any two devices (same or different backends).
    static Status copy(Device& src_dev, const Buffer& src, std::size_t src_offset,
                       Device& dst_dev, Buffer& dst, std::size_t dst_offset,
                       std::size_t bytes);

    // Zero-copy bridge: exports a DMA-BUF from src_buf and imports it onto dst_dev.
    static StatusOr<BufferPtr> share_dmabuf(const Buffer& src_buf, Device& dst_dev);
};

} // namespace si
