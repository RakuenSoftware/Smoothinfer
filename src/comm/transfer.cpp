#include "comm/transfer.h"

#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <vector>

namespace si {

TransferPath TransferEngine::select_path(const Device& src, const Device& dst) noexcept {
    if (&src == &dst || src.info().id == dst.info().id) {
        return TransferPath::SameDevice;
    }
    const auto& si = src.info();
    const auto& di = dst.info();

    if (si.coherent_host_group_id != 0 &&
        si.coherent_host_group_id == di.coherent_host_group_id) {
        if (si.supports_dmabuf && di.supports_dmabuf) {
            return TransferPath::ZeroCopyDmaBuf;
        }
        return TransferPath::ZeroCopyUnified;
    }
    if (dst.can_access_peer(src)) {
        return TransferPath::PeerToPeer;
    }
    return TransferPath::PinnedHostStaged;
}

Status TransferEngine::copy(Device& src_dev, const Buffer& src, std::size_t src_offset,
                            Device& dst_dev, Buffer& dst, std::size_t dst_offset,
                            std::size_t bytes) {
    if (src_offset + bytes > src.size_bytes() || dst_offset + bytes > dst.size_bytes()) {
        return Status::invalid_argument("TransferEngine::copy range exceeds buffer size");
    }
    if (bytes == 0) return Status::ok();

    // Same-device async GPU/device buffer copy (stays inside deferred command stream, zero sync).
    if (&src_dev == &dst_dev) {
        Status st = src_dev.copy_buffer(src_dev.default_stream(), src, src_offset, dst, dst_offset, bytes);
        if (st) return Status::ok();
        if (st.code() != StatusCode::Unimplemented) return st;
    }

    // Direct same-vendor peer-to-peer DMA when supported (e.g. multi-CUDA or multi-HIP).
    if (&src_dev != &dst_dev && dst_dev.can_access_peer(src_dev)) {
        Status p2p_st = dst_dev.copy_from_peer(dst, dst_offset, src, src_offset, bytes);
        if (p2p_st) return p2p_st;
    }

    // Fast path: both buffers are directly host-mapped (unified memory / pinned / CPU).
    if (src.host_ptr() && dst.host_ptr()) {
        Status st = src_dev.synchronize();
        if (!st) return st;
        if (&dst_dev != &src_dev) {
            st = dst_dev.synchronize();
            if (!st) return st;
        }
        const auto* s_ptr = static_cast<const uint8_t*>(src.host_ptr()) + src_offset;
        auto* d_ptr = static_cast<uint8_t*>(dst.host_ptr()) + dst_offset;
        if (s_ptr != d_ptr) {
            std::memcpy(d_ptr, s_ptr, bytes);
        }
        return Status::ok();
    }

    // One side is host-mapped: single direct copy (ordered after producer/consumer streams).
    if (src.host_ptr()) {
        Status st = src_dev.synchronize();
        if (!st) return st;
        return dst_dev.copy_to_device(
            dst, dst_offset, static_cast<const uint8_t*>(src.host_ptr()) + src_offset, bytes);
    }
    if (dst.host_ptr()) {
        Status st = dst_dev.synchronize();
        if (!st) return st;
        return src_dev.copy_from_device(
            static_cast<uint8_t*>(dst.host_ptr()) + dst_offset, src, src_offset, bytes);
    }

    // Cross-vendor discrete fallback: chunked host staging (2 MiB chunks).
    constexpr std::size_t kChunk = 2ull * 1024ull * 1024ull;
    std::vector<uint8_t> staging(std::min(bytes, kChunk));
    std::size_t done = 0;
    while (done < bytes) {
        const std::size_t n = std::min(staging.size(), bytes - done);
        Status st = src_dev.copy_from_device(staging.data(), src, src_offset + done, n);
        if (!st) return st;
        st = dst_dev.copy_to_device(dst, dst_offset + done, staging.data(), n);
        if (!st) return st;
        done += n;
    }
    return Status::ok();
}

StatusOr<BufferPtr> TransferEngine::share_dmabuf(const Buffer& src_buf, Device& dst_dev) {
    const int fd = src_buf.export_dmabuf_fd();
    if (fd < 0) {
        return Status::unimplemented(
            src_buf.device().info().id + " buffer did not export a DMA-BUF fd");
    }
    auto imported = dst_dev.import_dmabuf(fd, src_buf.size_bytes());
    ::close(fd);
    return imported;
}

} // namespace si
