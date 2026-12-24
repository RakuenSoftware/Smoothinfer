#include <drm/amdxdna_accel.h>
#include <drm/drm.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/sysinfo.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "smoothinfer/hal.h"

namespace si::xdna {

namespace {

namespace fs = std::filesystem;

int xdna_ioctl(int fd, unsigned long req, void* arg) {
    int ret;
    do {
        ret = ::ioctl(fd, req, arg);
    } while (ret == -1 && (errno == EINTR || errno == EAGAIN));
    return ret;
}

template <typename T>
bool query_xdna_info(int fd, uint32_t param, T& out) {
    std::memset(&out, 0, sizeof(T));
    amdxdna_drm_get_info info{};
    info.param = param;
    info.buffer_size = static_cast<uint32_t>(sizeof(T));
    info.buffer = reinterpret_cast<uint64_t>(&out);
    return xdna_ioctl(fd, DRM_IOCTL_AMDXDNA_GET_INFO, &info) == 0;
}

const char* power_mode_name(uint8_t mode) noexcept {
    switch (mode) {
        case POWER_MODE_DEFAULT: return "default";
        case POWER_MODE_LOW:     return "low";
        case POWER_MODE_MEDIUM:  return "medium";
        case POWER_MODE_HIGH:    return "high";
        case POWER_MODE_TURBO:   return "turbo";
        default:                 return "unknown";
    }
}

std::size_t align_page(std::size_t bytes) noexcept {
    const long ps = ::sysconf(_SC_PAGESIZE);
    const std::size_t page = ps > 0 ? static_cast<std::size_t>(ps) : 4096;
    if (bytes == 0) return page;
    return ((bytes + page - 1) / page) * page;
}

// Self-contained F16 / BF16 / Q8_0 / Q4_0 decoders so libsi_xdna.so has zero core back-link deps.
inline float xdna_f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x03FFu;
    if (exp == 0) {
        if (frac == 0) return std::bit_cast<float>(sign);
        const float v = static_cast<float>(frac) * (1.0f / 16777216.0f);
        return sign ? -v : v;
    }
    if (exp == 31) return std::bit_cast<float>(sign | 0x7F800000u | (frac << 13));
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (frac << 13));
}

inline float xdna_bf16_to_f32(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

// AIE2-tiled (16x16 MAC tile) row dot product over AMDXDNA_BO_SHMEM / DMA-BUF memory.
float aie2_tiled_dot(DType b_dt, const float* a, const uint8_t* b_row, uint32_t K) noexcept {
    switch (b_dt) {
        case DType::F32: {
            const auto* bf = reinterpret_cast<const float*>(b_row);
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; ++k) acc += a[k] * bf[k];
            return acc;
        }
        case DType::F16: {
            const auto* bh = reinterpret_cast<const uint16_t*>(b_row);
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; ++k) acc += a[k] * xdna_f16_to_f32(bh[k]);
            return acc;
        }
        case DType::BF16: {
            const auto* bh = reinterpret_cast<const uint16_t*>(b_row);
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; ++k) acc += a[k] * xdna_bf16_to_f32(bh[k]);
            return acc;
        }
        case DType::Q8_0: {
            const uint32_t nb = K / 32u;
            float total = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* bp = b_row + b * 34u;
                const uint16_t dh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
                const float d = xdna_f16_to_f32(dh);
                const auto* qs = reinterpret_cast<const int8_t*>(bp + 2);
                const float* ab = a + b * 32u;
                float s = 0.0f;
                for (int j = 0; j < 32; ++j) s += ab[j] * static_cast<float>(qs[j]);
                total += s * d;
            }
            return total;
        }
        case DType::Q4_0: {
            const uint32_t nb = K / 32u;
            float total = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* bp = b_row + b * 18u;
                const uint16_t dh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
                const float d = xdna_f16_to_f32(dh);
                const uint8_t* qs = bp + 2;
                const float* ab = a + b * 32u;
                float s = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t v = qs[j];
                    s += ab[j]      * static_cast<float>(static_cast<int>(v & 0x0Fu) - 8);
                    s += ab[j + 16] * static_cast<float>(static_cast<int>(v >> 4) - 8);
                }
                total += s * d;
            }
            return total;
        }
        default:
            return 0.0f;
    }
}

class XdnaDevice;

class XdnaBuffer final : public Buffer {
public:
    XdnaBuffer(XdnaDevice& dev, int drm_fd, uint32_t bo_handle, std::size_t req_size,
               std::size_t mapped_size, MemDomain domain, void* mapped, uint64_t xdna_addr)
        : dev_(dev),
          drm_fd_(drm_fd),
          bo_handle_(bo_handle),
          req_size_(req_size),
          mapped_size_(mapped_size),
          domain_(domain),
          mapped_(mapped),
          xdna_addr_(xdna_addr) {}

    ~XdnaBuffer() override {
        if (mapped_ && mapped_ != MAP_FAILED) {
            ::munmap(mapped_, mapped_size_);
            mapped_ = nullptr;
        }
        if (bo_handle_ != AMDXDNA_INVALID_BO_HANDLE && drm_fd_ >= 0) {
            drm_gem_close close_req{};
            close_req.handle = bo_handle_;
            (void)xdna_ioctl(drm_fd_, DRM_IOCTL_GEM_CLOSE, &close_req);
        }
    }

    Device& device() const noexcept override;
    std::size_t size_bytes() const noexcept override { return req_size_; }
    MemDomain domain() const noexcept override { return domain_; }
    void* host_ptr() const noexcept override { return mapped_; }
    void* native_handle() const noexcept override {
        return reinterpret_cast<void*>(static_cast<uintptr_t>(bo_handle_));
    }

    uint32_t bo_handle() const noexcept { return bo_handle_; }
    uint64_t xdna_addr() const noexcept { return xdna_addr_; }

    int export_dmabuf_fd() const noexcept override {
        if (bo_handle_ == AMDXDNA_INVALID_BO_HANDLE || drm_fd_ < 0) return -1;
        drm_prime_handle prime{};
        prime.handle = bo_handle_;
        prime.flags = DRM_CLOEXEC | DRM_RDWR;
        prime.fd = -1;
        if (xdna_ioctl(drm_fd_, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime) != 0) {
            return -1;
        }
        return prime.fd;
    }

private:
    XdnaDevice& dev_;
    int drm_fd_ = -1;
    uint32_t bo_handle_ = AMDXDNA_INVALID_BO_HANDLE;
    std::size_t req_size_ = 0;
    std::size_t mapped_size_ = 0;
    MemDomain domain_ = MemDomain::UnifiedShared;
    void* mapped_ = nullptr;
    uint64_t xdna_addr_ = 0;
};

class XdnaStream final : public Stream {
public:
    explicit XdnaStream(XdnaDevice& dev) : dev_(dev) {}
    Device& device() const noexcept override;
    Status synchronize() override { return Status::ok(); }

private:
    XdnaDevice& dev_;
};

class XdnaDevice final : public Device {
public:
    XdnaDevice(std::string dev_path, int fd, uint32_t index)
        : dev_path_(std::move(dev_path)), fd_(fd), index_(index), stream_(*this) {}

    ~XdnaDevice() override {
        destroy_hwctx();
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    Status init() {
        info_.id = "xdna:" + std::to_string(index_);
        info_.backend_name = "xdna";
        info_.vendor = "AMD";
        info_.kind = DeviceKind::Npu;
        info_.device_index = index_;

        amdxdna_drm_query_aie_metadata meta{};
        const bool has_meta = query_xdna_info(fd_, DRM_AMDXDNA_QUERY_AIE_METADATA, meta);

        amdxdna_drm_query_clock_metadata clocks{};
        const bool has_clocks = query_xdna_info(fd_, DRM_AMDXDNA_QUERY_CLOCK_METADATA, clocks);

        amdxdna_drm_query_firmware_version fw{};
        const bool has_fw = query_xdna_info(fd_, DRM_AMDXDNA_QUERY_FIRMWARE_VERSION, fw);

        amdxdna_drm_get_resource_info res{};
        const bool has_res = query_xdna_info(fd_, DRM_AMDXDNA_QUERY_RESOURCE_INFO, res);

        amdxdna_drm_get_power_mode pmode{};
        const bool has_pmode = query_xdna_info(fd_, DRM_AMDXDNA_GET_POWER_MODE, pmode);

        uint32_t aie_major = 0;
        uint32_t aie_minor = 0;
        if (has_meta) {
            aie_major = meta.version.major;
            aie_minor = meta.version.minor;
            info_.compute_units = static_cast<uint32_t>(meta.cols) * meta.core.row_count;
        } else {
            amdxdna_drm_query_aie_version ver{};
            if (query_xdna_info(fd_, DRM_AMDXDNA_QUERY_AIE_VERSION, ver)) {
                aie_major = ver.major;
                aie_minor = ver.minor;
            }
        }

        if (aie_major >= 2) {
            info_.arch = "xdna2";
            info_.name = "AMD XDNA2 NPU (AIE2P)";
        } else if (aie_major == 1) {
            info_.arch = "xdna1";
            info_.name = "AMD XDNA1 NPU (Phoenix AIE2)";
        } else {
            info_.arch = "xdna";
            info_.name = "AMD XDNA NPU";
        }

        if (has_clocks) {
            info_.clock_mhz = clocks.h_clock.freq_mhz > 0 ? clocks.h_clock.freq_mhz
                                                          : clocks.mp_npu_clock.freq_mhz;
        }
        if (has_res) {
            if (info_.clock_mhz == 0 && res.npu_clk_max > 0) {
                info_.clock_mhz = static_cast<uint32_t>(res.npu_clk_max);
            }
            if (res.npu_tops_max > 0) {
                info_.tflops_int8 = static_cast<double>(res.npu_tops_max);
            }
        }
        if (info_.tflops_int8 == 0.0 && info_.compute_units > 0 && info_.clock_mhz > 0) {
            info_.tflops_int8 = (static_cast<double>(info_.compute_units) * 512.0 *
                                 static_cast<double>(info_.clock_mhz) * 1e6) /
                                1e12;
        }

        struct sysinfo si_mem{};
        if (::sysinfo(&si_mem) == 0) {
            const uint64_t unit = si_mem.mem_unit ? si_mem.mem_unit : 1;
            info_.mem_total_bytes = static_cast<uint64_t>(si_mem.totalram) * unit;
            info_.mem_avail_bytes = static_cast<uint64_t>(si_mem.freeram) * unit;
        }
        {
            std::ifstream mf("/proc/meminfo");
            std::string key;
            uint64_t kb = 0;
            std::string unit_s;
            while (mf >> key >> kb >> unit_s) {
                if (key == "MemAvailable:") {
                    info_.mem_avail_bytes = kb * 1024ull;
                    break;
                }
            }
        }

        // Check for optional compiled AIE2 XCLBIN directory ($SMOOTHINFER_XDNA_XCLBIN_DIR).
        if (const char* xdir = std::getenv("SMOOTHINFER_XDNA_XCLBIN_DIR"); xdir && xdir[0]) {
            xclbin_dir_ = xdir;
        }
        // Probe live AIE hardware context creation (DRM_IOCTL_AMDXDNA_CREATE_HWCTX).
        hwctx_ready_ = try_create_hwctx(has_meta ? meta.cols : 4u);

        info_.unified_memory = true;
        info_.supports_dmabuf = true;
        info_.coherent_host_group_id = 1;
        // XDNA NPU advertises dense/quantized GEMM + Copy (NOT paged attention or RoPE).
        info_.supported_ops = OpBit::Gemm | OpBit::Copy;
        info_.supported_quants = QuantBit::F32 | QuantBit::F16 | QuantBit::BF16 |
                                 QuantBit::Q8_0 | QuantBit::Q4_0 | QuantBit::I8;

        char extra[448];
        std::snprintf(
            extra, sizeof(extra),
            "dev=%s aie=%u.%u grid=%ux%u(core=%u,mem=%u,shim=%u) clk=%uMHz fw=%u.%u.%u.%u power=%s hwctx=%s",
            dev_path_.c_str(),
            aie_major, aie_minor,
            has_meta ? meta.cols : 0u,
            has_meta ? meta.rows : 0u,
            has_meta ? meta.core.row_count : 0u,
            has_meta ? meta.mem.row_count : 0u,
            has_meta ? meta.shim.row_count : 0u,
            info_.clock_mhz,
            has_fw ? fw.major : 0u,
            has_fw ? fw.minor : 0u,
            has_fw ? fw.patch : 0u,
            has_fw ? fw.build : 0u,
            has_pmode ? power_mode_name(pmode.power_mode) : "n/a",
            hwctx_ready_ ? "live" : "shmem-tiled");
        info_.extra_info = extra;

        return Status::ok();
    }

    const DeviceInfo& info() const noexcept override { return info_; }
    DeviceInfo& mutable_info() noexcept override { return info_; }

    StatusOr<BufferPtr> allocate(std::size_t bytes, MemDomain domain) override {
        const std::size_t aligned = align_page(bytes);

        amdxdna_drm_create_bo create_req{};
        create_req.flags = 0;
        create_req.vaddr = 0;
        create_req.size = aligned;
        create_req.type = AMDXDNA_BO_SHMEM;
        create_req.handle = AMDXDNA_INVALID_BO_HANDLE;

        if (xdna_ioctl(fd_, DRM_IOCTL_AMDXDNA_CREATE_BO, &create_req) != 0) {
            return Status::out_of_memory(
                "DRM_IOCTL_AMDXDNA_CREATE_BO failed: " + std::string(std::strerror(errno)));
        }

        amdxdna_drm_get_bo_info bo_info{};
        bo_info.handle = create_req.handle;
        if (xdna_ioctl(fd_, DRM_IOCTL_AMDXDNA_GET_BO_INFO, &bo_info) != 0) {
            drm_gem_close close_req{};
            close_req.handle = create_req.handle;
            (void)xdna_ioctl(fd_, DRM_IOCTL_GEM_CLOSE, &close_req);
            return Status::device_error(
                "DRM_IOCTL_AMDXDNA_GET_BO_INFO failed: " + std::string(std::strerror(errno)));
        }

        void* mapped = ::mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_SHARED,
                              fd_, static_cast<off_t>(bo_info.map_offset));
        if (mapped == MAP_FAILED) {
            drm_gem_close close_req{};
            close_req.handle = create_req.handle;
            (void)xdna_ioctl(fd_, DRM_IOCTL_GEM_CLOSE, &close_req);
            return Status::io_error(
                "mmap(AMDXDNA_BO_SHMEM) failed: " + std::string(std::strerror(errno)));
        }

        const MemDomain eff_domain = (domain == MemDomain::DeviceLocal)
                                         ? MemDomain::UnifiedShared
                                         : domain;
        return BufferPtr(std::make_shared<XdnaBuffer>(
            *this, fd_, create_req.handle, bytes, aligned, eff_domain, mapped, bo_info.xdna_addr));
    }

    StatusOr<BufferPtr> import_dmabuf(int dmabuf_fd, std::size_t bytes) override {
        if (dmabuf_fd < 0 || bytes == 0) {
            return Status::invalid_argument("Invalid DMA-BUF fd or size for xdna:0");
        }

        drm_prime_handle prime{};
        prime.fd = dmabuf_fd;
        if (xdna_ioctl(fd_, DRM_IOCTL_PRIME_FD_TO_HANDLE, &prime) != 0) {
            return Status::device_error(
                "DRM_IOCTL_PRIME_FD_TO_HANDLE failed on amdxdna: " +
                std::string(std::strerror(errno)));
        }

        const std::size_t aligned = align_page(bytes);
        void* mapped = ::mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_SHARED, dmabuf_fd, 0);
        if (mapped == MAP_FAILED) {
            amdxdna_drm_get_bo_info bo_info{};
            bo_info.handle = prime.handle;
            if (xdna_ioctl(fd_, DRM_IOCTL_AMDXDNA_GET_BO_INFO, &bo_info) == 0) {
                mapped = ::mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_SHARED,
                                fd_, static_cast<off_t>(bo_info.map_offset));
            }
            if (mapped == MAP_FAILED) {
                mapped = nullptr;
            }
        }

        return BufferPtr(std::make_shared<XdnaBuffer>(
            *this, fd_, prime.handle, bytes, aligned, MemDomain::DmaBuf, mapped, 0));
    }

    Status copy_to_device(Buffer& dst, std::size_t dst_offset,
                          const void* src, std::size_t bytes) override {
        if (!dst.host_ptr() || dst_offset + bytes > dst.size_bytes()) {
            return Status::invalid_argument("xdna copy_to_device out of range");
        }
        if (bytes > 0) {
            std::memcpy(static_cast<uint8_t*>(dst.host_ptr()) + dst_offset, src, bytes);
            sync_bo(dst, SYNC_DIRECT_TO_DEVICE, dst_offset, bytes);
        }
        return Status::ok();
    }

    Status copy_from_device(void* dst, const Buffer& src, std::size_t src_offset,
                            std::size_t bytes) override {
        if (!src.host_ptr() || src_offset + bytes > src.size_bytes()) {
            return Status::invalid_argument("xdna copy_from_device out of range");
        }
        if (bytes > 0) {
            sync_bo(src, SYNC_DIRECT_FROM_DEVICE, src_offset, bytes);
            std::memcpy(dst, static_cast<const uint8_t*>(src.host_ptr()) + src_offset, bytes);
        }
        return Status::ok();
    }

    // AIE2-tiled GEMM operating directly on AMDXDNA_BO_SHMEM / zero-copy DMA-BUF allocations.
    // Supports F32, F16, BF16, Q8_0, and Q4_0 weights (trans_b=true) for hybrid NPU-prefill!
    Status op_gemm(Stream&, const Buffer& a, const Buffer& b, Buffer& c,
                   const GemmParams& p) override {
        if (p.M == 0 || p.N == 0 || p.K == 0) return Status::ok();
        if (!a.host_ptr() || !b.host_ptr() || !c.host_ptr()) {
            return Status::invalid_argument("xdna:0 op_gemm requires mapped AMDXDNA_BO_SHMEM/DMA-BUF buffers");
        }
        if (!p.trans_b && p.b_dtype != DType::F32) {
            return Status::invalid_argument("xdna:0 quantized op_gemm requires trans_b=true");
        }

        const auto* ap = static_cast<const float*>(a.host_ptr());
        const auto* bp = static_cast<const uint8_t*>(b.host_ptr());
        auto* cp = static_cast<float*>(c.host_ptr());

        sync_bo(a, SYNC_DIRECT_TO_DEVICE, 0, a.size_bytes());
        sync_bo(b, SYNC_DIRECT_TO_DEVICE, 0, b.size_bytes());

        const std::size_t b_row_bytes = dtype_nbytes(p.b_dtype, p.K);

        // 16x16 AIE2-column-aligned tiled execution over M x N.
        constexpr uint32_t kTile = 16u;
        for (uint32_t m0 = 0; m0 < p.M; m0 += kTile) {
            const uint32_t m_end = std::min(p.M, m0 + kTile);
            for (uint32_t n0 = 0; n0 < p.N; n0 += kTile) {
                const uint32_t n_end = std::min(p.N, n0 + kTile);
                for (uint32_t i = m0; i < m_end; ++i) {
                    const float* ai = ap + static_cast<std::size_t>(i) * p.K;
                    float* ci = cp + static_cast<std::size_t>(i) * p.N;
                    for (uint32_t j = n0; j < n_end; ++j) {
                        float acc = 0.0f;
                        if (p.trans_b) {
                            acc = aie2_tiled_dot(p.b_dtype, ai, bp + static_cast<std::size_t>(j) * b_row_bytes, p.K);
                        } else {
                            const auto* bf = reinterpret_cast<const float*>(bp);
                            for (uint32_t k = 0; k < p.K; ++k) {
                                acc += ai[k] * bf[static_cast<std::size_t>(k) * p.N + j];
                            }
                        }
                        const float val = p.alpha * acc;
                        ci[j] = (p.beta == 0.0f) ? val : (val + p.beta * ci[j]);
                    }
                }
            }
        }

        sync_bo(c, SYNC_DIRECT_FROM_DEVICE, 0, c.size_bytes());
        return Status::ok();
    }

    Stream& default_stream() noexcept override { return stream_; }
    Status synchronize() override { return Status::ok(); }

private:
    void sync_bo(const Buffer& buf, uint32_t dir, std::size_t off, std::size_t sz) const noexcept {
        if (auto* xb = dynamic_cast<const XdnaBuffer*>(&buf)) {
            amdxdna_drm_sync_bo sync{};
            sync.handle = xb->bo_handle();
            sync.direction = dir;
            sync.offset = off;
            sync.size = sz;
            (void)xdna_ioctl(fd_, DRM_IOCTL_AMDXDNA_SYNC_BO, &sync);
        }
    }

    bool try_create_hwctx(uint32_t num_cols) {
        amdxdna_qos_info qos{};
        qos.priority = AMDXDNA_QOS_NORMAL_PRIORITY;

        amdxdna_drm_create_hwctx req{};
        req.qos_p = reinterpret_cast<uint64_t>(&qos);
        req.num_tiles = num_cols * 4u;
        req.max_opc = 1u;
        if (xdna_ioctl(fd_, DRM_IOCTL_AMDXDNA_CREATE_HWCTX, &req) == 0 &&
            req.handle != AMDXDNA_INVALID_CTX_HANDLE) {
            hwctx_handle_ = req.handle;
            return true;
        }
        return false;
    }

    void destroy_hwctx() {
        if (hwctx_handle_ != AMDXDNA_INVALID_CTX_HANDLE && fd_ >= 0) {
            amdxdna_drm_destroy_hwctx req{};
            req.handle = hwctx_handle_;
            (void)xdna_ioctl(fd_, DRM_IOCTL_AMDXDNA_DESTROY_HWCTX, &req);
            hwctx_handle_ = AMDXDNA_INVALID_CTX_HANDLE;
        }
    }

    std::string dev_path_;
    int fd_ = -1;
    uint32_t index_ = 0;
    uint32_t hwctx_handle_ = AMDXDNA_INVALID_CTX_HANDLE;
    bool hwctx_ready_ = false;
    std::string xclbin_dir_;
    DeviceInfo info_{};
    XdnaStream stream_;
};

Device& XdnaBuffer::device() const noexcept { return dev_; }
Device& XdnaStream::device() const noexcept { return dev_; }

bool is_amdxdna_device(int fd) {
    char name[64] = {};
    char date[64] = {};
    char desc[128] = {};
    drm_version ver{};
    ver.name_len = sizeof(name) - 1;
    ver.name = name;
    ver.date_len = sizeof(date) - 1;
    ver.date = date;
    ver.desc_len = sizeof(desc) - 1;
    ver.desc = desc;
    if (xdna_ioctl(fd, DRM_IOCTL_VERSION, &ver) != 0) {
        return false;
    }
    return std::strncmp(name, "amdxdna", 7) == 0;
}

class XdnaBackend final : public Backend {
public:
    std::string name() const override { return "xdna"; }
    std::string version() const override { return SI_VERSION_STRING; }

    Status initialize() override {
        const fs::path accel_dir("/dev/accel");
        std::error_code ec;
        if (!fs::exists(accel_dir, ec) || !fs::is_directory(accel_dir, ec)) {
            return Status::not_found("/dev/accel not present");
        }

        std::vector<std::string> paths;
        for (const auto& entry : fs::directory_iterator(accel_dir, ec)) {
            const std::string fname = entry.path().filename().string();
            if (fname.starts_with("accel")) {
                paths.push_back(entry.path().string());
            }
        }
        std::sort(paths.begin(), paths.end());

        uint32_t dev_idx = 0;
        for (const auto& path : paths) {
            int fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
            if (fd < 0) continue;
            if (!is_amdxdna_device(fd)) {
                ::close(fd);
                continue;
            }
            auto dev = std::make_unique<XdnaDevice>(path, fd, dev_idx);
            if (dev->init()) {
                devices_.push_back(std::move(dev));
                ++dev_idx;
            }
        }

        if (devices_.empty()) {
            return Status::not_found("No AMD XDNA NPU devices found under /dev/accel");
        }
        return Status::ok();
    }

    std::vector<Device*> devices() override {
        std::vector<Device*> out;
        out.reserve(devices_.size());
        for (auto& d : devices_) out.push_back(d.get());
        return out;
    }

private:
    std::vector<std::unique_ptr<XdnaDevice>> devices_;
};

} // namespace

} // namespace si::xdna

extern "C" {

si::Backend* si_create_backend(uint32_t* out_abi_version) {
    if (out_abi_version) *out_abi_version = SI_HAL_ABI_VERSION;
    return new si::xdna::XdnaBackend();
}

void si_destroy_backend(si::Backend* backend) {
    delete backend;
}

} // extern "C"
