#include <drm/drm.h>
#include <drm/ivpu_accel.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/sysinfo.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "smoothinfer/hal.h"

namespace si::intel_npu {

namespace {

namespace fs = std::filesystem;

int ivpu_ioctl(int fd, unsigned long req, void* arg) {
    int ret;
    do {
        ret = ::ioctl(fd, req, arg);
    } while (ret == -1 && (errno == EINTR || errno == EAGAIN));
    return ret;
}

bool query_param(int fd, uint32_t param, uint64_t& out, uint32_t index = 0) {
    drm_ivpu_param p{};
    p.param = param;
    p.index = index;
    if (ivpu_ioctl(fd, DRM_IOCTL_IVPU_GET_PARAM, &p) != 0) return false;
    out = p.value;
    return true;
}

std::size_t align_page(std::size_t bytes) noexcept {
    const long ps = ::sysconf(_SC_PAGESIZE);
    const std::size_t page = ps > 0 ? static_cast<std::size_t>(ps) : 4096;
    if (bytes == 0) return page;
    return ((bytes + page - 1) / page) * page;
}

class IntelNpuDevice;

class IntelNpuBuffer final : public Buffer {
public:
    IntelNpuBuffer(IntelNpuDevice& dev, int fd, uint32_t handle, std::size_t req_size,
                   std::size_t mapped_size, MemDomain dom, void* mapped)
        : dev_(dev), fd_(fd), handle_(handle), req_size_(req_size),
          mapped_size_(mapped_size), domain_(dom), mapped_(mapped) {}

    ~IntelNpuBuffer() override {
        if (mapped_ && mapped_ != MAP_FAILED) {
            ::munmap(mapped_, mapped_size_);
        }
        if (handle_ != 0 && fd_ >= 0) {
            drm_gem_close c{};
            c.handle = handle_;
            (void)ivpu_ioctl(fd_, DRM_IOCTL_GEM_CLOSE, &c);
        }
    }

    Device& device() const noexcept override;
    std::size_t size_bytes() const noexcept override { return req_size_; }
    MemDomain domain() const noexcept override { return domain_; }
    void* host_ptr() const noexcept override { return mapped_; }
    void* native_handle() const noexcept override {
        return reinterpret_cast<void*>(static_cast<uintptr_t>(handle_));
    }

    int export_dmabuf_fd() const noexcept override {
        if (handle_ == 0 || fd_ < 0) return -1;
        drm_prime_handle prime{};
        prime.handle = handle_;
        prime.flags = DRM_CLOEXEC | DRM_RDWR;
        prime.fd = -1;
        if (ivpu_ioctl(fd_, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime) != 0) return -1;
        return prime.fd;
    }

private:
    IntelNpuDevice& dev_;
    int fd_ = -1;
    uint32_t handle_ = 0;
    std::size_t req_size_ = 0;
    std::size_t mapped_size_ = 0;
    MemDomain domain_ = MemDomain::UnifiedShared;
    void* mapped_ = nullptr;
};

class IntelNpuStream final : public Stream {
public:
    explicit IntelNpuStream(IntelNpuDevice& dev) : dev_(dev) {}
    Device& device() const noexcept override;
    Status synchronize() override { return Status::ok(); }

private:
    IntelNpuDevice& dev_;
};

class IntelNpuDevice final : public Device {
public:
    IntelNpuDevice(std::string dev_path, int fd, uint32_t index)
        : dev_path_(std::move(dev_path)), fd_(fd), index_(index), stream_(*this) {}

    ~IntelNpuDevice() override {
        if (fd_ >= 0) ::close(fd_);
    }

    Status init() {
        uint64_t dev_id = 0, rev = 0, clk_hz = 0, tile_cfg = 0;
        (void)query_param(fd_, DRM_IVPU_PARAM_DEVICE_ID, dev_id);
        (void)query_param(fd_, DRM_IVPU_PARAM_DEVICE_REVISION, rev);
        (void)query_param(fd_, DRM_IVPU_PARAM_CORE_CLOCK_RATE, clk_hz);
        (void)query_param(fd_, DRM_IVPU_PARAM_TILE_CONFIG, tile_cfg);

        info_.id = "intel_npu:" + std::to_string(index_);
        info_.backend_name = "intel_npu";
        info_.vendor = "Intel";
        info_.kind = DeviceKind::Npu;
        info_.device_index = index_;

        // Identify NPU generation by PCI device ID (Meteor Lake / Arrow Lake / Lunar Lake / Panther Lake).
        if (dev_id == 0x643e) {
            info_.arch = "npu4_lnl";
            info_.name = "Intel AI Boost NPU 4 (Lunar Lake)";
            info_.tflops_int8 = 48.0;
        } else if (dev_id == 0xAD1D) {
            info_.arch = "npu3_arl";
            info_.name = "Intel AI Boost NPU (Arrow Lake)";
            info_.tflops_int8 = 13.0;
        } else if (dev_id == 0x7D1D) {
            info_.arch = "npu3_mtl";
            info_.name = "Intel AI Boost NPU 3 (Meteor Lake)";
            info_.tflops_int8 = 11.0;
        } else {
            char arch_buf[32];
            std::snprintf(arch_buf, sizeof(arch_buf), "ivpu_%04lx", static_cast<unsigned long>(dev_id));
            info_.arch = arch_buf;
            info_.name = "Intel NPU (intel_vpu)";
        }

        info_.clock_mhz = clk_hz > 0 ? static_cast<uint32_t>(clk_hz / 1000000ull) : 0u;
        info_.compute_units = tile_cfg > 0 ? static_cast<uint32_t>(__builtin_popcountll(tile_cfg)) : 0u;

        struct sysinfo si_mem{};
        if (::sysinfo(&si_mem) == 0) {
            const uint64_t unit = si_mem.mem_unit ? si_mem.mem_unit : 1;
            info_.mem_total_bytes = static_cast<uint64_t>(si_mem.totalram) * unit;
            info_.mem_avail_bytes = static_cast<uint64_t>(si_mem.freeram) * unit;
        }
        info_.unified_memory = true;
        info_.supports_dmabuf = true;
        info_.coherent_host_group_id = 1;
        info_.supported_ops = OpBit::Copy;
        info_.supported_quants = QuantBit::I8 | QuantBit::F16;

        char extra[256];
        std::snprintf(extra, sizeof(extra), "dev=%s pci=0x%04lx rev=%lu clk=%uMHz tiles=0x%lx",
                      dev_path_.c_str(), static_cast<unsigned long>(dev_id),
                      static_cast<unsigned long>(rev), info_.clock_mhz,
                      static_cast<unsigned long>(tile_cfg));
        info_.extra_info = extra;
        return Status::ok();
    }

    const DeviceInfo& info() const noexcept override { return info_; }
    DeviceInfo& mutable_info() noexcept override { return info_; }

    StatusOr<BufferPtr> allocate(std::size_t bytes, MemDomain domain) override {
        const std::size_t aligned = align_page(bytes);
        drm_ivpu_bo_create req{};
        req.size = aligned;
        req.flags = DRM_IVPU_BO_HIGH_MEM | DRM_IVPU_BO_MAPPABLE | DRM_IVPU_BO_CACHED;
        if (ivpu_ioctl(fd_, DRM_IOCTL_IVPU_BO_CREATE, &req) != 0) {
            return Status::out_of_memory("DRM_IOCTL_IVPU_BO_CREATE failed: " + std::string(std::strerror(errno)));
        }

        drm_ivpu_bo_info bi{};
        bi.handle = req.handle;
        if (ivpu_ioctl(fd_, DRM_IOCTL_IVPU_BO_INFO, &bi) != 0) {
            drm_gem_close c{};
            c.handle = req.handle;
            (void)ivpu_ioctl(fd_, DRM_IOCTL_GEM_CLOSE, &c);
            return Status::device_error("DRM_IOCTL_IVPU_BO_INFO failed");
        }

        void* mapped = ::mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_SHARED,
                              fd_, static_cast<off_t>(bi.mmap_offset));
        if (mapped == MAP_FAILED) {
            drm_gem_close c{};
            c.handle = req.handle;
            (void)ivpu_ioctl(fd_, DRM_IOCTL_GEM_CLOSE, &c);
            return Status::io_error("mmap(intel_vpu BO) failed");
        }

        const MemDomain eff = (domain == MemDomain::DeviceLocal) ? MemDomain::UnifiedShared : domain;
        return BufferPtr(std::make_shared<IntelNpuBuffer>(*this, fd_, req.handle, bytes, aligned, eff, mapped));
    }

    StatusOr<BufferPtr> import_dmabuf(int dmabuf_fd, std::size_t bytes) override {
        if (dmabuf_fd < 0 || bytes == 0) return Status::invalid_argument("Invalid DMA-BUF fd");
        drm_prime_handle prime{};
        prime.fd = dmabuf_fd;
        if (ivpu_ioctl(fd_, DRM_IOCTL_PRIME_FD_TO_HANDLE, &prime) != 0) {
            return Status::device_error("DRM_IOCTL_PRIME_FD_TO_HANDLE failed on intel_vpu");
        }
        const std::size_t aligned = align_page(bytes);
        void* mapped = ::mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_SHARED, dmabuf_fd, 0);
        if (mapped == MAP_FAILED) mapped = nullptr;
        return BufferPtr(std::make_shared<IntelNpuBuffer>(*this, fd_, prime.handle, bytes, aligned, MemDomain::DmaBuf, mapped));
    }

    Status copy_to_device(Buffer& dst, std::size_t dst_offset, const void* src, std::size_t bytes) override {
        if (!dst.host_ptr() || dst_offset + bytes > dst.size_bytes()) return Status::invalid_argument("intel_npu copy OOB");
        if (bytes > 0) std::memcpy(static_cast<uint8_t*>(dst.host_ptr()) + dst_offset, src, bytes);
        return Status::ok();
    }

    Status copy_from_device(void* dst, const Buffer& src, std::size_t src_offset, std::size_t bytes) override {
        if (!src.host_ptr() || src_offset + bytes > src.size_bytes()) return Status::invalid_argument("intel_npu copy OOB");
        if (bytes > 0) std::memcpy(dst, static_cast<const uint8_t*>(src.host_ptr()) + src_offset, bytes);
        return Status::ok();
    }

    Stream& default_stream() noexcept override { return stream_; }
    Status synchronize() override { return Status::ok(); }

private:
    std::string dev_path_;
    int fd_ = -1;
    uint32_t index_ = 0;
    DeviceInfo info_{};
    IntelNpuStream stream_;
};

Device& IntelNpuBuffer::device() const noexcept { return dev_; }
Device& IntelNpuStream::device() const noexcept { return dev_; }

bool is_intel_vpu_device(int fd) {
    char name[64] = {}, date[64] = {}, desc[128] = {};
    drm_version ver{};
    ver.name_len = sizeof(name) - 1; ver.name = name;
    ver.date_len = sizeof(date) - 1; ver.date = date;
    ver.desc_len = sizeof(desc) - 1; ver.desc = desc;
    if (ivpu_ioctl(fd, DRM_IOCTL_VERSION, &ver) != 0) return false;
    return std::strncmp(name, "intel_vpu", 9) == 0 || std::strncmp(name, "ivpu", 4) == 0;
}

class IntelNpuBackend final : public Backend {
public:
    std::string name() const override { return "intel_npu"; }
    std::string version() const override { return SI_VERSION_STRING; }

    Status initialize() override {
        const fs::path accel_dir("/dev/accel");
        std::error_code ec;
        if (!fs::exists(accel_dir, ec) || !fs::is_directory(accel_dir, ec)) {
            return Status::not_found("/dev/accel not present");
        }
        std::vector<std::string> paths;
        for (const auto& e : fs::directory_iterator(accel_dir, ec)) {
            if (e.path().filename().string().starts_with("accel")) paths.push_back(e.path().string());
        }
        std::sort(paths.begin(), paths.end());

        uint32_t idx = 0;
        for (const auto& path : paths) {
            int fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
            if (fd < 0) continue;
            if (!is_intel_vpu_device(fd)) { ::close(fd); continue; }
            auto dev = std::make_unique<IntelNpuDevice>(path, fd, idx);
            if (dev->init()) {
                devices_.push_back(std::move(dev));
                ++idx;
            }
        }
        if (devices_.empty()) return Status::not_found("No Intel NPU (intel_vpu) devices found");
        return Status::ok();
    }

    std::vector<Device*> devices() override {
        std::vector<Device*> out;
        out.reserve(devices_.size());
        for (auto& d : devices_) out.push_back(d.get());
        return out;
    }

private:
    std::vector<std::unique_ptr<IntelNpuDevice>> devices_;
};

} // namespace

} // namespace si::intel_npu

extern "C" {

si::Backend* si_create_backend(uint32_t* out_abi_version) {
    if (out_abi_version) *out_abi_version = SI_HAL_ABI_VERSION;
    return new si::intel_npu::IntelNpuBackend();
}

void si_destroy_backend(si::Backend* backend) {
    delete backend;
}

} // extern "C"
