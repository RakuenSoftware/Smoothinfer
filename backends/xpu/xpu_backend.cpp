#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#define RAD_GGML_TABLE_QUAL static constexpr
#include "smoothinfer/ggml_decode.h"
#include "smoothinfer/hal.h"

namespace si::xpu {

namespace {

inline float f16_bits_to_f32(uint16_t h) noexcept {
    return rad_ggml_f16_to_f32(h);
}

inline uint16_t f32_to_f16_bits(float v) noexcept {
    sycl::half hv = static_cast<sycl::half>(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &hv, sizeof(bits));
    return bits;
}

inline float bf16_bits_to_f32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float fp8_e4m3_to_f32(uint8_t v) noexcept {
    const bool neg = (v & 0x80u) != 0u;
    const uint32_t e = (v >> 3u) & 0x0Fu;
    const uint32_t m = v & 0x07u;
    const float val = (e == 0u)
        ? (static_cast<float>(m) * (1.0f / 512.0f))
        : ((1.0f + static_cast<float>(m) * 0.125f) * sycl::exp2(static_cast<float>(static_cast<int>(e) - 7)));
    return neg ? -val : val;
}

inline float fp4_e2m1_to_f32(uint32_t nib) noexcept {
    constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nib & 0x0Fu];
}

inline int dtype_to_rad_ggml(DType dt) noexcept {
    switch (dt) {
        case DType::Q4_0:    return RAD_GG_Q4_0;
        case DType::Q4_1:    return RAD_GG_Q4_1;
        case DType::Q5_0:    return RAD_GG_Q5_0;
        case DType::Q5_1:    return RAD_GG_Q5_1;
        case DType::Q8_0:    return RAD_GG_Q8_0;
        case DType::IQ4_NL:  return RAD_GG_IQ4_NL;
        case DType::Q2_K:    return RAD_GG_Q2_K;
        case DType::Q3_K:    return RAD_GG_Q3_K;
        case DType::Q4_K:    return RAD_GG_Q4_K;
        case DType::Q5_K:    return RAD_GG_Q5_K;
        case DType::Q6_K:    return RAD_GG_Q6_K;
        case DType::IQ4_XS:  return RAD_GG_IQ4_XS;
        case DType::IQ2_XXS: return RAD_GG_IQ2_XXS;
        case DType::IQ2_XS:  return RAD_GG_IQ2_XS;
        case DType::IQ2_S:   return RAD_GG_IQ2_S;
        case DType::IQ3_XXS: return RAD_GG_IQ3_XXS;
        case DType::IQ3_S:   return RAD_GG_IQ3_S;
        case DType::IQ1_S:   return RAD_GG_IQ1_S;
        case DType::IQ1_M:   return RAD_GG_IQ1_M;
        default:             return -1;
    }
}

inline uint32_t xpu_f32_to_fp8_e4m3_pos(float x) noexcept {
    if (x <= 0.0f) return 0u;
    if (x >= 448.0f) return 0x7Eu;
    if (x < 0.015625f) {
        const float sc = x * 512.0f;
        const int fl = static_cast<int>(sc);
        const float fr = sc - static_cast<float>(fl);
        int q = fl + ((fr > 0.5f || (fr == 0.5f && (fl & 1) != 0)) ? 1 : 0);
        if (q < 0) q = 0;
        if (q > 8) q = 8;
        return static_cast<uint32_t>(q);
    }
    uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint32_t rbits = bits + 0x0007FFFFu + ((bits >> 20u) & 1u);
    const uint32_t exp = ((rbits >> 23u) & 0xFFu) - 120u;
    const uint32_t man = (rbits >> 20u) & 7u;
    const uint32_t code = (exp << 3u) | man;
    return code > 0x7Eu ? 0x7Eu : code;
}

inline float xpu_fp8_e4m3_pos_to_f32(uint32_t u) noexcept {
    const uint32_t v = u & 0x7Fu;
    const uint32_t e = (v >> 3u) & 0xFu;
    const uint32_t m = v & 7u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 512.0f);
    const uint32_t bits = ((e + 120u) << 23u) | (m << 20u);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint32_t xpu_f32_to_fp4_e2m1(float x) noexcept {
    const uint32_t sign = (x < 0.0f) ? 8u : 0u;
    const float a = sycl::fabs(x);
    uint32_t mag;
    if      (a <= 0.25f) mag = 0u;
    else if (a <  0.75f) mag = 1u;
    else if (a <= 1.25f) mag = 2u;
    else if (a <  1.75f) mag = 3u;
    else if (a <= 2.50f) mag = 4u;
    else if (a <  3.50f) mag = 5u;
    else if (a <= 5.00f) mag = 6u;
    else                 mag = 7u;
    return sign | mag;
}

inline float xpu_fp4_e2m1_to_f32(uint32_t nib) noexcept {
    const uint32_t mag = nib & 7u;
    float v;
    if      (mag == 0u) v = 0.0f;
    else if (mag == 1u) v = 0.5f;
    else if (mag == 2u) v = 1.0f;
    else if (mag == 3u) v = 1.5f;
    else if (mag == 4u) v = 2.0f;
    else if (mag == 5u) v = 3.0f;
    else if (mag == 6u) v = 4.0f;
    else                v = 6.0f;
    return (nib & 8u) ? -v : v;
}

inline uint32_t xpu_f32_to_fp8_e4m3_signed(float x) noexcept {
    const uint32_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    return sign | xpu_f32_to_fp8_e4m3_pos(sycl::fabs(x));
}

inline uint32_t xpu_ue8m0_from_amax(float amax, float fmt_max) noexcept {
    if (amax <= 0.0f) return 0u;
    const float ratio = amax / fmt_max;
    uint32_t bits = 0u;
    std::memcpy(&bits, &ratio, sizeof(bits));
    uint32_t e = (bits >> 23u) & 0xFFu;
    if ((bits & 0x7FFFFFu) != 0u) ++e;
    if (e < 1u) e = 1u;
    if (e > 253u) e = 253u;
    return e;
}

inline float xpu_ue8m0_to_f32(uint32_t e) noexcept {
    if (e == 0u) return 0.0f;
    const uint32_t bits = e << 23u;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float xpu_ue8m0_inv_f32(uint32_t e) noexcept {
    if (e == 0u) return 0.0f;
    const uint32_t bits = (254u - e) << 23u;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline int32_t xpu_e2m1_to_i8(uint32_t nib) noexcept {
    static constexpr int8_t kLut[16] = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12};
    return static_cast<int32_t>(kLut[nib & 15u]);
}

inline int32_t xpu_fp8_to_i8(uint32_t b, uint32_t e_eff) noexcept {
    const uint32_t e = (b >> 3u) & 0xFu;
    const uint32_t m = b & 7u;
    const uint32_t e_nz = (e > 0u) ? e : 1u;
    const uint32_t sig  = (e > 0u) ? (8u | m) : m;
    const uint32_t sh   = e_eff - e_nz;
    uint32_t mag = 0u;
    if (sh == 0u)      mag = sig << 3u;
    else if (sh <= 7u) mag = ((sig << 3u) + (1u << (sh - 1u))) >> sh;
    return (b & 0x80u) ? -static_cast<int32_t>(mag) : static_cast<int32_t>(mag);
}

inline float xpu_exp_eff_to_scale(uint32_t e_eff) noexcept {
    const uint32_t bits = (e_eff + 114u) << 23u;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint32_t kv_stride_words_xpu(uint32_t kv_dt, uint32_t hd) noexcept {
    if (kv_dt == 0u) return hd;
    if (kv_dt == 1u) return (hd + 1u) >> 1;
    if (kv_dt == 2u || kv_dt == 6u) return 1u + ((hd + 3u) >> 2);
    if (kv_dt == 3u) return 1u + ((hd + 7u) >> 3);
    if (kv_dt == 4u) return 1u + ((hd + 7u) >> 3) + ((hd + 15u) >> 4);
    if (kv_dt == 5u) return 1u + ((((hd + 15u) >> 4) + 3u) >> 2) + ((hd + 7u) >> 3);
    if (kv_dt == 7u) return ((((hd + 31u) >> 5) + 3u) >> 2) + ((hd + 3u) >> 2);
    if (kv_dt == 8u) return ((((hd + 31u) >> 5) + 3u) >> 2) + ((hd + 7u) >> 3);
    return hd;
}

inline float kv_load_elem_xpu(const uint32_t* buf, uint32_t base_w, uint32_t d,
                              uint32_t hd, uint32_t kv_dt) noexcept {
    if (kv_dt == 0u) {
        float f = 0.0f;
        const uint32_t u = buf[base_w + d];
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }
    if (kv_dt == 1u) {
        const uint32_t w = buf[base_w + (d >> 1)];
        const uint16_t h = static_cast<uint16_t>(((d & 1u) == 0u) ? (w & 0xFFFFu) : (w >> 16));
        return f16_bits_to_f32(h);
    }
    float sc = 0.0f;
    const uint32_t sc_u = buf[base_w];
    std::memcpy(&sc, &sc_u, sizeof(sc));
    if (kv_dt == 2u) {
        const uint32_t w = buf[base_w + 1u + (d >> 2)];
        const int32_t b = static_cast<int8_t>((w >> ((d & 3u) * 8u)) & 0xFFu);
        return static_cast<float>(b) * sc;
    }
    if (kv_dt == 3u) {
        const uint32_t w = buf[base_w + 1u + (d >> 3)];
        const uint32_t nib = (w >> ((d & 7u) * 4u)) & 0x0Fu;
        return (static_cast<float>(nib) - 7.5f) * sc;
    }
    if (kv_dt == 5u) {
        const uint32_t blk  = d >> 4u;
        const uint32_t sc_w = (((hd + 15u) >> 4u) + 3u) >> 2u;
        const uint32_t fp8  = (buf[base_w + 1u + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        const uint32_t nib  = (buf[base_w + 1u + sc_w + (d >> 3u)] >> ((d & 7u) * 4u)) & 0x0Fu;
        return xpu_fp4_e2m1_to_f32(nib) * (sc * xpu_fp8_e4m3_pos_to_f32(fp8));
    }
    const uint32_t lo_w = (hd + 7u) >> 3;
    const uint32_t wl = buf[base_w + 1u + (d >> 3)];
    const uint32_t lo = (wl >> ((d & 7u) * 4u)) & 0x0Fu;
    const uint32_t wh = buf[base_w + 1u + lo_w + (d >> 4)];
    const uint32_t hi = (wh >> ((d & 15u) * 2u)) & 0x03u;
    const uint32_t u6 = lo | (hi << 4);
    return (static_cast<float>(u6) - 31.5f) * sc;
}

inline constexpr uint32_t kXpuKvI4rSigns[16] = {
    0xa80e5d37u, 0xa09eeca0u, 0x74da0220u, 0x1e739660u,
    0x63a4ec35u, 0x42061f18u, 0x392919a2u, 0xb850ed2eu,
    0x9d1c3a5bu, 0x2f48e163u, 0xc7a904d2u, 0x518b6e0fu,
    0xe432d987u, 0x7b6510acu, 0x0c9fa374u, 0xd8534be1u,
};

inline void fwht_rotate_xpu(float* x, uint32_t n) noexcept {
    if (n <= 1u || (n & (n - 1u)) != 0u) return;
    for (uint32_t i = 0; i < n; ++i) {
        if (((kXpuKvI4rSigns[(i >> 5) & 15u] >> (i & 31u)) & 1u) != 0u) x[i] = -x[i];
    }
    for (uint32_t h = 1u; h < n; h <<= 1) {
        for (uint32_t i = 0; i < n; i += (h << 1)) {
            for (uint32_t j = 0; j < h; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + h];
                x[i + j] = u + v;
                x[i + j + h] = u - v;
            }
        }
    }
    const float inv = sycl::rsqrt(static_cast<float>(n));
    for (uint32_t i = 0; i < n; ++i) x[i] *= inv;
}

inline void fwht_unrotate_xpu(float* x, uint32_t n) noexcept {
    if (n <= 1u || (n & (n - 1u)) != 0u) return;
    for (uint32_t h = 1u; h < n; h <<= 1) {
        for (uint32_t i = 0; i < n; i += (h << 1)) {
            for (uint32_t j = 0; j < h; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + h];
                x[i + j] = u + v;
                x[i + j + h] = u - v;
            }
        }
    }
    const float inv = sycl::rsqrt(static_cast<float>(n));
    for (uint32_t i = 0; i < n; ++i) {
        const float s = (((kXpuKvI4rSigns[(i >> 5) & 15u] >> (i & 31u)) & 1u) != 0u) ? -inv : inv;
        x[i] *= s;
    }
}

class XpuDevice;

class XpuBuffer final : public Buffer {
public:
    XpuBuffer(XpuDevice& dev, sycl::queue& q, void* ptr, std::size_t size, MemDomain dom, bool host_vis)
        : dev_(dev), q_(q), ptr_(ptr), size_(size), domain_(dom), host_vis_(host_vis) {}

    ~XpuBuffer() override {
        if (ptr_) sycl::free(ptr_, q_);
    }

    Device& device() const noexcept override;
    std::size_t size_bytes() const noexcept override { return size_; }
    MemDomain domain() const noexcept override { return domain_; }
    void* host_ptr() const noexcept override { return host_vis_ ? ptr_ : nullptr; }
    void* native_handle() const noexcept override { return ptr_; }

private:
    XpuDevice& dev_;
    sycl::queue& q_;
    void* ptr_ = nullptr;
    std::size_t size_ = 0;
    MemDomain domain_ = MemDomain::DeviceLocal;
    bool host_vis_ = false;
};

class XpuStream final : public Stream {
public:
    XpuStream(XpuDevice& dev, sycl::queue& q) : dev_(dev), q_(q) {}
    Device& device() const noexcept override;
    Status synchronize() override {
        q_.wait_and_throw();
        return Status::ok();
    }

private:
    XpuDevice& dev_;
    sycl::queue& q_;
};

class XpuDevice final : public Device {
public:
    XpuDevice(const sycl::device& sdev, uint32_t index)
        : sdev_(sdev), q_(sdev, sycl::property::queue::in_order{}), stream_(*this, q_) {
        const std::string dname = sdev.get_info<sycl::info::device::name>();
        const bool is_unified = sdev.has(sycl::aspect::usm_host_allocations) &&
                                sdev.has(sycl::aspect::usm_shared_allocations);
        auto has_sub = [&](const char* sub) { return dname.find(sub) != std::string::npos; };
        std::string arch = is_unified ? "xe_lp" : "xe_hpg";
        if (has_sub("Xe3")) arch = "xe3";
        else if (has_sub("Arc(tm) B") || has_sub("BMG")) arch = "xe2_hpg";
        else if (has_sub("Lunar Lake") || has_sub("Arc(tm) 1")) arch = "xe2_lpg";
        else if (has_sub("Arc(tm) A") || has_sub("Arc(tm) Pro A") || has_sub("DG2")) arch = "xe_hpg";
        else if (has_sub("Meteor Lake") || has_sub("Arrow Lake") || has_sub("Arc(tm) Graphics")) arch = "xe_lpg";
        else if (has_sub("UHD Graphics 7") || has_sub("Iris(R) Xe") || has_sub("Xe Graphics") || has_sub("DG1")) arch = "xe_lp";
        max_wg_size_ = std::max<std::size_t>(16u, sdev.get_info<sycl::info::device::max_work_group_size>());
        local_mem_bytes_ = sdev.get_info<sycl::info::device::local_mem_size>();
        has_fp16_ = sdev.has(sycl::aspect::fp16);

        info_.id = "xpu:" + std::to_string(index);
        info_.backend_name = "xpu";
        info_.name = dname;
        info_.vendor = "Intel";
        info_.arch = arch;
        info_.kind = is_unified ? DeviceKind::IntegratedGpu : DeviceKind::DiscreteGpu;
        info_.device_index = index;
        info_.mem_total_bytes = sdev.get_info<sycl::info::device::global_mem_size>();
        info_.mem_avail_bytes = info_.mem_total_bytes;
        info_.unified_memory = is_unified;
        info_.supports_dmabuf = false;
        info_.coherent_host_group_id = is_unified ? 1u : 0u;
        info_.compute_units = sdev.get_info<sycl::info::device::max_compute_units>();
        info_.clock_mhz = sdev.get_info<sycl::info::device::max_clock_frequency>();
        info_.supported_ops = OpBit::CoreM0 | OpBit::MoeRoute;
        info_.supported_quants = QuantBit::F32 | QuantBit::F16 | QuantBit::BF16 |
                                 QuantBit::FP8_E4M3 | QuantBit::I8 | QuantBit::MXFP4 | QuantBit::MXFP8 |
                                 QuantBit::NVFP4 | QuantBit::NVFP4_SPLIT | QuantBit::AllGgml;
        info_.extra_info = "sycl_driver=" + sdev.get_info<sycl::info::device::driver_version>() +
                           " wg=" + std::to_string(max_wg_size_) +
                           " slm=" + std::to_string(local_mem_bytes_ / 1024u) + "KB" +
                           " fp16=" + (has_fp16_ ? "1" : "0");
    }

    const DeviceInfo& info() const noexcept override { return info_; }
    DeviceInfo& mutable_info() noexcept override { return info_; }

    StatusOr<BufferPtr> allocate(std::size_t bytes, MemDomain domain) override {
        if (bytes == 0) bytes = 64;
        void* ptr = nullptr;
        bool host_vis = false;
        if (domain == MemDomain::HostPinned) {
            ptr = sycl::malloc_host(bytes, q_);
            host_vis = true;
        } else if (domain == MemDomain::UnifiedShared || info_.unified_memory) {
            ptr = sycl::malloc_shared(bytes, q_);
            host_vis = true;
        } else {
            ptr = sycl::malloc_device(bytes, q_);
        }
        if (!ptr) return Status::out_of_memory("SYCL malloc failed on " + info_.id);
        return BufferPtr(std::make_shared<XpuBuffer>(*this, q_, ptr, bytes, domain, host_vis));
    }

    Status copy_to_device(Buffer& dst, std::size_t dst_offset,
                          const void* src, std::size_t bytes) override {
        if (dst_offset + bytes > dst.size_bytes()) return Status::invalid_argument("xpu copy_to_device OOB");
        if (bytes == 0) return Status::ok();
        q_.memcpy(static_cast<uint8_t*>(dst.native_handle()) + dst_offset, src, bytes).wait();
        return Status::ok();
    }

    Status copy_from_device(void* dst, const Buffer& src, std::size_t src_offset,
                            std::size_t bytes) override {
        if (src_offset + bytes > src.size_bytes()) return Status::invalid_argument("xpu copy_from_device OOB");
        if (bytes == 0) return Status::ok();
        q_.memcpy(dst, static_cast<const uint8_t*>(src.native_handle()) + src_offset, bytes).wait();
        return Status::ok();
    }

    Status copy_buffer(Stream&, const Buffer& src, std::size_t src_offset,
                       Buffer& dst, std::size_t dst_offset, std::size_t bytes) override {
        if (src_offset + bytes > src.size_bytes() || dst_offset + bytes > dst.size_bytes()) {
            return Status::invalid_argument("xpu copy_buffer OOB");
        }
        if (bytes == 0) return Status::ok();
        q_.memcpy(static_cast<uint8_t*>(dst.native_handle()) + dst_offset,
                  static_cast<const uint8_t*>(src.native_handle()) + src_offset, bytes);
        return Status::ok();
    }

    Stream& default_stream() noexcept override { return stream_; }
    Status synchronize() override { return stream_.synchronize(); }

    Status op_add(Stream&, const Buffer& a, const Buffer& b, Buffer& y, const AddParams& p) override {
        if (p.count == 0) return Status::ok();
        const auto* ap = static_cast<const float*>(a.native_handle());
        const auto* bp = static_cast<const float*>(b.native_handle());
        auto* yp = static_cast<float*>(y.native_handle());
        q_.parallel_for(sycl::range<1>(p.count), [=](sycl::id<1> i) { yp[i] = ap[i] + bp[i]; });
        return Status::ok();
    }

    Status op_silu_mul(Stream&, const Buffer& gate, const Buffer& up, Buffer& y, const SiluMulParams& p) override {
        if (p.count == 0) return Status::ok();
        const auto* gp = static_cast<const float*>(gate.native_handle());
        const auto* up_p = static_cast<const float*>(up.native_handle());
        auto* yp = static_cast<float*>(y.native_handle());
        const bool gelu = p.gelu;
        q_.parallel_for(sycl::range<1>(p.count), [=](sycl::id<1> i) {
            const float g = gp[i];
            float act;
            if (gelu) {
                const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
                act = 0.5f * g * (1.0f + sycl::tanh(inner));
            } else {
                act = g / (1.0f + sycl::exp(-g));
            }
            yp[i] = act * up_p[i];
        });
        return Status::ok();
    }

    Status op_scale_add(Stream&, const Buffer& x, Buffer& y, const ScaleAddParams& p) override {
        if (p.count == 0) return Status::ok();
        const auto* xp = static_cast<const float*>(x.native_handle());
        auto* yp = static_cast<float*>(y.native_handle());
        const float sc = p.scale;
        q_.parallel_for(sycl::range<1>(p.count), [=](sycl::id<1> i) { yp[i] += sc * xp[i]; });
        return Status::ok();
    }

    Status op_bias_add(Stream&, const Buffer& bias, Buffer& y, const BiasAddParams& p) override {
        const uint32_t total = p.rows * p.cols;
        if (total == 0) return Status::ok();
        const auto* bp = static_cast<const float*>(bias.native_handle());
        auto* yp = static_cast<float*>(y.native_handle());
        const uint32_t cols = p.cols;
        q_.parallel_for(sycl::range<1>(total), [=](sycl::id<1> i) { yp[i] += bp[i % cols]; });
        return Status::ok();
    }

    Status op_add_rmsnorm(Stream&, const Buffer& a, const Buffer& b,
                          const Buffer& w, Buffer& h_out, Buffer& y_norm,
                          const RmsNormParams& p) override {
        if (p.rows == 0 || p.cols == 0) return Status::ok();
        const auto* ap = static_cast<const float*>(a.native_handle());
        const auto* bp = static_cast<const float*>(b.native_handle());
        const auto* wp = static_cast<const float*>(w.native_handle());
        auto* hp = static_cast<float*>(h_out.native_handle());
        auto* yp = static_cast<float*>(y_norm.native_handle());
        const uint32_t cols = p.cols;
        const float eps = p.eps;
        const bool add_one = p.add_one;
        constexpr std::size_t kWg = 256;
        q_.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(p.rows) * kWg, kWg),
                        [=](sycl::nd_item<1> item) {
            const uint32_t row = static_cast<uint32_t>(item.get_group(0));
            const uint32_t lid = static_cast<uint32_t>(item.get_local_id(0));
            const std::size_t base = static_cast<std::size_t>(row) * cols;
            float partial = 0.0f;
            for (uint32_t c = lid; c < cols; c += kWg) {
                const float v = ap[base + c] + bp[base + c];
                hp[base + c] = v;
                partial += v * v;
            }
            const float sum_sq = sycl::reduce_over_group(item.get_group(), partial, sycl::plus<float>{});
            const float inv = sycl::rsqrt(sum_sq / static_cast<float>(cols) + eps);
            for (uint32_t c = lid; c < cols; c += kWg) {
                const float wv = add_one ? (1.0f + wp[c]) : wp[c];
                yp[base + c] = hp[base + c] * inv * wv;
            }
        });
        return Status::ok();
    }

    Status op_rmsnorm(Stream&, const Buffer& x, const Buffer& w, Buffer& y, const RmsNormParams& p) override {
        if (p.rows == 0 || p.cols == 0) return Status::ok();
        const auto* xp = static_cast<const float*>(x.native_handle());
        const auto* wp = static_cast<const float*>(w.native_handle());
        auto* yp = static_cast<float*>(y.native_handle());
        const uint32_t cols = p.cols;
        const float eps = p.eps;
        const bool add_one = p.add_one;
        constexpr std::size_t kWg = 64;
        q_.parallel_for(sycl::nd_range<1>(p.rows * kWg, kWg), [=](sycl::nd_item<1> item) {
            const uint32_t r = static_cast<uint32_t>(item.get_group_linear_id());
            const uint32_t lid = static_cast<uint32_t>(item.get_local_linear_id());
            const std::size_t base = static_cast<std::size_t>(r) * cols;
            float partial = 0.0f;
            for (uint32_t c = lid; c < cols; c += kWg) {
                const float v = xp[base + c];
                partial += v * v;
            }
            const float ss = sycl::reduce_over_group(item.get_group(), partial, sycl::plus<float>{});
            const float inv = sycl::rsqrt(ss / static_cast<float>(cols) + eps);
            for (uint32_t c = lid; c < cols; c += kWg) {
                yp[base + c] = xp[base + c] * inv * (add_one ? (1.0f + wp[c]) : wp[c]);
            }
        });
        return Status::ok();
    }

    Status op_softmax(Stream&, const Buffer& x, Buffer& y, const SoftmaxParams& p) override {
        if (p.rows == 0 || p.cols == 0) return Status::ok();
        const auto* xp = static_cast<const float*>(x.native_handle());
        auto* yp = static_cast<float*>(y.native_handle());
        const uint32_t cols = p.cols;
        constexpr std::size_t kWg = 64;
        q_.parallel_for(sycl::nd_range<1>(p.rows * kWg, kWg), [=](sycl::nd_item<1> item) {
            const uint32_t r = static_cast<uint32_t>(item.get_group_linear_id());
            const uint32_t lid = static_cast<uint32_t>(item.get_local_linear_id());
            const std::size_t base = static_cast<std::size_t>(r) * cols;
            float lmax = -3.402823466e+38f;
            for (uint32_t c = lid; c < cols; c += kWg) lmax = sycl::fmax(lmax, xp[base + c]);
            const float mx = sycl::reduce_over_group(item.get_group(), lmax, sycl::maximum<float>{});
            float lsum = 0.0f;
            for (uint32_t c = lid; c < cols; c += kWg) {
                const float e = sycl::exp(xp[base + c] - mx);
                yp[base + c] = e;
                lsum += e;
            }
            const float sum = sycl::reduce_over_group(item.get_group(), lsum, sycl::plus<float>{});
            const float inv = 1.0f / sum;
            for (uint32_t c = lid; c < cols; c += kWg) yp[base + c] *= inv;
        });
        return Status::ok();
    }

    Status op_rope(Stream&, const Buffer& x, Buffer& y, const RopeParams& p) override {
        const uint32_t half = p.head_dim >> 1;
        const uint32_t total = p.tokens * p.n_heads * half;
        if (total == 0) return Status::ok();
        const auto* xp = static_cast<const float*>(x.native_handle());
        auto* yp = static_cast<float*>(y.native_handle());
        q_.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx_id) {
            const uint32_t idx = static_cast<uint32_t>(idx_id);
            const uint32_t pair = idx % half;
            const uint32_t head_lin = idx / half;
            const uint32_t tok = head_lin / p.n_heads;
            const float pos = static_cast<float>(p.pos_offset + tok);
            const float freq = sycl::pow(p.theta, -2.0f * static_cast<float>(pair) / static_cast<float>(p.head_dim));
            const float angle = pos * freq;
            const float cs = sycl::cos(angle);
            const float sn = sycl::sin(angle);
            const uint32_t base = head_lin * p.head_dim;
            if (p.neox_style) {
                const float x0 = xp[base + pair], x1 = xp[base + pair + half];
                yp[base + pair] = x0 * cs - x1 * sn;
                yp[base + pair + half] = x0 * sn + x1 * cs;
            } else {
                const float x0 = xp[base + 2 * pair], x1 = xp[base + 2 * pair + 1];
                yp[base + 2 * pair] = x0 * cs - x1 * sn;
                yp[base + 2 * pair + 1] = x0 * sn + x1 * cs;
            }
        });
        return Status::ok();
    }

    Status op_qk_norm_rope(Stream&, Buffer& q, Buffer& k,
                           const Buffer* q_norm_w, const Buffer* k_norm_w,
                           const QkNormRopeParams& p) override {
        const uint32_t total_heads = p.n_q_heads + p.n_kv_heads;
        if (p.tokens == 0 || p.head_dim == 0 || total_heads == 0) return Status::ok();
        auto* qp = static_cast<float*>(q.native_handle());
        auto* kp = static_cast<float*>(k.native_handle());
        const auto* qwp = q_norm_w ? static_cast<const float*>(q_norm_w->native_handle()) : nullptr;
        const auto* kwp = k_norm_w ? static_cast<const float*>(k_norm_w->native_handle()) : nullptr;
        const uint32_t hd = p.head_dim;
        const uint32_t half = hd >> 1;
        const uint32_t n_qh = p.n_q_heads;
        const uint32_t n_kvh = p.n_kv_heads;
        const uint32_t pos_off = p.pos_offset;
        const float theta = p.theta;
        const float eps = p.eps;
        const bool neox = p.neox_style;
        const bool add_one = p.add_one;

        constexpr std::size_t kWg = 32;
        q_.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(p.tokens) * total_heads * kWg, kWg),
                        [=](sycl::nd_item<1> item) {
            const uint32_t g = static_cast<uint32_t>(item.get_group_linear_id());
            const uint32_t lid = static_cast<uint32_t>(item.get_local_linear_id());
            const uint32_t tok = g / total_heads;
            const uint32_t h_idx = g % total_heads;
            const bool is_k = (h_idx >= n_qh);
            float* base_ptr = is_k
                ? (kp + (static_cast<std::size_t>(tok) * n_kvh + (h_idx - n_qh)) * hd)
                : (qp + (static_cast<std::size_t>(tok) * n_qh + h_idx) * hd);
            const float* nw = is_k ? kwp : qwp;

            if (nw != nullptr) {
                float ss = 0.0f;
                for (uint32_t d = lid; d < hd; d += kWg) {
                    const float v = base_ptr[d];
                    ss += v * v;
                }
                const float tot = sycl::reduce_over_group(item.get_group(), ss, sycl::plus<float>{});
                const float inv = sycl::rsqrt(tot / static_cast<float>(hd) + eps);
                for (uint32_t d = lid; d < hd; d += kWg) {
                    const float wv = add_one ? (1.0f + nw[d]) : nw[d];
                    base_ptr[d] = base_ptr[d] * inv * wv;
                }
                sycl::group_barrier(item.get_group());
            }

            const float pos = static_cast<float>(pos_off + tok);
            for (uint32_t pair = lid; pair < half; pair += kWg) {
                const float freq = sycl::pow(theta, -2.0f * static_cast<float>(pair) / static_cast<float>(hd));
                const float angle = pos * freq;
                const float cs = sycl::cos(angle);
                const float sn = sycl::sin(angle);
                const uint32_t i0 = neox ? pair : (2u * pair);
                const uint32_t i1 = neox ? (pair + half) : (2u * pair + 1u);
                const float x0 = base_ptr[i0];
                const float x1 = base_ptr[i1];
                base_ptr[i0] = x0 * cs - x1 * sn;
                base_ptr[i1] = x0 * sn + x1 * cs;
            }
        });
        return Status::ok();
    }

    Status op_kv_store(Stream&, const Buffer& k_src, const Buffer& v_src,
                       Buffer& k_dst, Buffer& v_dst, const KvStoreParams& p) override {
        if (p.seq_q == 0 || p.n_kv_heads == 0 || p.head_dim == 0) return Status::ok();
        const auto* ks = static_cast<const float*>(k_src.native_handle());
        const auto* vs = static_cast<const float*>(v_src.native_handle());
        auto* kd = static_cast<uint32_t*>(k_dst.native_handle());
        auto* vd = static_cast<uint32_t*>(v_dst.native_handle());
        const uint32_t seq_q = p.seq_q;
        const uint32_t n_kvh = p.n_kv_heads;
        const uint32_t hd = p.head_dim;
        const uint32_t dst_off = p.dst_pos_offset;
        const uint32_t kv_dt = static_cast<uint32_t>(p.kv_dtype);
        const uint32_t stride_w = kv_stride_words_xpu(kv_dt, hd);
        const uint32_t total_heads = seq_q * n_kvh;

        q_.parallel_for(sycl::range<2>(total_heads, 2), [=](sycl::id<2> id) {
            const uint32_t gh = static_cast<uint32_t>(id[0]);
            const uint32_t is_v = static_cast<uint32_t>(id[1]);
            const uint32_t t = gh / n_kvh;
            const uint32_t h = gh % n_kvh;
            const float* src = (is_v ? vs : ks) + static_cast<std::size_t>(gh) * hd;
            uint32_t* dst = (is_v ? vd : kd) + (static_cast<std::size_t>(dst_off + t) * n_kvh + h) * stride_w;

            if (kv_dt == 0u) {
                for (uint32_t d = 0; d < hd; ++d) {
                    uint32_t u = 0;
                    std::memcpy(&u, &src[d], sizeof(u));
                    dst[d] = u;
                }
                return;
            }
            if (kv_dt == 1u) {
                const uint32_t nw = (hd + 1u) >> 1;
                for (uint32_t w = 0; w < nw; ++w) {
                    const uint32_t d0 = w << 1;
                    const uint16_t h0 = f32_to_f16_bits(src[d0]);
                    const uint16_t h1 = (d0 + 1u < hd) ? f32_to_f16_bits(src[d0 + 1u]) : 0u;
                    dst[w] = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
                }
                return;
            }

            float buf[512];
            const uint32_t cap = hd < 512u ? hd : 512u;
            for (uint32_t d = 0; d < cap; ++d) buf[d] = src[d];
            if (kv_dt == 3u || kv_dt == 4u) {
                fwht_rotate_xpu(buf, cap);
            }

            float amax = 0.0f;
            for (uint32_t d = 0; d < cap; ++d) amax = sycl::fmax(amax, sycl::fabs(buf[d]));

            if (kv_dt == 2u) {
                const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
                const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                uint32_t sc_u = 0;
                std::memcpy(&sc_u, &scale, sizeof(sc_u));
                dst[0] = sc_u;
                const uint32_t nw = (cap + 3u) >> 2;
                for (uint32_t w = 0; w < nw; ++w) {
                    uint32_t pk = 0;
                    for (uint32_t k = 0; k < 4u; ++k) {
                        const uint32_t d = (w << 2) + k;
                        int32_t qv = 0;
                        if (d < cap) {
                            qv = static_cast<int32_t>(sycl::round(buf[d] * inv));
                            if (qv < -127) qv = -127;
                            if (qv > 127) qv = 127;
                        }
                        pk |= (static_cast<uint32_t>(qv) & 0xFFu) << (k * 8u);
                    }
                    dst[1u + w] = pk;
                }
                return;
            }

            if (kv_dt == 5u) {
                const float head_scale = (amax > 0.0f) ? (amax / (6.0f * 448.0f)) : 0.0f;
                uint32_t sc_u = 0u;
                std::memcpy(&sc_u, &head_scale, sizeof(sc_u));
                dst[0] = sc_u;
                const uint32_t n_blks = (cap + 15u) >> 4u;
                const uint32_t sc_w   = (n_blks + 3u) >> 2u;
                const uint32_t dat_w  = (cap + 7u) >> 3u;
                const float inv_head_6 = (head_scale > 0.0f) ? (1.0f / (6.0f * head_scale)) : 0.0f;
                uint8_t fp8_s[32];
                for (uint32_t b = 0u; b < n_blks; ++b) {
                    const uint32_t d0 = b << 4u;
                    const uint32_t d1 = (d0 + 16u < cap) ? (d0 + 16u) : cap;
                    float bam = 0.0f;
                    for (uint32_t d = d0; d < d1; ++d) bam = sycl::fmax(bam, sycl::fabs(buf[d]));
                    fp8_s[b] = static_cast<uint8_t>(head_scale > 0.0f ? xpu_f32_to_fp8_e4m3_pos(bam * inv_head_6) : 0u);
                }
                for (uint32_t w = 0u; w < sc_w; ++w) {
                    uint32_t pk = 0u;
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const uint32_t b = (w << 2u) + k;
                        if (b < n_blks) pk |= static_cast<uint32_t>(fp8_s[b]) << (k * 8u);
                    }
                    dst[1u + w] = pk;
                }
                for (uint32_t w = 0u; w < dat_w; ++w) {
                    const uint32_t d_base = w << 3u;
                    const uint32_t b = d_base >> 4u;
                    const float eff_s = (b < n_blks) ? (head_scale * xpu_fp8_e4m3_pos_to_f32(fp8_s[b])) : 0.0f;
                    const float inv_s = (eff_s > 0.0f) ? (1.0f / eff_s) : 0.0f;
                    uint32_t pk = 0u;
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint32_t d = d_base + j;
                        const uint32_t nib = (d < cap) ? xpu_f32_to_fp4_e2m1(buf[d] * inv_s) : 0u;
                        pk |= (nib & 0x0Fu) << (j * 4u);
                    }
                    dst[1u + sc_w + w] = pk;
                }
                return;
            }

            if (kv_dt == 6u) {
                const float scale = (amax > 0.0f) ? (amax / 448.0f) : 0.0f;
                const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                uint32_t sc_u = 0u;
                std::memcpy(&sc_u, &scale, sizeof(sc_u));
                dst[0] = sc_u;
                const uint32_t nw = (cap + 3u) >> 2u;
                for (uint32_t w = 0u; w < nw; ++w) {
                    uint32_t pk = 0u;
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const uint32_t d = (w << 2u) + k;
                        if (d < cap) pk |= xpu_f32_to_fp8_e4m3_signed(buf[d] * inv) << (k * 8u);
                    }
                    dst[1u + w] = pk;
                }
                return;
            }

            if (kv_dt == 7u || kv_dt == 8u) {
                const uint32_t n_blks = (cap + 31u) >> 5u;
                const uint32_t sc_w   = (n_blks + 3u) >> 2u;
                const float fmt_max   = (kv_dt == 7u) ? 448.0f : 6.0f;
                uint8_t ue_s[16];
                for (uint32_t b = 0u; b < n_blks; ++b) {
                    const uint32_t d0 = b << 5u;
                    const uint32_t d1 = (d0 + 32u < cap) ? (d0 + 32u) : cap;
                    float bam = 0.0f;
                    for (uint32_t d = d0; d < d1; ++d) bam = sycl::fmax(bam, sycl::fabs(buf[d]));
                    ue_s[b] = static_cast<uint8_t>(xpu_ue8m0_from_amax(bam, fmt_max));
                }
                for (uint32_t w = 0u; w < sc_w; ++w) {
                    uint32_t pk = 0u;
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const uint32_t b = (w << 2u) + k;
                        if (b < n_blks) pk |= static_cast<uint32_t>(ue_s[b]) << (k * 8u);
                    }
                    dst[w] = pk;
                }
                if (kv_dt == 7u) {
                    const uint32_t nw = (cap + 3u) >> 2u;
                    for (uint32_t w = 0u; w < nw; ++w) {
                        const uint32_t d_base = w << 2u;
                        const uint32_t b = d_base >> 5u;
                        const float inv_s = (b < n_blks) ? xpu_ue8m0_inv_f32(ue_s[b]) : 0.0f;
                        uint32_t pk = 0u;
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            const uint32_t d = d_base + k;
                            if (d < cap) pk |= xpu_f32_to_fp8_e4m3_signed(buf[d] * inv_s) << (k * 8u);
                        }
                        dst[sc_w + w] = pk;
                    }
                } else {
                    const uint32_t dat_w = (cap + 7u) >> 3u;
                    for (uint32_t w = 0u; w < dat_w; ++w) {
                        const uint32_t d_base = w << 3u;
                        const uint32_t b = d_base >> 5u;
                        const float inv_s = (b < n_blks) ? xpu_ue8m0_inv_f32(ue_s[b]) : 0.0f;
                        uint32_t pk = 0u;
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            const uint32_t d = d_base + j;
                            const uint32_t nib = (d < cap) ? xpu_f32_to_fp4_e2m1(buf[d] * inv_s) : 0u;
                            pk |= (nib & 0x0Fu) << (j * 4u);
                        }
                        dst[sc_w + w] = pk;
                    }
                }
                return;
            }

            // I4R (kv_dt == 3) or I6R (kv_dt == 4) — exact 16-candidate MSE-optimal scale search
            const bool is_6bit = (kv_dt == 4u);
            const float q_min = is_6bit ? -32.0f : -8.0f;
            const float q_max = is_6bit ?  31.0f :  7.0f;
            const float s_max = is_6bit ? 2048.0f : 8192.0f;
            const int bias = is_6bit ? 32 : 8;

            float best_scale = 0.0f;
            float best_err = 3.402823466e+38f;
            for (int c = 0; c < 16; ++c) {
                const float mult = is_6bit ? (static_cast<float>(128 - c) / 4032.0f)
                                           : (static_cast<float>(32 - c) / 240.0f);
                const float cand = sycl::fmin(amax * mult, s_max);
                const float inv_c = (cand > 0.0f) ? (1.0f / cand) : 0.0f;
                float err = 0.0f;
                for (uint32_t d = 0; d < cap; ++d) {
                    float diff = -buf[d];
                    if (cand > 0.0f) {
                        const float q = sycl::clamp(sycl::floor(buf[d] * inv_c), q_min, q_max);
                        diff = (q + 0.5f) * cand - buf[d];
                    }
                    err += diff * diff;
                }
                if (c == 0 || err < best_err) { best_err = err; best_scale = cand; }
            }
            const float inv = (best_scale > 0.0f) ? (1.0f / best_scale) : 0.0f;
            uint32_t sc_u = 0;
            std::memcpy(&sc_u, &best_scale, sizeof(sc_u));
            dst[0] = sc_u;
            const uint32_t lo_w = (cap + 7u) >> 3;
            for (uint32_t w = 0; w < lo_w; ++w) {
                uint32_t pk = 0;
                for (uint32_t k = 0; k < 8u; ++k) {
                    const uint32_t d = (w << 3) + k;
                    uint32_t u = 0u;
                    if (d < cap && best_scale > 0.0f) {
                        const int q = static_cast<int>(sycl::clamp(sycl::floor(buf[d] * inv), q_min, q_max));
                        u = static_cast<uint32_t>(q + bias);
                    } else if (d < cap) {
                        u = static_cast<uint32_t>(bias);
                    }
                    pk |= (u & 0x0Fu) << (k * 4u);
                }
                dst[1u + w] = pk;
            }
            if (is_6bit) {
                const uint32_t hi_w = (cap + 15u) >> 4;
                for (uint32_t w = 0; w < hi_w; ++w) {
                    uint32_t pk = 0;
                    for (uint32_t k = 0; k < 16u; ++k) {
                        const uint32_t d = (w << 4) + k;
                        uint32_t u = 0u;
                        if (d < cap && best_scale > 0.0f) {
                            const int q = static_cast<int>(sycl::clamp(sycl::floor(buf[d] * inv), q_min, q_max));
                            u = static_cast<uint32_t>(q + bias);
                        } else if (d < cap) {
                            u = static_cast<uint32_t>(bias);
                        }
                        pk |= ((u >> 4) & 0x03u) << (k * 2u);
                    }
                    dst[1u + lo_w + w] = pk;
                }
            }
        });
        return Status::ok();
    }

    template <int T>
    void launch_ggml_gemm_xpu(const float* ap, const uint8_t* bp, float* cp,
                              uint32_t M, uint32_t N, uint32_t K, std::size_t rb,
                              float alpha, float beta) {
        constexpr std::size_t kWg = 16;
        constexpr uint32_t kRowsPass = 4;
        const uint32_t n_units = K >> 5;
        const uint32_t m_passes = (M + kRowsPass - 1u) / kRowsPass;
        q_.parallel_for(sycl::nd_range<2>({m_passes, static_cast<std::size_t>(N) * kWg}, {1, kWg}),
                        [=](sycl::nd_item<2> item) {
            const uint32_t m0 = static_cast<uint32_t>(item.get_group(0)) * kRowsPass;
            const uint32_t col = static_cast<uint32_t>(item.get_group(1));
            const uint32_t lid = static_cast<uint32_t>(item.get_local_id(1));
            const uint32_t mp = (M - m0 < kRowsPass) ? (M - m0) : kRowsPass;
            const uint8_t* w_row = bp + static_cast<std::size_t>(col) * rb;

            float acc[kRowsPass] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t u = lid; u < n_units; u += kWg) {
                float wv[32];
                rad_ggml_decode32<T>(w_row, static_cast<int>(u), wv);
                for (uint32_t r = 0; r < mp; ++r) {
                    const float* ar = ap + static_cast<std::size_t>(m0 + r) * K + static_cast<std::size_t>(u) * 32u;
                    float s = 0.0f;
                    for (uint32_t j = 0; j < 32u; ++j) s += wv[j] * ar[j];
                    acc[r] += s;
                }
            }

            auto grp = item.get_group();
            for (uint32_t r = 0; r < mp; ++r) {
                const float tot = sycl::reduce_over_group(grp, acc[r], sycl::plus<float>{});
                if (lid == 0) {
                    const std::size_t oi = static_cast<std::size_t>(m0 + r) * N + col;
                    cp[oi] = (beta == 0.0f) ? (alpha * tot) : (alpha * tot + beta * cp[oi]);
                }
            }
        });
    }

    Status op_gemm(Stream&, const Buffer& a, const Buffer& b, Buffer& c, const GemmParams& p) override {
        if (p.M == 0 || p.N == 0 || p.K == 0) return Status::ok();
        const auto* ap = static_cast<const float*>(a.native_handle());
        const auto* bp = static_cast<const uint8_t*>(b.native_handle());
        auto* cp = static_cast<float*>(c.native_handle());
        const uint32_t M = p.M, N = p.N, K = p.K;
        const float alpha = p.alpha, beta = p.beta;

        const int rad_ty = dtype_to_rad_ggml(p.b_dtype);
        if (rad_ty >= 0) {
            const std::size_t rb = dtype_nbytes(p.b_dtype, K);
            switch (rad_ty) {
                case RAD_GG_Q4_0:    launch_ggml_gemm_xpu<RAD_GG_Q4_0>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_Q4_1:    launch_ggml_gemm_xpu<RAD_GG_Q4_1>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_Q5_0:    launch_ggml_gemm_xpu<RAD_GG_Q5_0>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_Q5_1:    launch_ggml_gemm_xpu<RAD_GG_Q5_1>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_Q8_0:    launch_ggml_gemm_xpu<RAD_GG_Q8_0>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_IQ4_NL:  launch_ggml_gemm_xpu<RAD_GG_IQ4_NL>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_Q2_K:    launch_ggml_gemm_xpu<RAD_GG_Q2_K>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_Q3_K:    launch_ggml_gemm_xpu<RAD_GG_Q3_K>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_Q4_K:    launch_ggml_gemm_xpu<RAD_GG_Q4_K>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_Q5_K:    launch_ggml_gemm_xpu<RAD_GG_Q5_K>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_Q6_K:    launch_ggml_gemm_xpu<RAD_GG_Q6_K>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_IQ4_XS:  launch_ggml_gemm_xpu<RAD_GG_IQ4_XS>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_IQ2_XXS: launch_ggml_gemm_xpu<RAD_GG_IQ2_XXS>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_IQ2_XS:  launch_ggml_gemm_xpu<RAD_GG_IQ2_XS>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_IQ2_S:   launch_ggml_gemm_xpu<RAD_GG_IQ2_S>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_IQ3_XXS: launch_ggml_gemm_xpu<RAD_GG_IQ3_XXS>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_IQ3_S:   launch_ggml_gemm_xpu<RAD_GG_IQ3_S>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_IQ1_S:   launch_ggml_gemm_xpu<RAD_GG_IQ1_S>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_IQ1_M:   launch_ggml_gemm_xpu<RAD_GG_IQ1_M>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                default: break;
            }
        }

        const bool tb = p.trans_b;
        const DType dt = p.b_dtype;
        constexpr std::size_t kWg = 16;
        constexpr uint32_t kRowsPass = 4;
        const uint32_t m_passes = (M + kRowsPass - 1u) / kRowsPass;
        q_.parallel_for(sycl::nd_range<2>({m_passes, static_cast<std::size_t>(N) * kWg}, {1, kWg}),
                        [=](sycl::nd_item<2> item) {
            const uint32_t m0 = static_cast<uint32_t>(item.get_group(0)) * kRowsPass;
            const uint32_t col = static_cast<uint32_t>(item.get_group(1));
            const uint32_t lid = static_cast<uint32_t>(item.get_local_id(1));
            const uint32_t mp = (M - m0 < kRowsPass) ? (M - m0) : kRowsPass;
            float acc[kRowsPass] = {0.0f, 0.0f, 0.0f, 0.0f};

            if (dt == DType::F32) {
                const auto* bf = reinterpret_cast<const float*>(bp);
                for (uint32_t k = lid; k < K; k += kWg) {
                    const float bv = tb ? bf[static_cast<std::size_t>(col) * K + k]
                                        : bf[static_cast<std::size_t>(k) * N + col];
                    for (uint32_t r = 0; r < mp; ++r) acc[r] += ap[static_cast<std::size_t>(m0 + r) * K + k] * bv;
                }
            } else if (dt == DType::F16) {
                const auto* bh = reinterpret_cast<const uint16_t*>(bp) + static_cast<std::size_t>(col) * K;
                for (uint32_t k = lid; k < K; k += kWg) {
                    const float bv = f16_bits_to_f32(bh[k]);
                    for (uint32_t r = 0; r < mp; ++r) acc[r] += ap[static_cast<std::size_t>(m0 + r) * K + k] * bv;
                }
            } else if (dt == DType::BF16) {
                const auto* bh = reinterpret_cast<const uint16_t*>(bp) + static_cast<std::size_t>(col) * K;
                for (uint32_t k = lid; k < K; k += kWg) {
                    const float bv = bf16_bits_to_f32(bh[k]);
                    for (uint32_t r = 0; r < mp; ++r) acc[r] += ap[static_cast<std::size_t>(m0 + r) * K + k] * bv;
                }
            } else if (dt == DType::FP8_E4M3) {
                const uint8_t* br = bp + static_cast<std::size_t>(col) * K;
                for (uint32_t k = lid; k < K; k += kWg) {
                    const float bv = fp8_e4m3_to_f32(br[k]);
                    for (uint32_t r = 0; r < mp; ++r) acc[r] += ap[static_cast<std::size_t>(m0 + r) * K + k] * bv;
                }
            } else if (dt == DType::I8) {
                const int8_t* br = reinterpret_cast<const int8_t*>(bp) + static_cast<std::size_t>(col) * K;
                for (uint32_t k = lid; k < K; k += kWg) {
                    const float bv = static_cast<float>(br[k]);
                    for (uint32_t r = 0; r < mp; ++r) acc[r] += ap[static_cast<std::size_t>(m0 + r) * K + k] * bv;
                }
            } else if (dt == DType::MXFP8) {
                const uint32_t nb = K >> 5;
                const uint8_t* br = bp + static_cast<std::size_t>(col) * (K + nb);
                const uint8_t* sc_row = br + K;
                for (uint32_t blk = lid; blk < nb; blk += kWg) {
                    const uint8_t e = sc_row[blk];
                    float sc = 0.0f;
                    if (e != 0xFFu) {
                        const uint32_t ebits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
                        std::memcpy(&sc, &ebits, sizeof(sc));
                    }
                    float s[kRowsPass] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (uint32_t j = 0; j < 32u; ++j) {
                        const uint32_t kk = (blk << 5) + j;
                        const float fv = fp8_e4m3_to_f32(br[kk]);
                        for (uint32_t r = 0; r < mp; ++r) s[r] += ap[static_cast<std::size_t>(m0 + r) * K + kk] * fv;
                    }
                    for (uint32_t r = 0; r < mp; ++r) acc[r] += s[r] * sc;
                }
            } else if (dt == DType::NVFP4) {
                const uint32_t nb64 = K >> 6;
                const auto* bw = reinterpret_cast<const uint32_t*>(bp) + static_cast<std::size_t>(col) * nb64 * 10u;
                for (uint32_t blk = lid; blk < nb64; blk += kWg) {
                    const uint32_t* pblk = bw + blk * 10u;
                    float d_blk = 0.0f;
                    std::memcpy(&d_blk, &pblk[0], sizeof(d_blk));
                    const uint32_t sp = pblk[1];
                    float bsum[kRowsPass] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (uint32_t sb = 0; sb < 4u; ++sb) {
                        const float sc = fp8_e4m3_to_f32(static_cast<uint8_t>((sp >> (sb * 8u)) & 0x7Fu));
                        const uint32_t kb = (blk << 6) + (sb << 4);
                        float s[kRowsPass] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (uint32_t g = 0; g < 2u; ++g) {
                            const uint32_t w = pblk[2u + (sb << 1) + g];
                            for (uint32_t j = 0; j < 8u; ++j) {
                                const float qv = fp4_e2m1_to_f32((w >> (j * 4u)) & 0x0Fu);
                                const uint32_t kk = kb + (g << 3) + j;
                                for (uint32_t r = 0; r < mp; ++r) s[r] += ap[static_cast<std::size_t>(m0 + r) * K + kk] * qv;
                            }
                        }
                        for (uint32_t r = 0; r < mp; ++r) bsum[r] += s[r] * sc;
                    }
                    for (uint32_t r = 0; r < mp; ++r) acc[r] += bsum[r] * d_blk;
                }
            } else if (dt == DType::NVFP4_SPLIT) {
                const uint32_t nb16 = K >> 4;
                const uint32_t nib_cols = K >> 1;
                const uint8_t* br = bp + static_cast<std::size_t>(col) * (nib_cols + nb16);
                const uint8_t* sc_row = br + nib_cols;
                for (uint32_t blk = lid; blk < nb16; blk += kWg) {
                    const float sc = fp8_e4m3_to_f32(sc_row[blk] & 0x7Fu);
                    float s[kRowsPass] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (uint32_t j = 0; j < 8u; ++j) {
                        const uint8_t pk = br[(blk << 3) + j];
                        const float q0 = fp4_e2m1_to_f32(pk & 0x0Fu);
                        const float q1 = fp4_e2m1_to_f32(pk >> 4);
                        const uint32_t k0 = (blk << 4) + (j << 1);
                        for (uint32_t r = 0; r < mp; ++r) {
                            const float* ar = ap + static_cast<std::size_t>(m0 + r) * K;
                            s[r] += ar[k0] * q0 + ar[k0 + 1u] * q1;
                        }
                    }
                    for (uint32_t r = 0; r < mp; ++r) acc[r] += s[r] * sc;
                }
            } else if (dt == DType::MXFP4) {
                const uint32_t nb = K >> 5;
                const uint8_t* br = bp + static_cast<std::size_t>(col) * nb * 17u;
                for (uint32_t blk = lid; blk < nb; blk += kWg) {
                    const uint8_t* pblk = br + blk * 17u;
                    const uint8_t e = pblk[0];
                    float sc = 0.0f;
                    if (e != 0xFFu) {
                        const uint32_t ebits = (e < 2u) ? (0x00400000u << e) : (static_cast<uint32_t>(e) << 23);
                        std::memcpy(&sc, &ebits, sizeof(sc));
                    }
                    float s[kRowsPass] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (uint32_t j = 0; j < 16u; ++j) {
                        const uint8_t pk = pblk[1u + j];
                        const float q0 = fp4_e2m1_to_f32(pk & 0x0Fu);
                        const float q1 = fp4_e2m1_to_f32(pk >> 4);
                        const uint32_t k0 = (blk << 5) + j;
                        const uint32_t k1 = k0 + 16u;
                        for (uint32_t r = 0; r < mp; ++r) {
                            const float* ar = ap + static_cast<std::size_t>(m0 + r) * K;
                            s[r] += ar[k0] * q0 + ar[k1] * q1;
                        }
                    }
                    for (uint32_t r = 0; r < mp; ++r) acc[r] += s[r] * sc;
                }
            }

            auto grp = item.get_group();
            for (uint32_t r = 0; r < mp; ++r) {
                const float tot = sycl::reduce_over_group(grp, acc[r], sycl::plus<float>{});
                if (lid == 0) {
                    const std::size_t oi = static_cast<std::size_t>(m0 + r) * N + col;
                    cp[oi] = (beta == 0.0f) ? (alpha * tot) : (alpha * tot + beta * cp[oi]);
                }
            }
        });
        return Status::ok();
    }

    template <int T>
    void launch_ggml_emb_xpu(const uint8_t* tp, const int32_t* ids, float* op,
                             uint32_t tokens, uint32_t hidden_dim, uint32_t vocab_size,
                             std::size_t rb, float scale) {
        const uint32_t units_per_tok = hidden_dim >> 5;
        q_.parallel_for(sycl::range<1>(static_cast<std::size_t>(tokens) * units_per_tok), [=](sycl::id<1> uid) {
            const uint32_t idx = static_cast<uint32_t>(uid);
            const uint32_t t = idx / units_per_tok;
            const uint32_t u = idx % units_per_tok;
            const int32_t tid = ids[t];
            float* dst = op + static_cast<std::size_t>(t) * hidden_dim + (u << 5);
            if (tid < 0 || static_cast<uint32_t>(tid) >= vocab_size) {
                for (uint32_t j = 0; j < 32u; ++j) dst[j] = 0.0f;
                return;
            }
            float tmp[32];
            rad_ggml_decode32<T>(tp + static_cast<std::size_t>(tid) * rb, static_cast<int>(u), tmp);
            for (uint32_t j = 0; j < 32u; ++j) dst[j] = tmp[j] * scale;
        });
    }

    Status op_embedding(Stream&, const Buffer& table, const Buffer& token_ids,
                        Buffer& out, const EmbeddingParams& p) override {
        const uint32_t total = p.tokens * p.hidden_dim;
        if (total == 0) return Status::ok();
        const auto* tp = static_cast<const uint8_t*>(table.native_handle());
        const auto* ids = static_cast<const int32_t*>(token_ids.native_handle());
        auto* op = static_cast<float*>(out.native_handle());

        const int rad_ty = dtype_to_rad_ggml(p.weight_dtype);
        if (rad_ty >= 0) {
            const std::size_t rb = dtype_nbytes(p.weight_dtype, p.hidden_dim);
            switch (rad_ty) {
                case RAD_GG_Q4_0:    launch_ggml_emb_xpu<RAD_GG_Q4_0>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_Q4_1:    launch_ggml_emb_xpu<RAD_GG_Q4_1>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_Q5_0:    launch_ggml_emb_xpu<RAD_GG_Q5_0>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_Q5_1:    launch_ggml_emb_xpu<RAD_GG_Q5_1>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_Q8_0:    launch_ggml_emb_xpu<RAD_GG_Q8_0>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_IQ4_NL:  launch_ggml_emb_xpu<RAD_GG_IQ4_NL>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_Q2_K:    launch_ggml_emb_xpu<RAD_GG_Q2_K>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_Q3_K:    launch_ggml_emb_xpu<RAD_GG_Q3_K>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_Q4_K:    launch_ggml_emb_xpu<RAD_GG_Q4_K>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_Q5_K:    launch_ggml_emb_xpu<RAD_GG_Q5_K>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_Q6_K:    launch_ggml_emb_xpu<RAD_GG_Q6_K>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_IQ4_XS:  launch_ggml_emb_xpu<RAD_GG_IQ4_XS>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_IQ2_XXS: launch_ggml_emb_xpu<RAD_GG_IQ2_XXS>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_IQ2_XS:  launch_ggml_emb_xpu<RAD_GG_IQ2_XS>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_IQ2_S:   launch_ggml_emb_xpu<RAD_GG_IQ2_S>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_IQ3_XXS: launch_ggml_emb_xpu<RAD_GG_IQ3_XXS>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_IQ3_S:   launch_ggml_emb_xpu<RAD_GG_IQ3_S>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_IQ1_S:   launch_ggml_emb_xpu<RAD_GG_IQ1_S>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_IQ1_M:   launch_ggml_emb_xpu<RAD_GG_IQ1_M>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                default: break;
            }
        }

        q_.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx_id) {
            const uint32_t idx = static_cast<uint32_t>(idx_id);
            const uint32_t t = idx / p.hidden_dim;
            const uint32_t d = idx % p.hidden_dim;
            const int32_t tid = ids[t];
            if (tid < 0 || static_cast<uint32_t>(tid) >= p.vocab_size) { op[idx] = 0.0f; return; }
            const uint32_t ut = static_cast<uint32_t>(tid);
            float val = 0.0f;
            if (p.weight_dtype == DType::F32) {
                val = reinterpret_cast<const float*>(tp)[static_cast<std::size_t>(ut) * p.hidden_dim + d];
            } else if (p.weight_dtype == DType::F16) {
                val = f16_bits_to_f32(reinterpret_cast<const uint16_t*>(tp)[static_cast<std::size_t>(ut) * p.hidden_dim + d]);
            } else if (p.weight_dtype == DType::BF16) {
                val = bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(tp)[static_cast<std::size_t>(ut) * p.hidden_dim + d]);
            } else if (p.weight_dtype == DType::FP8_E4M3) {
                val = fp8_e4m3_to_f32(tp[static_cast<std::size_t>(ut) * p.hidden_dim + d]);
            } else if (p.weight_dtype == DType::I8) {
                val = static_cast<float>(reinterpret_cast<const int8_t*>(tp)[static_cast<std::size_t>(ut) * p.hidden_dim + d]);
            } else if (p.weight_dtype == DType::MXFP8) {
                const uint32_t nb = p.hidden_dim >> 5;
                const uint8_t* rp = tp + static_cast<std::size_t>(ut) * (p.hidden_dim + nb);
                const uint8_t e = rp[p.hidden_dim + (d >> 5)];
                float sc = 0.0f;
                if (e != 0xFFu) {
                    const uint32_t ebits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
                    std::memcpy(&sc, &ebits, sizeof(sc));
                }
                val = fp8_e4m3_to_f32(rp[d]) * sc;
            } else if (p.weight_dtype == DType::NVFP4) {
                const uint32_t nb64 = p.hidden_dim >> 6;
                const auto* bw = reinterpret_cast<const uint32_t*>(tp) + (static_cast<std::size_t>(ut) * nb64 + (d >> 6)) * 10u;
                float d_blk = 0.0f;
                std::memcpy(&d_blk, &bw[0], sizeof(d_blk));
                const uint32_t j = d & 63u;
                const uint32_t sb = j >> 4;
                const float sc = d_blk * fp8_e4m3_to_f32(static_cast<uint8_t>((bw[1] >> (sb * 8u)) & 0x7Fu));
                const uint32_t w = bw[2u + (j >> 3)];
                val = fp4_e2m1_to_f32((w >> ((j & 7u) * 4u)) & 0x0Fu) * sc;
            } else if (p.weight_dtype == DType::NVFP4_SPLIT) {
                const uint32_t nib_cols = p.hidden_dim >> 1;
                const uint32_t nb16 = p.hidden_dim >> 4;
                const uint8_t* rp = tp + static_cast<std::size_t>(ut) * (nib_cols + nb16);
                const uint8_t pk = rp[d >> 1];
                const float sc = fp8_e4m3_to_f32(rp[nib_cols + (d >> 4)] & 0x7Fu);
                val = fp4_e2m1_to_f32(((d & 1u) == 0u) ? (pk & 0x0Fu) : (pk >> 4)) * sc;
            } else if (p.weight_dtype == DType::MXFP4) {
                const uint32_t nb = p.hidden_dim >> 5;
                const uint8_t* bp = tp + (static_cast<std::size_t>(ut) * nb + (d >> 5)) * 17u;
                const uint8_t e = bp[0];
                float sc = 0.0f;
                if (e != 0xFFu) {
                    const uint32_t ebits = (e < 2u) ? (0x00400000u << e) : (static_cast<uint32_t>(e) << 23);
                    std::memcpy(&sc, &ebits, sizeof(sc));
                }
                const uint32_t j = d & 31u;
                const uint8_t pk = bp[1u + (j & 15u)];
                val = fp4_e2m1_to_f32((j < 16u) ? (pk & 0x0Fu) : (pk >> 4)) * sc;
            }
            op[idx] = val * p.scale;
        });
        return Status::ok();
    }

    Status op_attention(Stream&, const Buffer& q, const Buffer& k, const Buffer& v,
                        Buffer& out, const AttentionParams& p) override {
        if (p.seq_q == 0 || p.seq_kv == 0 || p.n_heads == 0 || p.n_kv_heads == 0 || p.head_dim == 0) {
            return Status::ok();
        }
        const auto* qp = static_cast<const float*>(q.native_handle());
        const auto* kp = static_cast<const uint32_t*>(k.native_handle());
        const auto* vp = static_cast<const uint32_t*>(v.native_handle());
        auto* op = static_cast<float*>(out.native_handle());
        const float scale = (p.scale > 0.0f) ? p.scale : (1.0f / std::sqrt(static_cast<float>(p.head_dim)));
        const uint32_t gqa = p.n_heads / p.n_kv_heads;
        const uint32_t kv_dt = static_cast<uint32_t>(p.kv_dtype);
        const uint32_t stride_w = kv_stride_words_xpu(kv_dt, p.head_dim);
        const bool rotated = (kv_dt == 3u || kv_dt == 4u);

        // Direct zero-FP16/FP32-dequant integer SIMD attention for NVFP4(5)/FP8(6)/MXFP8(7)/MXFP4(8)!
        if (kv_dt >= 5u && kv_dt <= 8u && (p.head_dim & 15u) == 0u && p.head_dim <= 512u) {
            constexpr std::size_t kWg = 16;
            const std::size_t n_heads_tot = static_cast<std::size_t>(p.seq_q) * p.n_heads;
            q_.submit([&](sycl::handler& cgh) {
                cgh.parallel_for(sycl::nd_range<1>(n_heads_tot * kWg, kWg), [=](sycl::nd_item<1> item) {
                    const uint32_t w = static_cast<uint32_t>(item.get_group(0));
                    const uint32_t lid = static_cast<uint32_t>(item.get_local_id(0));
                    const uint32_t tq = w / p.n_heads;
                    const uint32_t h = w % p.n_heads;
                    const uint32_t kvh = h / gqa;
                    const uint32_t hd = p.head_dim;
                    const uint32_t q_base = (tq * p.n_heads + h) * hd;
                    const uint32_t max_kv = p.causal ? sycl::min(p.seq_kv, p.pos_offset + tq + 1u) : p.seq_kv;
                    const uint32_t min_kv = (p.sliding_window > 0u && max_kv > p.sliding_window) ? (max_kv - p.sliding_window) : 0u;
                    const uint32_t n_blks16 = hd >> 4u;
                    const uint32_t sc_w16 = (((hd + 15u) >> 4u) + 3u) >> 2u;
                    const uint32_t sc_w32 = (((hd + 31u) >> 5u) + 3u) >> 2u;
                    auto grp = item.get_group();

                    // Pre-quantize Q per 16-dim block to exact 15-bit signed int16 (lid owns elem lid of each block!)
                    int16_t q_s16[32];
                    float   q_sc[32];
                    float   o_reg[32];
                    for (uint32_t b = 0u; b < n_blks16; ++b) {
                        const float qv = qp[q_base + (b << 4u) + lid];
                        const float am = sycl::reduce_over_group(grp, sycl::fabs(qv), sycl::maximum<float>{});
                        const float d  = am * (1.0f / 32767.0f);
                        const float inv = (am > 0.0f) ? (32767.0f / am) : 0.0f;
                        q_sc[b] = d;
                        int32_t qi = static_cast<int32_t>(sycl::round(qv * inv));
                        if (qi > 32767) qi = 32767;
                        if (qi < -32767) qi = -32767;
                        q_s16[b] = static_cast<int16_t>(qi);
                        o_reg[b] = 0.0f;
                    }

                    auto load_i8_elem = [&](const uint32_t* buf, uint32_t base_w, uint32_t b16, float& b_sc) -> int32_t {
                        const uint32_t d = (b16 << 4u) + lid;
                        if (kv_dt == 5u) {
                            float hsc = 0.0f; const uint32_t hu = buf[base_w]; std::memcpy(&hsc, &hu, 4);
                            const uint32_t fp8 = (buf[base_w + 1u + (b16 >> 2u)] >> ((b16 & 3u) * 8u)) & 0xFFu;
                            b_sc = 0.5f * hsc * xpu_fp8_e4m3_pos_to_f32(fp8);
                            const uint32_t nib = (buf[base_w + 1u + sc_w16 + (d >> 3u)] >> ((d & 7u) * 4u)) & 0x0Fu;
                            return xpu_e2m1_to_i8(nib);
                        } else if (kv_dt == 8u) {
                            const uint32_t b32 = b16 >> 1u;
                            const uint32_t ue = (buf[base_w + (b32 >> 2u)] >> ((b32 & 3u) * 8u)) & 0xFFu;
                            b_sc = 0.5f * xpu_ue8m0_to_f32(ue);
                            const uint32_t nib = (buf[base_w + sc_w32 + (d >> 3u)] >> ((d & 7u) * 4u)) & 0x0Fu;
                            return xpu_e2m1_to_i8(nib);
                        } else {
                            float base_s = 1.0f;
                            uint32_t dat_w = base_w + 1u;
                            if (kv_dt == 6u) {
                                const uint32_t hu = buf[base_w]; std::memcpy(&base_s, &hu, 4);
                            } else {
                                const uint32_t b32 = b16 >> 1u;
                                const uint32_t ue = (buf[base_w + (b32 >> 2u)] >> ((b32 & 3u) * 8u)) & 0xFFu;
                                base_s = xpu_ue8m0_to_f32(ue);
                                dat_w = base_w + sc_w32;
                            }
                            const uint32_t byte_v = (buf[dat_w + (d >> 2u)] >> ((d & 3u) * 8u)) & 0xFFu;
                            const uint32_t e_loc = (byte_v >> 3u) & 0xFu;
                            const uint32_t e_max = sycl::reduce_over_group(grp, e_loc, sycl::maximum<uint32_t>{});
                            const uint32_t e_eff = (e_max > 0u) ? e_max : 1u;
                            b_sc = base_s * xpu_exp_eff_to_scale(e_eff);
                            return xpu_fp8_to_i8(byte_v, e_eff);
                        }
                    };

                    float m_run = -3.402823466e+38f;
                    float l_run = 0.0f;
                    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
                        const uint32_t kv_base_w = (tk * p.n_kv_heads + kvh) * stride_w;
                        float dot = 0.0f;
                        for (uint32_t b = 0u; b < n_blks16; ++b) {
                            float k_sc = 0.0f;
                            const int32_t ki = load_i8_elem(kp, kv_base_w, b, k_sc);
                            const int32_t prod = static_cast<int32_t>(q_s16[b]) * ki;
                            const int32_t bdot = sycl::reduce_over_group(grp, prod, sycl::plus<int32_t>{});
                            dot += static_cast<float>(bdot) * (q_sc[b] * k_sc);
                        }
                        float score = dot * scale;
                        if (p.logit_softcap > 0.0f) score = p.logit_softcap * sycl::tanh(score / p.logit_softcap);
                        const float m_new = sycl::fmax(m_run, score);
                        const float alpha_w = sycl::exp(m_run - m_new);
                        const float pv = sycl::exp(score - m_new);
                        l_run = l_run * alpha_w + pv;
                        for (uint32_t b = 0u; b < n_blks16; ++b) {
                            float v_sc = 0.0f;
                            const int32_t vi = load_i8_elem(vp, kv_base_w, b, v_sc);
                            o_reg[b] = o_reg[b] * alpha_w + (pv * v_sc) * static_cast<float>(vi);
                        }
                        m_run = m_new;
                    }
                    const float inv = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
                    for (uint32_t b = 0u; b < n_blks16; ++b) {
                        op[q_base + (b << 4u) + lid] = o_reg[b] * inv;
                    }
                });
            });
            return Status::ok();
        }

        // Subgroup-cooperative (kWg=16) attention kernel: fits 128-GRF Intel Xe-LP & 256-GRF Alchemist/Battlemage
        // without 4 KB per-thread private register spills, while coalescing K/V loads across 16 SIMD lanes.
        constexpr std::size_t kWg = 16;
        const std::size_t n_heads_tot = static_cast<std::size_t>(p.seq_q) * p.n_heads;
        q_.submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> s_rot(sycl::range<1>(512), cgh);
            cgh.parallel_for(sycl::nd_range<1>(n_heads_tot * kWg, kWg), [=](sycl::nd_item<1> item) {
                const uint32_t w = static_cast<uint32_t>(item.get_group(0));
                const uint32_t lid = static_cast<uint32_t>(item.get_local_id(0));
                const uint32_t tq = w / p.n_heads;
                const uint32_t h = w % p.n_heads;
                const uint32_t kvh = h / gqa;
                const uint32_t hd = p.head_dim;
                const uint32_t cap = hd < 512u ? hd : 512u;
                const uint32_t q_base = (tq * p.n_heads + h) * hd;
                const uint32_t max_kv = p.causal ? sycl::min(p.seq_kv, p.pos_offset + tq + 1u) : p.seq_kv;
                const uint32_t min_kv = (p.sliding_window > 0u && max_kv > p.sliding_window) ? (max_kv - p.sliding_window) : 0u;

                float q_reg[32];
                float o_reg[32];
                const uint32_t steps = (cap + kWg - 1u) / kWg;
                if (rotated) {
                    for (uint32_t d = lid; d < cap; d += kWg) s_rot[d] = qp[q_base + d];
                    sycl::group_barrier(item.get_group());
                    if (lid == 0u) fwht_rotate_xpu(&s_rot[0], cap);
                    sycl::group_barrier(item.get_group());
                    for (uint32_t s = 0; s < steps; ++s) {
                        const uint32_t d = lid + s * kWg;
                        q_reg[s] = (d < cap) ? s_rot[d] : 0.0f;
                        o_reg[s] = 0.0f;
                    }
                } else {
                    for (uint32_t s = 0; s < steps; ++s) {
                        const uint32_t d = lid + s * kWg;
                        q_reg[s] = (d < cap) ? qp[q_base + d] : 0.0f;
                        o_reg[s] = 0.0f;
                    }
                }

                float m_run = -3.402823466e+38f;
                float l_run = 0.0f;
                auto grp = item.get_group();
                for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
                    const uint32_t kv_base_w = (tk * p.n_kv_heads + kvh) * stride_w;
                    float partial = 0.0f;
                    for (uint32_t s = 0; s < steps; ++s) {
                        const uint32_t d = lid + s * kWg;
                        if (d < cap) partial += q_reg[s] * kv_load_elem_xpu(kp, kv_base_w, d, cap, kv_dt);
                    }
                    const float dot = sycl::reduce_over_group(grp, partial, sycl::plus<float>{});
                    float score = dot * scale;
                    if (p.logit_softcap > 0.0f) score = p.logit_softcap * sycl::tanh(score / p.logit_softcap);
                    const float m_new = sycl::fmax(m_run, score);
                    const float alpha_w = sycl::exp(m_run - m_new);
                    const float pv = sycl::exp(score - m_new);
                    l_run = l_run * alpha_w + pv;
                    for (uint32_t s = 0; s < steps; ++s) {
                        const uint32_t d = lid + s * kWg;
                        if (d < cap) o_reg[s] = o_reg[s] * alpha_w + pv * kv_load_elem_xpu(vp, kv_base_w, d, cap, kv_dt);
                    }
                    m_run = m_new;
                }

                const float inv = l_run > 0.0f ? (1.0f / l_run) : 0.0f;
                if (rotated) {
                    for (uint32_t s = 0; s < steps; ++s) {
                        const uint32_t d = lid + s * kWg;
                        if (d < cap) s_rot[d] = o_reg[s] * inv;
                    }
                    sycl::group_barrier(item.get_group());
                    if (lid == 0u) fwht_unrotate_xpu(&s_rot[0], cap);
                    sycl::group_barrier(item.get_group());
                    for (uint32_t d = lid; d < cap; d += kWg) op[q_base + d] = s_rot[d];
                } else {
                    for (uint32_t s = 0; s < steps; ++s) {
                        const uint32_t d = lid + s * kWg;
                        if (d < cap) op[q_base + d] = o_reg[s] * inv;
                    }
                }
            });
        });
        return Status::ok();
    }

    StatusOr<int32_t> op_argmax(Stream&, const Buffer& x, uint32_t count) override {
        if (count == 0u) return Status::invalid_argument("xpu op_argmax count=0");
        const auto* xp = static_cast<const float*>(x.native_handle());
        auto* out_idx = sycl::malloc_shared<int32_t>(1, q_);
        if (!out_idx) return Status::out_of_memory("xpu op_argmax alloc failed");
        constexpr std::size_t kWg = 256;
        q_.submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> s_val(sycl::range<1>(kWg), cgh);
            sycl::local_accessor<int32_t, 1> s_idx(sycl::range<1>(kWg), cgh);
            cgh.parallel_for(sycl::nd_range<1>(kWg, kWg), [=](sycl::nd_item<1> item) {
                const uint32_t lid = static_cast<uint32_t>(item.get_local_id(0));
                float bv = -3.402823466e+38f;
                int32_t bi = 0;
                for (uint32_t i = lid; i < count; i += kWg) {
                    const float v = xp[i];
                    if (v > bv || (v == bv && static_cast<int32_t>(i) < bi)) { bv = v; bi = static_cast<int32_t>(i); }
                }
                s_val[lid] = bv;
                s_idx[lid] = bi;
                sycl::group_barrier(item.get_group());
                for (uint32_t s = kWg >> 1u; s > 0u; s >>= 1u) {
                    if (lid < s) {
                        const float ov = s_val[lid + s];
                        const int32_t oi = s_idx[lid + s];
                        if (ov > s_val[lid] || (ov == s_val[lid] && oi < s_idx[lid])) {
                            s_val[lid] = ov; s_idx[lid] = oi;
                        }
                    }
                    sycl::group_barrier(item.get_group());
                }
                if (lid == 0u) *out_idx = s_idx[0];
            });
        }).wait();
        const int32_t res = *out_idx;
        sycl::free(out_idx, q_);
        return res;
    }

private:
    sycl::device sdev_;
    sycl::queue q_;
    std::size_t max_wg_size_ = 256;
    std::size_t local_mem_bytes_ = 65536;
    bool has_fp16_ = true;
    DeviceInfo info_{};
    XpuStream stream_;
};

Device& XpuBuffer::device() const noexcept { return dev_; }
Device& XpuStream::device() const noexcept { return dev_; }

class XpuBackend final : public Backend {
public:
    std::string name() const override { return "xpu"; }
    std::string version() const override { return SI_VERSION_STRING; }

    Status initialize() override {
        uint32_t idx = 0;
        for (const auto& plat : sycl::platform::get_platforms()) {
            for (const auto& dev : plat.get_devices()) {
                if (!dev.is_gpu()) continue;
                const std::string vendor = dev.get_info<sycl::info::device::vendor>();
                if (vendor.find("Intel") == std::string::npos) continue;
                devices_.push_back(std::make_unique<XpuDevice>(dev, idx++));
            }
        }
        if (devices_.empty()) return Status::not_found("No Intel XPU/SYCL GPU devices found");
        return Status::ok();
    }

    std::vector<Device*> devices() override {
        std::vector<Device*> out;
        out.reserve(devices_.size());
        for (auto& d : devices_) out.push_back(d.get());
        return out;
    }

private:
    std::vector<std::unique_ptr<XpuDevice>> devices_;
};

} // namespace

} // namespace si::xpu

extern "C" {

si::Backend* si_create_backend(uint32_t* out_abi_version) {
    if (out_abi_version) *out_abi_version = SI_HAL_ABI_VERSION;
    return new si::xpu::XpuBackend();
}

void si_destroy_backend(si::Backend* backend) {
    delete backend;
}

} // extern "C"
