#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "smoothinfer/hal.h"

namespace si::xpu {

namespace {

inline float f16_bits_to_f32(uint16_t h) noexcept {
    sycl::half hv;
    std::memcpy(&hv, &h, sizeof(hv));
    return static_cast<float>(hv);
}

inline float bf16_bits_to_f32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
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
                                sdev.get_info<sycl::info::device::host_unified_memory>();

        info_.id = "xpu:" + std::to_string(index);
        info_.backend_name = "xpu";
        info_.name = dname;
        info_.vendor = "Intel";
        info_.arch = is_unified ? "xpu_igpu" : "xpu_dgpu";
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
                                 QuantBit::Q8_0 | QuantBit::Q4_0;
        info_.extra_info = "sycl_driver=" + sdev.get_info<sycl::info::device::driver_version>();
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

    Status op_rmsnorm(Stream&, const Buffer& x, const Buffer& w, Buffer& y, const RmsNormParams& p) override {
        if (p.rows == 0 || p.cols == 0) return Status::ok();
        const auto* xp = static_cast<const float*>(x.native_handle());
        const auto* wp = static_cast<const float*>(w.native_handle());
        auto* yp = static_cast<float*>(y.native_handle());
        const uint32_t cols = p.cols;
        const float eps = p.eps;
        const bool add_one = p.add_one;
        q_.parallel_for(sycl::range<1>(p.rows), [=](sycl::id<1> r) {
            const std::size_t base = static_cast<std::size_t>(r) * cols;
            float ss = 0.0f;
            for (uint32_t c = 0; c < cols; ++c) ss += xp[base + c] * xp[base + c];
            const float inv = sycl::rsqrt(ss / static_cast<float>(cols) + eps);
            for (uint32_t c = 0; c < cols; ++c) {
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
        q_.parallel_for(sycl::range<1>(p.rows), [=](sycl::id<1> r) {
            const std::size_t base = static_cast<std::size_t>(r) * cols;
            float mx = -3.402823466e+38f;
            for (uint32_t c = 0; c < cols; ++c) mx = sycl::fmax(mx, xp[base + c]);
            float sum = 0.0f;
            for (uint32_t c = 0; c < cols; ++c) {
                const float e = sycl::exp(xp[base + c] - mx);
                yp[base + c] = e;
                sum += e;
            }
            const float inv = 1.0f / sum;
            for (uint32_t c = 0; c < cols; ++c) yp[base + c] *= inv;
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

    Status op_gemm(Stream&, const Buffer& a, const Buffer& b, Buffer& c, const GemmParams& p) override {
        if (p.M == 0 || p.N == 0 || p.K == 0) return Status::ok();
        const auto* ap = static_cast<const float*>(a.native_handle());
        const auto* bp = static_cast<const uint8_t*>(b.native_handle());
        auto* cp = static_cast<float*>(c.native_handle());
        const uint32_t M = p.M, N = p.N, K = p.K;
        const bool tb = p.trans_b;
        const DType dt = p.b_dtype;
        const float alpha = p.alpha, beta = p.beta;

        q_.parallel_for(sycl::range<2>(M, N), [=](sycl::id<2> idx) {
            const uint32_t row = static_cast<uint32_t>(idx[0]);
            const uint32_t col = static_cast<uint32_t>(idx[1]);
            const float* ar = ap + static_cast<std::size_t>(row) * K;
            float acc = 0.0f;
            if (dt == DType::F32) {
                const auto* bf = reinterpret_cast<const float*>(bp);
                for (uint32_t k = 0; k < K; ++k) {
                    acc += ar[k] * (tb ? bf[static_cast<std::size_t>(col) * K + k]
                                       : bf[static_cast<std::size_t>(k) * N + col]);
                }
            } else if (dt == DType::F16) {
                const auto* bh = reinterpret_cast<const uint16_t*>(bp) + static_cast<std::size_t>(col) * K;
                for (uint32_t k = 0; k < K; ++k) acc += ar[k] * f16_bits_to_f32(bh[k]);
            } else if (dt == DType::BF16) {
                const auto* bh = reinterpret_cast<const uint16_t*>(bp) + static_cast<std::size_t>(col) * K;
                for (uint32_t k = 0; k < K; ++k) acc += ar[k] * bf16_bits_to_f32(bh[k]);
            } else if (dt == DType::Q8_0) {
                const uint32_t nb = K / 32u;
                const uint8_t* br = bp + static_cast<std::size_t>(col) * nb * 34u;
                for (uint32_t blk = 0; blk < nb; ++blk) {
                    const uint8_t* pblk = br + blk * 34u;
                    const uint16_t dh = static_cast<uint16_t>(pblk[0]) | (static_cast<uint16_t>(pblk[1]) << 8);
                    const float d = f16_bits_to_f32(dh);
                    const auto* qs = reinterpret_cast<const int8_t*>(pblk + 2);
                    float s = 0.0f;
                    for (uint32_t j = 0; j < 32u; ++j) s += ar[blk * 32u + j] * static_cast<float>(qs[j]);
                    acc += s * d;
                }
            } else if (dt == DType::Q4_0) {
                const uint32_t nb = K / 32u;
                const uint8_t* br = bp + static_cast<std::size_t>(col) * nb * 18u;
                for (uint32_t blk = 0; blk < nb; ++blk) {
                    const uint8_t* pblk = br + blk * 18u;
                    const uint16_t dh = static_cast<uint16_t>(pblk[0]) | (static_cast<uint16_t>(pblk[1]) << 8);
                    const float d = f16_bits_to_f32(dh);
                    const uint8_t* qs = pblk + 2;
                    float s = 0.0f;
                    for (uint32_t j = 0; j < 16u; ++j) {
                        const uint8_t v = qs[j];
                        s += ar[blk * 32u + j] * static_cast<float>(static_cast<int>(v & 0xFu) - 8);
                        s += ar[blk * 32u + j + 16u] * static_cast<float>(static_cast<int>(v >> 4) - 8);
                    }
                    acc += s * d;
                }
            }
            const std::size_t oi = static_cast<std::size_t>(row) * N + col;
            cp[oi] = (beta == 0.0f) ? (alpha * acc) : (alpha * acc + beta * cp[oi]);
        });
        return Status::ok();
    }

    Status op_embedding(Stream&, const Buffer& table, const Buffer& token_ids,
                        Buffer& out, const EmbeddingParams& p) override {
        const uint32_t total = p.tokens * p.hidden_dim;
        if (total == 0) return Status::ok();
        const auto* tp = static_cast<const uint8_t*>(table.native_handle());
        const auto* ids = static_cast<const int32_t*>(token_ids.native_handle());
        auto* op = static_cast<float*>(out.native_handle());
        q_.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx_id) {
            const uint32_t idx = static_cast<uint32_t>(idx_id);
            const uint32_t t = idx / p.hidden_dim;
            const uint32_t d = idx % p.hidden_dim;
            const int32_t tid = ids[t];
            if (tid < 0 || static_cast<uint32_t>(tid) >= p.vocab_size) { op[idx] = 0.0f; return; }
            const uint32_t ut = static_cast<uint32_t>(tid);
            if (p.weight_dtype == DType::F32) {
                op[idx] = reinterpret_cast<const float*>(tp)[ut * p.hidden_dim + d];
            } else if (p.weight_dtype == DType::F16) {
                op[idx] = f16_bits_to_f32(reinterpret_cast<const uint16_t*>(tp)[ut * p.hidden_dim + d]);
            } else if (p.weight_dtype == DType::BF16) {
                op[idx] = bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(tp)[ut * p.hidden_dim + d]);
            } else if (p.weight_dtype == DType::Q8_0) {
                const uint32_t nb = p.hidden_dim / 32u;
                const uint8_t* bp = tp + (static_cast<std::size_t>(ut) * nb + d / 32u) * 34u;
                const uint16_t dh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
                op[idx] = static_cast<float>(reinterpret_cast<const int8_t*>(bp + 2)[d % 32u]) * f16_bits_to_f32(dh);
            } else if (p.weight_dtype == DType::Q4_0) {
                const uint32_t nb = p.hidden_dim / 32u;
                const uint8_t* bp = tp + (static_cast<std::size_t>(ut) * nb + d / 32u) * 18u;
                const uint16_t dh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
                const uint32_t j = d % 32u;
                const uint8_t pk = bp[2 + (j & 15u)];
                const int qv = (j < 16u) ? (static_cast<int>(pk & 0xFu) - 8) : (static_cast<int>(pk >> 4) - 8);
                op[idx] = static_cast<float>(qv) * f16_bits_to_f32(dh);
            }
            op[idx] *= p.scale;
        });
        return Status::ok();
    }

    Status op_attention(Stream&, const Buffer& q, const Buffer& k, const Buffer& v,
                        Buffer& out, const AttentionParams& p) override {
        if (p.seq_q == 0 || p.seq_kv == 0 || p.n_heads == 0 || p.n_kv_heads == 0 || p.head_dim == 0) {
            return Status::ok();
        }
        const auto* qp = static_cast<const float*>(q.native_handle());
        const auto* kp = static_cast<const float*>(k.native_handle());
        const auto* vp = static_cast<const float*>(v.native_handle());
        auto* op = static_cast<float*>(out.native_handle());
        const float scale = (p.scale > 0.0f) ? p.scale : (1.0f / std::sqrt(static_cast<float>(p.head_dim)));
        const uint32_t gqa = p.n_heads / p.n_kv_heads;

        q_.parallel_for(sycl::range<1>(p.seq_q * p.n_heads), [=](sycl::id<1> wid) {
            const uint32_t w = static_cast<uint32_t>(wid);
            const uint32_t tq = w / p.n_heads;
            const uint32_t h = w % p.n_heads;
            const uint32_t kvh = h / gqa;
            const uint32_t q_base = (tq * p.n_heads + h) * p.head_dim;
            const uint32_t max_kv = p.causal ? sycl::min(p.seq_kv, p.pos_offset + tq + 1u) : p.seq_kv;
            const uint32_t min_kv = (p.sliding_window > 0u && max_kv > p.sliding_window) ? (max_kv - p.sliding_window) : 0u;

            float m_run = -3.402823466e+38f;
            float l_run = 0.0f;
            for (uint32_t d = 0; d < p.head_dim; ++d) op[q_base + d] = 0.0f;

            for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
                const uint32_t kv_base = (tk * p.n_kv_heads + kvh) * p.head_dim;
                float dot = 0.0f;
                for (uint32_t d = 0; d < p.head_dim; ++d) dot += qp[q_base + d] * kp[kv_base + d];
                float score = dot * scale;
                if (p.logit_softcap > 0.0f) score = p.logit_softcap * sycl::tanh(score / p.logit_softcap);
                const float m_new = sycl::fmax(m_run, score);
                const float alpha = sycl::exp(m_run - m_new);
                const float pv = sycl::exp(score - m_new);
                l_run = l_run * alpha + pv;
                for (uint32_t d = 0; d < p.head_dim; ++d) {
                    op[q_base + d] = op[q_base + d] * alpha + pv * vp[kv_base + d];
                }
                m_run = m_new;
            }
            const float inv = l_run > 0.0f ? (1.0f / l_run) : 0.0f;
            for (uint32_t d = 0; d < p.head_dim; ++d) op[q_base + d] *= inv;
        });
        return Status::ok();
    }

private:
    sycl::device sdev_;
    sycl::queue q_;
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
