#include "cpu/cpu_backend.h"

#include <sys/sysinfo.h>

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>

#include "cpu/cpu_kernels.h"
#include "runtime/kv_quant.h"

namespace si {

namespace {

std::string read_cpu_model_name() {
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("model name", 0) == 0) {
            auto pos = line.find(':');
            if (pos != std::string::npos) {
                std::string name = line.substr(pos + 1);
                while (!name.empty() && (name.front() == ' ' || name.front() == '\t')) {
                    name.erase(name.begin());
                }
                return name;
            }
        }
    }
    return "Generic CPU";
}

std::string infer_cpu_vendor(const std::string& model) {
    if (model.find("AMD") != std::string::npos || model.find("Ryzen") != std::string::npos ||
        model.find("EPYC") != std::string::npos) {
        return "AMD";
    }
    if (model.find("Intel") != std::string::npos || model.find("Core") != std::string::npos ||
        model.find("Xeon") != std::string::npos) {
        return "Intel";
    }
    if (model.find("ARM") != std::string::npos || model.find("Neoverse") != std::string::npos) {
        return "ARM";
    }
    return "Unknown";
}

uint32_t read_cpu_max_mhz() {
    std::ifstream f("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq");
    uint64_t khz = 0;
    if (f >> khz && khz > 0) {
        return static_cast<uint32_t>(khz / 1000);
    }
    return 0;
}

class CpuBuffer final : public Buffer {
public:
    CpuBuffer(Device& dev, std::size_t bytes, MemDomain domain)
        : dev_(dev), size_(bytes), domain_(domain) {
        // 64-byte alignment for AVX-512 cache-line friendly loads/stores.
        const std::size_t aligned = ((bytes + 63) / 64) * 64;
        ptr_ = std::aligned_alloc(64, aligned == 0 ? 64 : aligned);
        if (ptr_) {
            std::memset(ptr_, 0, aligned == 0 ? 64 : aligned);
        }
    }

    ~CpuBuffer() override {
        if (ptr_) std::free(ptr_);
    }

    Device& device() const noexcept override { return dev_; }
    std::size_t size_bytes() const noexcept override { return size_; }
    MemDomain domain() const noexcept override { return domain_; }
    void* host_ptr() const noexcept override { return ptr_; }
    void* native_handle() const noexcept override { return ptr_; }

private:
    Device& dev_;
    std::size_t size_;
    MemDomain domain_;
    void* ptr_ = nullptr;
};

class CpuStream final : public Stream {
public:
    explicit CpuStream(Device& dev) : dev_(dev) {}
    Device& device() const noexcept override { return dev_; }
    Status synchronize() override { return Status::ok(); }

private:
    Device& dev_;
};

class CpuDevice final : public Device {
public:
    CpuDevice() : stream_(*this), pool_(0) {
        features_ = cpu::detect_cpu_features();

        info_.id = "cpu:0";
        info_.backend_name = "cpu";
        info_.name = read_cpu_model_name();
        info_.vendor = infer_cpu_vendor(info_.name);
        info_.arch = features_.arch_name;
        info_.kind = DeviceKind::Cpu;
        info_.device_index = 0;

        struct sysinfo si_mem{};
        if (::sysinfo(&si_mem) == 0) {
            const uint64_t unit = si_mem.mem_unit ? si_mem.mem_unit : 1;
            info_.mem_total_bytes = static_cast<uint64_t>(si_mem.totalram) * unit;
            info_.mem_avail_bytes = static_cast<uint64_t>(si_mem.freeram) * unit;
        }
        // Refine available memory from /proc/meminfo MemAvailable when available.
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

        info_.unified_memory = true;
        info_.supports_dmabuf = false;
        info_.coherent_host_group_id = 1;  // Host NUMA domain 0
        info_.compute_units = static_cast<uint32_t>(pool_.num_threads());
        info_.clock_mhz = read_cpu_max_mhz();
        info_.supported_ops = OpBit::CoreM0 | OpBit::MoeRoute;
        info_.supported_quants = QuantBit::F32 | QuantBit::F16 | QuantBit::BF16 |
                                 QuantBit::FP8_E4M3 | QuantBit::I8 | QuantBit::MXFP4 | QuantBit::MXFP8 | QuantBit::NVFP4 | QuantBit::NVFP4_SPLIT |
                                 QuantBit::AllGgml;
        info_.extra_info = "simd=" + features_.flags_summary +
                           " threads=" + std::to_string(pool_.num_threads());
    }

    const DeviceInfo& info() const noexcept override { return info_; }
    DeviceInfo& mutable_info() noexcept override { return info_; }

    StatusOr<BufferPtr> allocate(std::size_t bytes, MemDomain domain) override {
        auto buf = std::make_shared<CpuBuffer>(*this, bytes,
            domain == MemDomain::DeviceLocal ? MemDomain::UnifiedShared : domain);
        if (!buf->host_ptr()) {
            return Status::out_of_memory("cpu:0 aligned_alloc failed");
        }
        return BufferPtr(std::move(buf));
    }

    Status copy_to_device(Buffer& dst, std::size_t dst_offset,
                          const void* src, std::size_t bytes) override {
        if (!dst.host_ptr() || dst_offset + bytes > dst.size_bytes()) {
            return Status::invalid_argument("cpu:0 copy_to_device out of range");
        }
        if (bytes > 0) {
            std::memcpy(static_cast<uint8_t*>(dst.host_ptr()) + dst_offset, src, bytes);
        }
        return Status::ok();
    }

    Status copy_from_device(void* dst, const Buffer& src, std::size_t src_offset,
                            std::size_t bytes) override {
        if (!src.host_ptr() || src_offset + bytes > src.size_bytes()) {
            return Status::invalid_argument("cpu:0 copy_from_device out of range");
        }
        if (bytes > 0) {
            std::memcpy(dst, static_cast<const uint8_t*>(src.host_ptr()) + src_offset, bytes);
        }
        return Status::ok();
    }

    Status copy_buffer(Stream&, const Buffer& src, std::size_t src_offset,
                       Buffer& dst, std::size_t dst_offset, std::size_t bytes) override {
        if (!src.host_ptr() || !dst.host_ptr() ||
            src_offset + bytes > src.size_bytes() || dst_offset + bytes > dst.size_bytes()) {
            return Status::invalid_argument("cpu:0 copy_buffer out of range");
        }
        if (bytes > 0) {
            std::memmove(static_cast<uint8_t*>(dst.host_ptr()) + dst_offset,
                         static_cast<const uint8_t*>(src.host_ptr()) + src_offset, bytes);
        }
        return Status::ok();
    }

    Stream& default_stream() noexcept override { return stream_; }
    void set_active_spin(bool on) noexcept override { pool_.set_active_spin(on); }
    Status synchronize() override { return Status::ok(); }

    Status op_gemm(Stream&, const Buffer& a, const Buffer& b, Buffer& c,
                   const GemmParams& p) override {
        if (p.dtype != DType::F32) {
            return Status::unimplemented("cpu:0 op_gemm requires F32 activations");
        }
        if (!a.host_ptr() || !b.host_ptr() || !c.host_ptr()) {
            return Status::invalid_argument("cpu:0 op_gemm null buffer");
        }
        if (p.b_dtype == DType::F32) {
            cpu::gemm_f32(pool_, features_.simd,
                          static_cast<const float*>(a.host_ptr()),
                          static_cast<const float*>(b.host_ptr()),
                          static_cast<float*>(c.host_ptr()), p);
        } else {
            if (!p.trans_b) {
                return Status::invalid_argument("cpu:0 quantized op_gemm requires trans_b=true");
            }
            cpu::gemm_quant_f32(pool_, features_,
                                static_cast<const float*>(a.host_ptr()),
                                b.host_ptr(),
                                static_cast<float*>(c.host_ptr()), p);
        }
        return Status::ok();
    }

    Status op_fused_gate_up_silu(Stream&, const Buffer& x,
                                 const Buffer& w_gate, const Buffer& w_up, Buffer& act,
                                 uint32_t M, uint32_t FF, uint32_t H,
                                 DType gate_dt, DType up_dt, bool gelu) override {
        if (cpu::gemm_fused_gate_up_silu_f32(pool_, features_,
                                             static_cast<const float*>(x.host_ptr()),
                                             w_gate.host_ptr(), w_up.host_ptr(),
                                             static_cast<float*>(act.host_ptr()),
                                             M, FF, H, gate_dt, up_dt, gelu)) {
            return Status::ok();
        }
        return Status::unimplemented("cpu op_fused_gate_up_silu: fallback");
    }

    Status op_fused_qkv(Stream&, const Buffer& x,
                        const Buffer& wq, const Buffer& wk, const Buffer& wv,
                        Buffer& q, Buffer& k, Buffer& v,
                        uint32_t M, uint32_t Q_dim, uint32_t KV_dim, uint32_t H,
                        DType q_dt, DType k_dt, DType v_dt) override {
        if (cpu::gemm_fused_qkv_f32(pool_, features_,
                                    static_cast<const float*>(x.host_ptr()),
                                    wq.host_ptr(), wk.host_ptr(), wv.host_ptr(),
                                    static_cast<float*>(q.host_ptr()),
                                    static_cast<float*>(k.host_ptr()),
                                    static_cast<float*>(v.host_ptr()),
                                    M, Q_dim, KV_dim, H, q_dt, k_dt, v_dt)) {
            return Status::ok();
        }
        return Status::unimplemented("cpu op_fused_qkv: fallback");
    }

    Status op_rmsnorm(Stream&, const Buffer& x, const Buffer& w, Buffer& y,
                      const RmsNormParams& p) override {
        cpu::rmsnorm_f32(pool_, features_.simd,
                         static_cast<const float*>(x.host_ptr()),
                         static_cast<const float*>(w.host_ptr()),
                         static_cast<float*>(y.host_ptr()), p);
        return Status::ok();
    }

    Status op_add_rmsnorm(Stream&, const Buffer& a, const Buffer& b, const Buffer& w,
                          Buffer& h_out, Buffer& y, const RmsNormParams& p) override {
        cpu::add_rmsnorm_f32(pool_, features_.simd,
                             static_cast<const float*>(a.host_ptr()),
                             static_cast<const float*>(b.host_ptr()),
                             static_cast<const float*>(w.host_ptr()),
                             static_cast<float*>(h_out.host_ptr()),
                             static_cast<float*>(y.host_ptr()), p);
        return Status::ok();
    }

    Status op_rope(Stream&, const Buffer& x, Buffer& y, const RopeParams& p) override {
        cpu::rope_f32(pool_, features_.simd,
                      static_cast<const float*>(x.host_ptr()),
                      static_cast<float*>(y.host_ptr()), p);
        return Status::ok();
    }

    Status op_silu_mul(Stream&, const Buffer& gate, const Buffer& up, Buffer& y,
                       const SiluMulParams& p) override {
        cpu::silu_mul_f32(pool_, features_.simd,
                          static_cast<const float*>(gate.host_ptr()),
                          static_cast<const float*>(up.host_ptr()),
                          static_cast<float*>(y.host_ptr()), p);
        return Status::ok();
    }

    Status op_softmax(Stream&, const Buffer& x, Buffer& y, const SoftmaxParams& p) override {
        cpu::softmax_f32(pool_, features_.simd,
                         static_cast<const float*>(x.host_ptr()),
                         static_cast<float*>(y.host_ptr()), p);
        return Status::ok();
    }

    Status op_attention(Stream&, const Buffer& q, const Buffer& k, const Buffer& v,
                        Buffer& out, const AttentionParams& p) override {
        cpu::attention_f32(pool_, features_.simd,
                           static_cast<const float*>(q.host_ptr()),
                           k.host_ptr(),
                           v.host_ptr(),
                           static_cast<float*>(out.host_ptr()), p);
        return Status::ok();
    }

    Status op_qk_norm_rope(Stream&, Buffer& q, Buffer& k,
                           const Buffer* q_norm_w, const Buffer* k_norm_w,
                           const QkNormRopeParams& p) override {
        cpu::qk_norm_rope_f32(pool_, features_.simd,
                              static_cast<float*>(q.host_ptr()),
                              static_cast<float*>(k.host_ptr()),
                              q_norm_w ? static_cast<const float*>(q_norm_w->host_ptr()) : nullptr,
                              k_norm_w ? static_cast<const float*>(k_norm_w->host_ptr()) : nullptr,
                              p);
        return Status::ok();
    }

    Status op_kv_store(Stream&, const Buffer& k_src, const Buffer& v_src,
                       Buffer& k_dst, Buffer& v_dst, const KvStoreParams& p) override {
        if (p.seq_q == 0 || p.n_kv_heads == 0 || p.head_dim == 0) return Status::ok();
        const std::size_t head_stride = kv_head_stride_bytes(p.kv_dtype, p.head_dim);
        const std::size_t tok_stride = static_cast<std::size_t>(p.n_kv_heads) * head_stride;
        const std::size_t dst_off = static_cast<std::size_t>(p.dst_pos_offset) * tok_stride;
        const uint32_t total_heads = p.seq_q * p.n_kv_heads;
        kv_encode_heads(p.kv_dtype, static_cast<const float*>(k_src.host_ptr()),
                        static_cast<uint8_t*>(k_dst.host_ptr()) + dst_off, total_heads, p.head_dim);
        kv_encode_heads(p.kv_dtype, static_cast<const float*>(v_src.host_ptr()),
                        static_cast<uint8_t*>(v_dst.host_ptr()) + dst_off, total_heads, p.head_dim);
        return Status::ok();
    }

    Status op_add(Stream&, const Buffer& a, const Buffer& b, Buffer& y,
                  const AddParams& p) override {
        cpu::add_f32(pool_, features_.simd,
                     static_cast<const float*>(a.host_ptr()),
                     static_cast<const float*>(b.host_ptr()),
                     static_cast<float*>(y.host_ptr()), p);
        return Status::ok();
    }

    Status op_embedding(Stream&, const Buffer& table, const Buffer& token_ids,
                        Buffer& out, const EmbeddingParams& p) override {
        cpu::embedding_f32(pool_, table.host_ptr(),
                           static_cast<const int32_t*>(token_ids.host_ptr()),
                           static_cast<float*>(out.host_ptr()), p);
        return Status::ok();
    }

    Status op_scale_add(Stream&, const Buffer& x, Buffer& y,
                        const ScaleAddParams& p) override {
        cpu::scale_add_f32(pool_, static_cast<const float*>(x.host_ptr()),
                           static_cast<float*>(y.host_ptr()), p);
        return Status::ok();
    }

    Status op_bias_add(Stream&, const Buffer& bias, Buffer& y,
                       const BiasAddParams& p) override {
        cpu::bias_add_f32(pool_, static_cast<const float*>(bias.host_ptr()),
                          static_cast<float*>(y.host_ptr()), p);
        return Status::ok();
    }

private:
    DeviceInfo info_;
    cpu::CpuFeatures features_;
    CpuStream stream_;
    ThreadPool pool_;
};

class CpuBackend final : public Backend {
public:
    std::string name() const override { return "cpu"; }
    std::string version() const override { return SI_VERSION_STRING; }

    Status initialize() override {
        device_ = std::make_unique<CpuDevice>();
        return Status::ok();
    }

    std::vector<Device*> devices() override {
        if (!device_) return {};
        return {device_.get()};
    }

private:
    std::unique_ptr<CpuDevice> device_;
};

} // namespace

std::unique_ptr<Backend> create_cpu_backend() {
    return std::make_unique<CpuBackend>();
}

} // namespace si
