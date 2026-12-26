#include "cpu/cpu_backend.h"

#include <sys/sysinfo.h>

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>

#include "cpu/cpu_kernels.h"
#include <algorithm>
#include <cmath>
#include "runtime/kv_quant.h"
#include "smoothinfer/quant.h"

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

    Status op_postnorm_add_rmsnorm(Stream&, const Buffer& a, const Buffer& b,
                                   const Buffer& w_post, const Buffer& w_next,
                                   Buffer& h_out, Buffer& y_norm,
                                   uint32_t rows, uint32_t cols,
                                   float post_eps, bool post_add_one,
                                   float next_eps, bool next_add_one) override {
        if (rows == 0u || cols == 0u) return Status::ok();
        const auto* ap  = static_cast<const float*>(a.host_ptr());
        const auto* bp  = static_cast<const float*>(b.host_ptr());
        const auto* wp  = static_cast<const float*>(w_post.host_ptr());
        const auto* wn  = static_cast<const float*>(w_next.host_ptr());
        auto* hp        = static_cast<float*>(h_out.host_ptr());
        auto* yp        = static_cast<float*>(y_norm.host_ptr());
        pool_.parallel_for(rows, [&](std::size_t r0, std::size_t r1) {
            for (std::size_t r = r0; r < r1; ++r) {
                const std::size_t base = r * cols;
                float sb = 0.0f;
                for (uint32_t c = 0u; c < cols; ++c) sb += bp[base + c] * bp[base + c];
                const float inv_p = 1.0f / std::sqrt(sb / static_cast<float>(cols) + post_eps);
                float sh = 0.0f;
                for (uint32_t c = 0u; c < cols; ++c) {
                    const float pw = post_add_one ? (1.0f + wp[c]) : wp[c];
                    const float hv = ap[base + c] + bp[base + c] * inv_p * pw;
                    hp[base + c] = hv;
                    sh += hv * hv;
                }
                const float inv_n = 1.0f / std::sqrt(sh / static_cast<float>(cols) + next_eps);
                for (uint32_t c = 0u; c < cols; ++c) {
                    const float nw = next_add_one ? (1.0f + wn[c]) : wn[c];
                    yp[base + c] = hp[base + c] * inv_n * nw;
                }
            }
        });
        return Status::ok();
    }

    Status op_dflash_tap_copy(Stream&, const Buffer& residual, Buffer& tap_src,
                              uint32_t src_row_start, uint32_t rows, uint32_t hidden,
                              uint32_t tap_idx, uint32_t n_taps) override {
        if (rows == 0u || hidden == 0u || tap_idx >= n_taps) return Status::ok();
        const auto* src = static_cast<const float*>(residual.host_ptr());
        auto* dst = static_cast<float*>(tap_src.host_ptr());
        for (uint32_t r = 0u; r < rows; ++r) {
            const float* sp = src + static_cast<std::size_t>(src_row_start + r) * hidden;
            float* dp = dst + static_cast<std::size_t>(r) * (static_cast<std::size_t>(n_taps) * hidden)
                            + static_cast<std::size_t>(tap_idx) * hidden;
            std::memcpy(dp, sp, static_cast<std::size_t>(hidden) * sizeof(float));
        }
        return Status::ok();
    }

    Status op_dflash_conv(Stream&, const Buffer& x, const Buffer& coef,
                          const Buffer& base_kernel, Buffer& out,
                          uint32_t rows, uint32_t hidden, uint32_t coef_pitch,
                          uint32_t coef_col_off, uint32_t base_row_off,
                          uint32_t taps, uint32_t group_size, uint32_t block_size) override {
        if (rows == 0u || hidden == 0u) return Status::ok();
        const auto* xp = static_cast<const float*>(x.host_ptr());
        const auto* cp = static_cast<const float*>(coef.host_ptr());
        const auto* bk = static_cast<const float*>(base_kernel.host_ptr());
        auto* op = static_cast<float*>(out.host_ptr());
        const uint32_t ng = hidden / group_size;
        const uint32_t blockmask = block_size - 1u;
        pool_.parallel_for(rows, [&](std::size_t r0, std::size_t r1) {
            for (std::size_t t = r0; t < r1; ++t) {
                const uint32_t blk_pos = static_cast<uint32_t>(t) & blockmask;
                const float* drow = cp + t * coef_pitch + coef_col_off;
                float* orow = op + t * hidden;
                for (uint32_t c = 0u; c < hidden; ++c) {
                    const uint32_t g = c / group_size;
                    float acc = (bk[static_cast<std::size_t>(base_row_off) * hidden + c] + drow[g]) * xp[t * hidden + c];
                    for (uint32_t tap = 1u; tap < taps; ++tap) {
                        if (blk_pos >= tap) {
                            acc += (bk[static_cast<std::size_t>(base_row_off + tap) * hidden + c] + drow[tap * ng + g])
                                 * xp[(t - tap) * hidden + c];
                        }
                    }
                    orow[c] = acc;
                }
            }
        });
        return Status::ok();
    }

    Status op_dflash_conv_add_rmsnorm(Stream&, const Buffer& h, const Buffer& coef,
                                      const Buffer& base_kernel, Buffer& x_res,
                                      const Buffer& norm_w, Buffer& y_norm,
                                      uint32_t rows, uint32_t hidden, uint32_t coef_pitch,
                                      uint32_t coef_col_off, uint32_t base_row_off,
                                      uint32_t taps, uint32_t group_size, uint32_t block_size,
                                      float eps) override {
        if (rows == 0u || hidden == 0u) return Status::ok();
        const auto* hp = static_cast<const float*>(h.host_ptr());
        const auto* cp = static_cast<const float*>(coef.host_ptr());
        const auto* bk = static_cast<const float*>(base_kernel.host_ptr());
        auto* xp = static_cast<float*>(x_res.host_ptr());
        const auto* nw = static_cast<const float*>(norm_w.host_ptr());
        auto* yp = static_cast<float*>(y_norm.host_ptr());
        const uint32_t ng = hidden / group_size;
        const uint32_t blockmask = block_size - 1u;
        pool_.parallel_for(rows, [&](std::size_t r0, std::size_t r1) {
            for (std::size_t t = r0; t < r1; ++t) {
                const uint32_t blk_pos = static_cast<uint32_t>(t) & blockmask;
                const float* drow = cp + t * coef_pitch + coef_col_off;
                float* xrow = xp + t * hidden;
                float* yrow = yp + t * hidden;
                float ss = 0.0f;
                for (uint32_t c = 0u; c < hidden; ++c) {
                    const uint32_t g = c / group_size;
                    float acc = (bk[static_cast<std::size_t>(base_row_off) * hidden + c] + drow[g]) * hp[t * hidden + c];
                    for (uint32_t tap = 1u; tap < taps; ++tap) {
                        if (blk_pos >= tap) {
                            acc += (bk[static_cast<std::size_t>(base_row_off + tap) * hidden + c] + drow[tap * ng + g])
                                 * hp[(t - tap) * hidden + c];
                        }
                    }
                    const float nv = xrow[c] + acc;
                    xrow[c] = nv;
                    ss += nv * nv;
                }
                const float inv = 1.0f / std::sqrt(ss / static_cast<float>(hidden) + eps);
                for (uint32_t c = 0u; c < hidden; ++c) yrow[c] = xrow[c] * inv * nw[c];
            }
        });
        return Status::ok();
    }

    Status op_dflash_kv_store(Stream&, const Buffer& k_f32, const Buffer& v_f32,
                              Buffer& ctx_k_f16, Buffer& ctx_v_f16,
                              uint32_t rows, uint32_t kv_dim,
                              uint32_t pos_start, uint32_t window) override {
        if (rows == 0u || kv_dim == 0u || window == 0u) return Status::ok();
        const auto* kp = static_cast<const float*>(k_f32.host_ptr());
        const auto* vp = static_cast<const float*>(v_f32.host_ptr());
        auto* ck = static_cast<uint16_t*>(ctx_k_f16.host_ptr());
        auto* cv = static_cast<uint16_t*>(ctx_v_f16.host_ptr());
        for (uint32_t r = 0u; r < rows; ++r) {
            const uint32_t slot = (pos_start + r) % window;
            const float* ks = kp + static_cast<std::size_t>(r) * kv_dim;
            const float* vs = vp + static_cast<std::size_t>(r) * kv_dim;
            uint16_t* kd = ck + static_cast<std::size_t>(slot) * kv_dim;
            uint16_t* vd = cv + static_cast<std::size_t>(slot) * kv_dim;
            for (uint32_t c = 0u; c < kv_dim; ++c) {
                kd[c] = f32_to_f16(ks[c]);
                vd[c] = f32_to_f16(vs[c]);
            }
        }
        return Status::ok();
    }

    Status op_dflash_attn(Stream&, const Buffer& q_f32,
                          const Buffer& ctx_k_f16, const Buffer& ctx_v_f16,
                          const Buffer& blk_k_f32, const Buffer& blk_v_f32,
                          Buffer& out_f32, uint32_t rows,
                          uint32_t ctx_start_pos, uint32_t ctx_end_pos,
                          uint32_t q_pos_start, uint32_t window,
                          uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                          float scale) override {
        if (rows == 0u || n_heads == 0u || n_kv_heads == 0u) return Status::ok();
        const auto* qp = static_cast<const float*>(q_f32.host_ptr());
        const auto* ck = static_cast<const uint16_t*>(ctx_k_f16.host_ptr());
        const auto* cv = static_cast<const uint16_t*>(ctx_v_f16.host_ptr());
        const auto* bk = static_cast<const float*>(blk_k_f32.host_ptr());
        const auto* bv = static_cast<const float*>(blk_v_f32.host_ptr());
        auto* op = static_cast<float*>(out_f32.host_ptr());
        const uint32_t gqa = n_heads / n_kv_heads;
        const uint32_t kv_dim = n_kv_heads * head_dim;
        const std::size_t total = static_cast<std::size_t>(rows) * n_heads;
        pool_.parallel_for(total, [&](std::size_t b, std::size_t e) {
            std::vector<float> scores;
            for (std::size_t idx = b; idx < e; ++idx) {
                const uint32_t qi = static_cast<uint32_t>(idx / n_heads);
                const uint32_t h  = static_cast<uint32_t>(idx % n_heads);
                const uint32_t kvh = h / gqa;
                const uint32_t q_pos = q_pos_start + qi;
                const uint32_t win_lo = (window > 0u && q_pos + 1u > window) ? (q_pos + 1u - window) : 0u;
                const uint32_t p_lo = std::max(win_lo, ctx_start_pos);
                const uint32_t n_ctx = (ctx_end_pos > p_lo) ? (ctx_end_pos - p_lo) : 0u;
                const float* qr = qp + idx * head_dim;
                scores.resize(n_ctx + rows);
                float smax = -3.402823466e+38f;
                for (uint32_t i = 0u; i < n_ctx; ++i) {
                    const uint32_t slot = (window > 0u) ? ((p_lo + i) % window) : (p_lo + i);
                    const uint16_t* kp = ck + static_cast<std::size_t>(slot) * kv_dim + static_cast<std::size_t>(kvh) * head_dim;
                    float dot = 0.0f;
                    for (uint32_t d = 0u; d < head_dim; ++d) dot += qr[d] * f16_to_f32(kp[d]);
                    scores[i] = dot * scale;
                    if (scores[i] > smax) smax = scores[i];
                }
                for (uint32_t j = 0u; j < rows; ++j) {
                    const float* kp = bk + static_cast<std::size_t>(j) * kv_dim + static_cast<std::size_t>(kvh) * head_dim;
                    float dot = 0.0f;
                    for (uint32_t d = 0u; d < head_dim; ++d) dot += qr[d] * kp[d];
                    scores[n_ctx + j] = dot * scale;
                    if (scores[n_ctx + j] > smax) smax = scores[n_ctx + j];
                }
                float lsum = 0.0f;
                for (float& sv : scores) { sv = std::exp(sv - smax); lsum += sv; }
                const float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
                float* orow = op + idx * head_dim;
                std::fill_n(orow, head_dim, 0.0f);
                for (uint32_t i = 0u; i < n_ctx; ++i) {
                    const uint32_t slot = (window > 0u) ? ((p_lo + i) % window) : (p_lo + i);
                    const uint16_t* vp = cv + static_cast<std::size_t>(slot) * kv_dim + static_cast<std::size_t>(kvh) * head_dim;
                    const float w = scores[i] * inv_l;
                    for (uint32_t d = 0u; d < head_dim; ++d) orow[d] += w * f16_to_f32(vp[d]);
                }
                for (uint32_t j = 0u; j < rows; ++j) {
                    const float* vp = bv + static_cast<std::size_t>(j) * kv_dim + static_cast<std::size_t>(kvh) * head_dim;
                    const float w = scores[n_ctx + j] * inv_l;
                    for (uint32_t d = 0u; d < head_dim; ++d) orow[d] += w * vp[d];
                }
            }
        });
        return Status::ok();
    }

    Status op_row_topk(Stream&, const Buffer& logits,
                       Buffer& out_ids, Buffer& out_vals,
                       uint32_t rows, uint32_t cols, uint32_t k) override {
        if (rows == 0u || cols == 0u || k == 0u || k > 32u) {
            return Status::invalid_argument("cpu op_row_topk invalid shape");
        }
        const auto* lp = static_cast<const float*>(logits.host_ptr());
        auto* idp = static_cast<int32_t*>(out_ids.host_ptr());
        auto* vlp = static_cast<float*>(out_vals.host_ptr());
        pool_.parallel_for(rows, [&](std::size_t r0, std::size_t r1) {
            for (std::size_t r = r0; r < r1; ++r) {
                const float* row = lp + r * cols;
                int32_t best_i[32];
                float best_v[32];
                for (uint32_t j = 0u; j < k; ++j) { best_i[j] = -1; best_v[j] = -3.402823466e+38f; }
                for (uint32_t c = 0u; c < cols; ++c) {
                    const float v = std::isnan(row[c]) ? -3.402823466e+38f : row[c];
                    const int32_t ci = static_cast<int32_t>(c);
                    if (v > best_v[k - 1u] || (v == best_v[k - 1u] && (best_i[k - 1u] < 0 || ci < best_i[k - 1u]))) {
                        uint32_t pos = k - 1u;
                        while (pos > 0u && (v > best_v[pos - 1u] || (v == best_v[pos - 1u] && (best_i[pos - 1u] < 0 || ci < best_i[pos - 1u])))) {
                            best_v[pos] = best_v[pos - 1u];
                            best_i[pos] = best_i[pos - 1u];
                            --pos;
                        }
                        best_v[pos] = v;
                        best_i[pos] = ci;
                    }
                }
                for (uint32_t j = 0u; j < k; ++j) {
                    idp[r * k + j] = best_i[j];
                    vlp[r * k + j] = best_v[j];
                }
            }
        });
        return Status::ok();
    }

    Status op_gemm_nf2g32(Stream&, const Buffer& a, const Buffer& b_nf2,
                          Buffer& c, uint32_t M, uint32_t N, uint32_t K,
                          std::size_t sc_offset, float alpha = 1.0f) override {
        if (M == 0u || N == 0u || K == 0u || (K & 31u) != 0u) {
            return Status::invalid_argument("cpu op_gemm_nf2g32 invalid shape");
        }
        const auto* ap = static_cast<const float*>(a.host_ptr());
        const auto* raw = static_cast<const uint8_t*>(b_nf2.host_ptr());
        const auto* sc = reinterpret_cast<const uint16_t*>(raw + sc_offset);
        auto* cp = static_cast<float*>(c.host_ptr());
        const uint32_t ng32 = K >> 5u;
        pool_.parallel_for(N, [&](std::size_t n0, std::size_t n1) {
            for (std::size_t row = n0; row < n1; ++row) {
                const std::size_t tile = row >> 3u;
                const std::size_t rloc = row & 7u;
                const std::size_t tb = tile * ng32;
                for (uint32_t m = 0u; m < M; ++m) {
                    const float* ar = ap + static_cast<std::size_t>(m) * K;
                    float sum = 0.0f;
                    for (uint32_t g = 0u; g < ng32; ++g) {
                        const std::size_t idx = (tb + g) * 8u + rloc;
                        const uint8_t* qp = raw + idx * 8u;
                        const float s = f16_to_f32(sc[idx]);
                        const float* ag = ar + static_cast<std::size_t>(g) * 32u;
                        for (uint32_t b = 0u; b < 8u; ++b) {
                            const uint8_t bv = qp[b];
                            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                                const uint32_t code = (bv >> (sub * 2u)) & 3u;
                                const float w = ((code & 1u) ? 1.5104176f : 0.45278004f) * ((code & 2u) ? -s : s);
                                sum += ag[b * 4u + sub] * w;
                            }
                        }
                    }
                    cp[static_cast<std::size_t>(m) * N + row] = sum * alpha;
                }
            }
        });
        return Status::ok();
    }

    Status op_fused_gate_up_silu_nf2g32(Stream&, const Buffer& a,
                                        const Buffer& w_gate, std::size_t sc_off_g,
                                        const Buffer& w_up, std::size_t sc_off_u,
                                        Buffer& act_out, uint32_t M, uint32_t N, uint32_t K) override {
        if (M == 0u || N == 0u || K == 0u || (K & 31u) != 0u) {
            return Status::invalid_argument("cpu op_fused_gate_up_silu_nf2g32 invalid shape");
        }
        const auto* ap = static_cast<const float*>(a.host_ptr());
        const auto* rg = static_cast<const uint8_t*>(w_gate.host_ptr());
        const auto* sg = reinterpret_cast<const uint16_t*>(rg + sc_off_g);
        const auto* ru = static_cast<const uint8_t*>(w_up.host_ptr());
        const auto* su = reinterpret_cast<const uint16_t*>(ru + sc_off_u);
        auto* cp = static_cast<float*>(act_out.host_ptr());
        const uint32_t ng32 = K >> 5u;
        pool_.parallel_for(N, [&](std::size_t n0, std::size_t n1) {
            for (std::size_t row = n0; row < n1; ++row) {
                const std::size_t tile = row >> 3u;
                const std::size_t rloc = row & 7u;
                const std::size_t tb = tile * ng32;
                for (uint32_t m = 0u; m < M; ++m) {
                    const float* ar = ap + static_cast<std::size_t>(m) * K;
                    float gs = 0.0f, us = 0.0f;
                    for (uint32_t g = 0u; g < ng32; ++g) {
                        const std::size_t idx = (tb + g) * 8u + rloc;
                        const uint8_t* qgp = rg + idx * 8u;
                        const float sgp = f16_to_f32(sg[idx]);
                        const uint8_t* qup = ru + idx * 8u;
                        const float sup = f16_to_f32(su[idx]);
                        const float* ag = ar + static_cast<std::size_t>(g) * 32u;
                        for (uint32_t b = 0u; b < 8u; ++b) {
                            const uint8_t bg = qgp[b], bu = qup[b];
                            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                                const uint32_t cg = (bg >> (sub * 2u)) & 3u;
                                const uint32_t cu = (bu >> (sub * 2u)) & 3u;
                                const float wg = ((cg & 1u) ? 1.5104176f : 0.45278004f) * ((cg & 2u) ? -sgp : sgp);
                                const float wu = ((cu & 1u) ? 1.5104176f : 0.45278004f) * ((cu & 2u) ? -sup : sup);
                                const float av = ag[b * 4u + sub];
                                gs += av * wg;
                                us += av * wu;
                            }
                        }
                    }
                    cp[static_cast<std::size_t>(m) * N + row] = (gs / (1.0f + std::exp(-gs))) * us;
                }
            }
        });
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
