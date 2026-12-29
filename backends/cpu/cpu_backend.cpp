#include "cpu/cpu_backend.h"
#include "runtime/gdn.h"

#include <sys/sysinfo.h>

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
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
        const auto* ks_p = static_cast<const float*>(k_src.host_ptr());
        const auto* vs_p = static_cast<const float*>(v_src.host_ptr());
        auto* kd_p = static_cast<uint8_t*>(k_dst.host_ptr()) + dst_off;
        auto* vd_p = static_cast<uint8_t*>(v_dst.host_ptr()) + dst_off;
        if (total_heads >= 16u) {
            pool_.parallel_for(total_heads, [&](std::size_t begin, std::size_t end) {
                const uint32_t cnt = static_cast<uint32_t>(end - begin);
                kv_encode_heads(p.kv_dtype, ks_p + begin * p.head_dim, kd_p + begin * head_stride, cnt, p.head_dim);
                kv_encode_heads(p.kv_dtype, vs_p + begin * p.head_dim, vd_p + begin * head_stride, cnt, p.head_dim);
            });
        } else {
            kv_encode_heads(p.kv_dtype, ks_p, kd_p, total_heads, p.head_dim);
            kv_encode_heads(p.kv_dtype, vs_p, vd_p, total_heads, p.head_dim);
        }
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


    Status op_hc_enter(Stream&, const Buffer& x, Buffer& h, const HcParams& p) override {
        if (p.tokens == 0u || p.hidden_dim == 0u || p.hc_count == 0u) return Status::ok();
        const auto* xp = static_cast<const float*>(x.host_ptr());
        auto* hp = static_cast<float*>(h.host_ptr());
        const uint32_t H = p.hidden_dim, HC = p.hc_count;
        for (uint32_t t = 0u; t < p.tokens; ++t) {
            const float* src = xp + static_cast<std::size_t>(t) * H;
            float* dst = hp + static_cast<std::size_t>(t) * HC * H;
            for (uint32_t c = 0u; c < HC; ++c) {
                std::memcpy(dst + static_cast<std::size_t>(c) * H, src, H * sizeof(float));
            }
        }
        return Status::ok();
    }

    Status op_hc_norm(Stream&, const Buffer& h, const Buffer& w, Buffer& n_out, const HcParams& p) override {
        cpu::hc_norm_f32(pool_, features_.simd,
                         static_cast<const float*>(h.host_ptr()),
                         static_cast<const float*>(w.host_ptr()),
                         static_cast<float*>(n_out.host_ptr()), p);
        return Status::ok();
    }

    Status op_hc_split_gate(Stream&, const Buffer& lo_inj, Buffer& lo, Buffer* inj, const HcParams& p) override {
        if (p.tokens == 0u || p.hc_count == 0u) return Status::ok();
        const auto* src_all = static_cast<const float*>(lo_inj.host_ptr());
        auto* lo_p = static_cast<float*>(lo.host_ptr());
        auto* inj_p = inj ? static_cast<float*>(inj->host_ptr()) : nullptr;
        const uint32_t LR = p.low_rank, HC = p.hc_count;
        const uint32_t in_stride = inj_p ? (LR + HC) : LR;
        const float inv_hc = 1.0f / static_cast<float>(HC);
        for (uint32_t t = 0u; t < p.tokens; ++t) {
            const float* src = src_all + static_cast<std::size_t>(t) * in_stride;
            if (LR > 0u) {
                float* dst = lo_p + static_cast<std::size_t>(t) * LR;
                for (uint32_t i = 0u; i < LR; ++i) {
                    const float v = src[i] * inv_hc;
                    dst[i] = v / (1.0f + std::exp(-v));
                }
            }
            if (inj_p) {
                float* dst = inj_p + static_cast<std::size_t>(t) * HC;
                for (uint32_t c = 0u; c < HC; ++c) {
                    const float v = src[LR + c] * inv_hc;
                    dst[c] = 2.0f / (1.0f + std::exp(-v));
                }
            }
        }
        return Status::ok();
    }

    Status op_hc_mix(Stream&, const Buffer& n_in, const Buffer& gate, Buffer& x_out, const HcParams& p) override {
        cpu::hc_mix_f32(pool_, features_.simd,
                        static_cast<const float*>(n_in.host_ptr()),
                        static_cast<const float*>(gate.host_ptr()),
                        static_cast<float*>(x_out.host_ptr()), p);
        return Status::ok();
    }

    Status op_hc_write(Stream&, const Buffer& y, const Buffer& inj, Buffer& h, const HcParams& p) override {
        cpu::hc_write_f32(pool_, features_.simd,
                          static_cast<const float*>(y.host_ptr()),
                          static_cast<const float*>(inj.host_ptr()),
                          static_cast<float*>(h.host_ptr()), p);
        return Status::ok();
    }

    Status op_hc_read_fused(Stream&, Buffer& h,
                            const Buffer* prev_y, const Buffer* prev_inj,
                            const Buffer& w_norm, const Buffer& w_down_inj, const Buffer& w_up,
                            Buffer& x_out, Buffer& inj_out, const HcParams& p) override {
        if (cpu::hc_read_fused_f32(pool_, features_,
                                   static_cast<float*>(h.host_ptr()),
                                   prev_y ? static_cast<const float*>(prev_y->host_ptr()) : nullptr,
                                   prev_inj ? static_cast<const float*>(prev_inj->host_ptr()) : nullptr,
                                   static_cast<const float*>(w_norm.host_ptr()),
                                   w_down_inj.host_ptr(), w_up.host_ptr(),
                                   static_cast<float*>(x_out.host_ptr()),
                                   static_cast<float*>(inj_out.host_ptr()), p)) {
            return Status::ok();
        }
        return Status::unimplemented("cpu op_hc_read_fused supports M<=4 Q8_0 HC");
    }

    Status op_q_gate_split(Stream&, const Buffer& qg, Buffer& q, Buffer& gate, const QGateSplitParams& p) override {
        if (p.tokens == 0u || p.n_heads == 0u || p.head_dim == 0u) return Status::ok();
        const auto* src = static_cast<const float*>(qg.host_ptr());
        auto* qp = static_cast<float*>(q.host_ptr());
        auto* gp = static_cast<float*>(gate.host_ptr());
        const std::size_t nh_tot = static_cast<std::size_t>(p.tokens) * p.n_heads;
        const uint32_t hd = p.head_dim;
        for (std::size_t idx = 0u; idx < nh_tot; ++idx) {
            const float* s = src + idx * (2u * hd);
            std::memcpy(qp + idx * hd, s, hd * sizeof(float));
            std::memcpy(gp + idx * hd, s + hd, hd * sizeof(float));
        }
        return Status::ok();
    }

    Status op_sigmoid_mul(Stream&, const Buffer& gate, Buffer& y, const SigmoidMulParams& p) override {
        if (p.emit_f16_preq) {
            return Status::unimplemented("cpu op_sigmoid_mul emit_f16_preq unsupported");
        }
        cpu::sigmoid_mul_f32(pool_, features_.simd,
                             static_cast<const float*>(gate.host_ptr()),
                             static_cast<float*>(y.host_ptr()), p);
        return Status::ok();
    }

    Status op_gdn_step(Stream&,
                       const Buffer& qkvz, const Buffer* z_sep,
                       const Buffer& ba, const Buffer* alpha_sep,
                       const Buffer& conv_w, const Buffer* a_log,
                       const Buffer* dt_bias, const Buffer* norm_w,
                       Buffer& conv_state, Buffer& ssm_state,
                       Buffer& out, const GdnGpuParams& p,
                       Buffer* snap_conv = nullptr, Buffer* snap_ssm = nullptr) override {
        if (snap_conv || snap_ssm) {
            return Status::unimplemented("cpu op_gdn_step snapshot capture unsupported");
        }
        if (p.seq_len == 0u || p.n_v_heads == 0u || p.head_k_dim == 0u || p.head_v_dim == 0u) return Status::ok();
        const uint32_t qkvz_stride = p.qkvz_stride ? p.qkvz_stride : p.conv_dim;
        const uint32_t R = std::max<uint32_t>(1u, p.householder_count);
        const uint32_t ba_stride = p.ba_stride ? p.ba_stride : (R * p.n_v_heads);
        const bool merged_z = (z_sep == nullptr && qkvz_stride > p.conv_dim);
        const bool merged_ba = (alpha_sep == nullptr && ba_stride >= 2u * p.n_v_heads && R == 1u);
        const auto* qkvz_p = static_cast<const float*>(qkvz.host_ptr());
        const auto* ba_p = static_cast<const float*>(ba.host_ptr());
        GdnStepInputs gin{};
        gin.seq_len = p.seq_len;
        gin.qkv = qkvz_p;
        gin.qkv_stride = qkvz_stride;
        gin.conv_weight = static_cast<const float*>(conv_w.host_ptr());
        gin.beta_in = ba_p;
        gin.beta_stride = ba_stride;
        if (alpha_sep) {
            gin.alpha = static_cast<const float*>(alpha_sep->host_ptr());
            gin.alpha_stride = p.n_v_heads;
        } else if (merged_ba) {
            gin.alpha = ba_p + p.n_v_heads;
            gin.alpha_stride = ba_stride;
        }
        gin.a_log = a_log ? static_cast<const float*>(a_log->host_ptr()) : nullptr;
        gin.dt_bias = dt_bias ? static_cast<const float*>(dt_bias->host_ptr()) : nullptr;
        gin.a_is_neg_exp = p.a_is_neg_exp;
        if (z_sep) {
            gin.z_gate = static_cast<const float*>(z_sep->host_ptr());
            gin.z_stride = p.n_v_heads * p.head_v_dim;
        } else if (merged_z) {
            gin.z_gate = qkvz_p + p.conv_dim;
            gin.z_stride = qkvz_stride;
        }
        gin.norm_weight = norm_w ? static_cast<const float*>(norm_w->host_ptr()) : nullptr;
        gin.norm_eps = p.norm_eps;
        gin.sigmoid_gate = p.sigmoid_gate;
        gin.tiled_v_heads = p.tiled_v_heads;
        gin.householder_count = R;
        gin.decay_min = p.decay_min;
        gin.gate_before_norm = p.gate_before_norm;
        gdn_step_raw_f32(static_cast<float*>(conv_state.host_ptr()),
                         static_cast<float*>(ssm_state.host_ptr()),
                         p.conv_dim, p.conv_kernel, p.n_k_heads, p.n_v_heads,
                         p.head_k_dim, p.head_v_dim, gin,
                         static_cast<float*>(out.host_ptr()), &pool_);
        return Status::ok();
    }

    Status op_moe_fused_ffn(Stream&,
                            const Buffer& x, const Buffer& router_logits,
                            const Buffer& gate_exps, const Buffer& up_exps,
                            const Buffer& down_exps, Buffer& out,
                            const MoeFusedParams& p,
                            const Buffer* shexp_gate = nullptr,
                            const Buffer* shexp_up = nullptr,
                            const Buffer* shexp_down = nullptr,
                            const Buffer* shexp_gate_inp = nullptr,
                            const Buffer* router_bias = nullptr,
                            const Buffer* expert_slot_map = nullptr,
                            const Buffer* host_up_exps = nullptr,
                            const Buffer* host_down_exps = nullptr,
                            void* cputail_slot_dev = nullptr,
                            uint32_t* cputail_dseq = nullptr,
                            uint32_t* cputail_hits = nullptr,
                            const Buffer* host_gate_exps = nullptr) override {
        if (expert_slot_map || host_up_exps || host_down_exps || host_gate_exps ||
            cputail_slot_dev || cputail_dseq || cputail_hits) {
            return Status::unimplemented("cpu:0 op_moe_fused_ffn unsupported auxiliary args");
        }
        const bool any_shexp = (shexp_gate || shexp_up || shexp_down || shexp_gate_inp);
        const bool has_shexp = (shexp_gate && shexp_up && shexp_down && p.shexp_ff > 0u);
        // Fuse shared expert across all cores for M <= 4 (decode & tiny-batch verify); for M > 4
        // fall back to multi-core packed mx4 GEMM to avoid single-worker straggler tails on hybrid P+E CPUs.
        if (any_shexp && (!has_shexp || p.M > 4u || p.shexp_dtype == DType::NVFP4_SPLIT)) {
            return Status::unimplemented("cpu:0 op_moe_fused_ffn fused shared expert supports M<=4");
        }
        if (p.M == 0u || p.H == 0u || p.FF == 0u || p.num_experts == 0u || p.top_k == 0u) {
            return Status::ok();
        }
        if (p.preselected_topk && !router_bias) {
            return Status::invalid_argument("cpu:0 op_moe_fused_ffn preselected_topk requires top_w in router_bias");
        }
        if (p.up_dtype == DType::NVFP4_SPLIT || p.down_dtype == DType::NVFP4_SPLIT ||
            (!p.non_gated && p.gate_dtype == DType::NVFP4_SPLIT)) {
            return Status::unimplemented("cpu:0 op_moe_fused_ffn NVFP4_SPLIT stacked experts unsupported");
        }
        const auto* x_f32 = static_cast<const float*>(x.host_ptr());
        auto* out_f32 = static_cast<float*>(out.host_ptr());
        const auto* up_raw = static_cast<const uint8_t*>(up_exps.host_ptr());
        const auto* dn_raw = static_cast<const uint8_t*>(down_exps.host_ptr());
        const auto* gt_raw = p.non_gated ? nullptr : static_cast<const uint8_t*>(gate_exps.host_ptr());
        const auto* sh_gt_raw = has_shexp ? static_cast<const uint8_t*>(shexp_gate->host_ptr()) : nullptr;
        const auto* sh_up_raw = has_shexp ? static_cast<const uint8_t*>(shexp_up->host_ptr()) : nullptr;
        const auto* sh_dn_raw = has_shexp ? static_cast<const uint8_t*>(shexp_down->host_ptr()) : nullptr;
        const auto* sh_gi_f32 = (has_shexp && shexp_gate_inp)
            ? static_cast<const float*>(shexp_gate_inp->host_ptr()) : nullptr;
        if (!x_f32 || !out_f32 || !up_raw || !dn_raw || (!p.non_gated && !gt_raw) ||
            (has_shexp && (!sh_gt_raw || !sh_up_raw || !sh_dn_raw)) ||
            (has_shexp && shexp_gate_inp && !sh_gi_f32)) {
            return Status::invalid_argument("cpu:0 op_moe_fused_ffn null buffer");
        }

        const uint32_t M = p.M;
        const uint32_t H = p.H;
        const uint32_t FF = p.FF;
        const uint32_t E = p.num_experts;
        const uint32_t K_top = std::min(p.top_k, E);
        const std::size_t n_pairs = static_cast<std::size_t>(M) * K_top;

        // 1) Top-K routing selection (or reuse preselected top_ids/top_w)
        static thread_local std::vector<int32_t> tl_ids;
        static thread_local std::vector<float> tl_w;
        tl_ids.resize(n_pairs);
        tl_w.resize(n_pairs);
        if (p.preselected_topk) {
            std::memcpy(tl_ids.data(), router_logits.host_ptr(), n_pairs * sizeof(int32_t));
            std::memcpy(tl_w.data(), router_bias->host_ptr(), n_pairs * sizeof(float));
        } else {
            const auto* rl_all = static_cast<const float*>(router_logits.host_ptr());
            const auto* bias_p = router_bias ? static_cast<const float*>(router_bias->host_ptr()) : nullptr;
            if (!rl_all) return Status::invalid_argument("cpu:0 op_moe_fused_ffn null router_logits");
            static thread_local std::vector<std::pair<float, uint32_t>> scored;
            static thread_local std::vector<float> probs;
            if (scored.capacity() < E) scored.reserve(E);
            if (probs.size() < E) probs.resize(E);
            for (uint32_t m = 0u; m < M; ++m) {
                const float* rl = rl_all + static_cast<std::size_t>(m) * E;
                scored.clear();
                if (p.sigmoid_gating) {
                    for (uint32_t e = 0u; e < E; ++e) {
                        const float pr = 1.0f / (1.0f + std::exp(-rl[e]));
                        probs[e] = pr;
                        const float sel = (p.router_bias_on_logits ? rl[e] : pr) + (bias_p ? bias_p[e] : 0.0f);
                        scored.emplace_back(sel, e);
                    }
                } else {
                    float mx = rl[0];
                    for (uint32_t e = 1u; e < E; ++e) mx = std::max(mx, rl[e]);
                    float psum = 0.0f;
                    for (uint32_t e = 0u; e < E; ++e) {
                        probs[e] = std::exp(rl[e] - mx);
                        psum += probs[e];
                    }
                    const float inv_p = (psum > 0.0f) ? (1.0f / psum) : 0.0f;
                    for (uint32_t e = 0u; e < E; ++e) {
                        probs[e] *= inv_p;
                        scored.emplace_back(probs[e], e);
                    }
                }
                std::partial_sort(scored.begin(), scored.begin() + K_top, scored.end(),
                                  [](const auto& a, const auto& b) {
                                      return a.first != b.first ? a.first > b.first : a.second < b.second;
                                  });
                float wsum = 0.0f;
                for (uint32_t k = 0u; k < K_top; ++k) wsum += probs[scored[k].second];
                const float denom = p.norm_topk_prob
                    ? (p.sigmoid_gating ? std::max(wsum, 6.103515625e-5f) : (wsum > 0.0f ? wsum : 1.0f))
                    : 1.0f;
                const float w_mult = p.weights_scale / denom;
                for (uint32_t k = 0u; k < K_top; ++k) {
                    const uint32_t eid = scored[k].second;
                    float w = probs[eid] * w_mult;
                    if (p.post_topk_expert_scale && bias_p) w *= bias_p[eid];
                    int32_t out_id = static_cast<int32_t>(eid);
                    if (p.ep_count > 0u) {
                        const uint32_t rel = eid - p.ep_start;
                        out_id = (rel < p.ep_count) ? static_cast<int32_t>(rel) : -1;
                    }
                    tl_ids[static_cast<std::size_t>(m) * K_top + k] = out_id;
                    tl_w[static_cast<std::size_t>(m) * K_top + k] = w;
                }
            }
        }

        const std::size_t gt_rb = p.non_gated ? 0u : dtype_nbytes(p.gate_dtype, H);
        const std::size_t up_rb = dtype_nbytes(p.up_dtype, H);
        const std::size_t dn_rb = dtype_nbytes(p.down_dtype, FF);
        const std::size_t gt_eb = gt_rb * FF;
        const std::size_t up_eb = up_rb * FF;
        const std::size_t dn_eb = dn_rb * H;

        auto uses_q8_act = [](DType dt, uint32_t k) noexcept -> bool {
            if ((k & 31u) != 0u) return false;
            if (dt == DType::NVFP4) return (k & 63u) == 0u;
            if (dt == DType::MXFP4) return true;
            if (dt == DType::Q8_0 || dt == DType::Q4_0 || dt == DType::Q4_K || dt == DType::Q5_K || dt == DType::Q6_K || dt == DType::IQ3_XXS || dt == DType::IQ4_XS) {
                return (k % dtype_block_elements(dt)) == 0u;
            }
            return false;
        };

        auto dot_x4 = [&](DType dt, const float* af, const BlockQ8_1* aq,
                          const uint8_t* base, std::size_t rb, uint32_t r0, uint32_t k,
                          float o4[4]) noexcept {
            const uint8_t* p0 = base + static_cast<std::size_t>(r0) * rb;
            const uint8_t* p1 = p0 + rb;
            const uint8_t* p2 = p1 + rb;
            const uint8_t* p3 = p2 + rb;
            if (aq && dt == DType::NVFP4 && (k & 63u) == 0u) {
                vec_dot_nvfp4_q8_1_x4(aq, p0, p1, p2, p3, k, o4);
                return;
            }
            if (aq && dt == DType::MXFP4 && (k & 31u) == 0u) {
                vec_dot_mxfp4_q8_1_x4(aq, p0, p1, p2, p3, k, o4);
                return;
            }
            if (aq && uses_q8_act(dt, k) &&
                vec_dot_q8_1_quant_x4_simd(dt, aq, p0, p1, p2, p3, k, o4)) {
                return;
            }
            if (vec_dot_quant_f32_x4(dt, af, p0, p1, p2, p3, k, o4)) {
                return;
            }
            o4[0] = vec_dot_quant_f32(dt, af, p0, k);
            o4[1] = vec_dot_quant_f32(dt, af, p1, k);
            o4[2] = vec_dot_quant_f32(dt, af, p2, k);
            o4[3] = vec_dot_quant_f32(dt, af, p3, k);
        };

        auto apply_gated = [gelu = p.gelu](float g, float u) noexcept -> float {
            if (gelu) {
                constexpr float kSqrt2OverPi = 0.7978845608028654f;
                return 0.5f * g * (1.0f + std::tanh(kSqrt2OverPi * (g + 0.044715f * g * g * g))) * u;
            }
            return (g / (1.0f + std::exp(-g))) * u;
        };
        auto apply_nongated = [cap = p.relu_clamp](float v) noexcept -> float {
            if (v <= 0.0f) return 0.0f;
            const float a = (cap > 0.0f) ? std::min(v, cap) : v;
            return a * a;
        };

        const uint32_t SFF = has_shexp ? p.shexp_ff : 0u;
        const DType sh_dt = p.shexp_dtype;
        const std::size_t sh_rb_h  = has_shexp ? dtype_nbytes(sh_dt, H) : 0u;
        const std::size_t sh_rb_ff = has_shexp ? dtype_nbytes(sh_dt, SFF) : 0u;
        const bool sh_s2_need_q8 = has_shexp && uses_q8_act(sh_dt, SFF);
        const uint32_t nb_sff = SFF >> 5u;
        float sh_scale[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        if (has_shexp && sh_gi_f32) {
            for (uint32_t m = 0u; m < M; ++m) {
                const float* xm = x_f32 + static_cast<std::size_t>(m) * H;
                float dot = 0.0f;
                for (uint32_t d = 0u; d < H; ++d) dot += xm[d] * sh_gi_f32[d];
                sh_scale[m] = 1.0f / (1.0f + std::exp(-dot));
            }
        }

        const bool s1_need_q8 = uses_q8_act(p.up_dtype, H) ||
                                (!p.non_gated && uses_q8_act(p.gate_dtype, H)) ||
                                (has_shexp && uses_q8_act(sh_dt, H));
        const bool s2_need_q8 = uses_q8_act(p.down_dtype, FF);
        const uint32_t nb_h  = H >> 5u;
        const uint32_t nb_ff = FF >> 5u;

        static thread_local std::vector<BlockQ8_1> tl_xq8;
        const BlockQ8_1* x_q8_all = nullptr;
        if (s1_need_q8) {
            tl_xq8.resize(static_cast<std::size_t>(M) * nb_h);
            BlockQ8_1* x_q8_mut = tl_xq8.data();
            if (M >= 4u) {
                pool_.parallel_for(M, [&](std::size_t b, std::size_t e) {
                    for (std::size_t m = b; m < e; ++m) {
                        quantize_row_q8_1(x_f32 + m * H, x_q8_mut + m * nb_h, H);
                    }
                });
            } else {
                for (uint32_t m = 0u; m < M; ++m) {
                    quantize_row_q8_1(x_f32 + static_cast<std::size_t>(m) * H,
                                      x_q8_mut + static_cast<std::size_t>(m) * nb_h, H);
                }
            }
            x_q8_all = x_q8_mut;
        }

        if (!p.accumulate_out) {
            std::memset(out_f32, 0, static_cast<std::size_t>(M) * H * sizeof(float));
        }

        const int32_t* ids_ptr = tl_ids.data();
        const float*   w_ptr   = tl_w.data();

        if (M <= 4u) {
            // Decode / tiny-batch path: parallelize routed + shared expert 4-row tiles in 2 barriers with zero locks!
            static thread_local std::vector<float> tl_act;
            static thread_local std::vector<BlockQ8_1> tl_act_q8;
            static thread_local std::vector<float> tl_sh_act;
            static thread_local std::vector<BlockQ8_1> tl_sh_act_q8;
            tl_act.resize(n_pairs * FF);
            if (s2_need_q8) tl_act_q8.resize(n_pairs * nb_ff);
            if (has_shexp) {
                tl_sh_act.resize(static_cast<std::size_t>(M) * SFF);
                if (sh_s2_need_q8) tl_sh_act_q8.resize(static_cast<std::size_t>(M) * nb_sff);
            }
            float*     act_ptr       = tl_act.data();
            BlockQ8_1* act_q8_ptr    = s2_need_q8 ? tl_act_q8.data() : nullptr;
            float*     sh_act_ptr    = has_shexp ? tl_sh_act.data() : nullptr;
            BlockQ8_1* sh_act_q8_ptr = sh_s2_need_q8 ? tl_sh_act_q8.data() : nullptr;

            const std::size_t ff4 = (FF + 3u) >> 2u;
            const std::size_t sff4 = has_shexp ? ((SFF + 3u) >> 2u) : 0u;
            const std::size_t routed_tasks = n_pairs * ff4;
            const std::size_t total_s1_tasks = routed_tasks + static_cast<std::size_t>(M) * sff4;
            pool_.parallel_for(total_s1_tasks, [&](std::size_t b, std::size_t e) {
                for (std::size_t task = b; task < e; ++task) {
                    if (task < routed_tasks) {
                        const std::size_t pi = task / ff4;
                        const uint32_t r0 = static_cast<uint32_t>((task % ff4) << 2u);
                        const int32_t eid = ids_ptr[pi];
                        if (eid < 0) continue;
                        const uint32_t m = static_cast<uint32_t>(pi / K_top);
                        const float* af = x_f32 + static_cast<std::size_t>(m) * H;
                        const BlockQ8_1* aq = x_q8_all ? (x_q8_all + static_cast<std::size_t>(m) * nb_h) : nullptr;
                        const uint8_t* u_e = up_raw + static_cast<std::size_t>(eid) * up_eb;
                        const uint8_t* g_e = p.non_gated ? nullptr : (gt_raw + static_cast<std::size_t>(eid) * gt_eb);
                        float* dst = act_ptr + pi * FF + r0;
                        if (r0 + 4u <= FF) {
                            float u4[4];
                            dot_x4(p.up_dtype, af, aq, u_e, up_rb, r0, H, u4);
                            if (p.non_gated) {
                                for (int j = 0; j < 4; ++j) dst[j] = apply_nongated(u4[j]);
                            } else {
                                float g4[4];
                                dot_x4(p.gate_dtype, af, aq, g_e, gt_rb, r0, H, g4);
                                cpu::fast_silu_mul_x4(g4, u4, dst, p.gelu);
                            }
                        } else {
                            for (uint32_t r = r0; r < FF; ++r) {
                                const float uv = vec_dot_quant_f32(p.up_dtype, af, u_e + static_cast<std::size_t>(r) * up_rb, H);
                                if (p.non_gated) {
                                    dst[r - r0] = apply_nongated(uv);
                                } else {
                                    const float gv = vec_dot_quant_f32(p.gate_dtype, af, g_e + static_cast<std::size_t>(r) * gt_rb, H);
                                    dst[r - r0] = apply_gated(gv, uv);
                                }
                            }
                        }
                    } else {
                        const std::size_t stask = task - routed_tasks;
                        const uint32_t m = static_cast<uint32_t>(stask / sff4);
                        const uint32_t r0 = static_cast<uint32_t>((stask % sff4) << 2u);
                        const float* af = x_f32 + static_cast<std::size_t>(m) * H;
                        const BlockQ8_1* aq = x_q8_all ? (x_q8_all + static_cast<std::size_t>(m) * nb_h) : nullptr;
                        float* dst = sh_act_ptr + static_cast<std::size_t>(m) * SFF + r0;
                        if (r0 + 4u <= SFF) {
                            float u4[4], g4[4];
                            dot_x4(sh_dt, af, aq, sh_up_raw, sh_rb_h, r0, H, u4);
                            dot_x4(sh_dt, af, aq, sh_gt_raw, sh_rb_h, r0, H, g4);
                            cpu::fast_silu_mul_x4(g4, u4, dst, p.gelu);
                        } else {
                            for (uint32_t r = r0; r < SFF; ++r) {
                                const float uv = vec_dot_quant_f32(sh_dt, af, sh_up_raw + static_cast<std::size_t>(r) * sh_rb_h, H);
                                const float gv = vec_dot_quant_f32(sh_dt, af, sh_gt_raw + static_cast<std::size_t>(r) * sh_rb_h, H);
                                dst[r - r0] = apply_gated(gv, uv);
                            }
                        }
                    }
                }
            });

            if (s2_need_q8 || sh_s2_need_q8) {
                const std::size_t q_routed = s2_need_q8 ? n_pairs : 0u;
                const std::size_t q_total = q_routed + (sh_s2_need_q8 ? M : 0u);
                const std::size_t q_elems = (s2_need_q8 ? n_pairs * FF : 0u) +
                                            (sh_s2_need_q8 ? static_cast<std::size_t>(M) * SFF : 0u);
                auto quant_one = [&](std::size_t qi) {
                    if (qi < q_routed) {
                        if (ids_ptr[qi] < 0) return;
                        quantize_row_q8_1(act_ptr + qi * FF, act_q8_ptr + qi * nb_ff, FF);
                    } else {
                        const std::size_t m = qi - q_routed;
                        quantize_row_q8_1(sh_act_ptr + m * SFF, sh_act_q8_ptr + m * nb_sff, SFF);
                    }
                };
                if (q_elems >= 16384u) {
                    pool_.parallel_for(q_total, [&](std::size_t b, std::size_t e) {
                        for (std::size_t qi = b; qi < e; ++qi) quant_one(qi);
                    });
                } else {
                    for (std::size_t qi = 0u; qi < q_total; ++qi) quant_one(qi);
                }
            }

            const std::size_t h4 = (H + 3u) >> 2u;
            pool_.parallel_for(static_cast<std::size_t>(M) * h4, [&](std::size_t b, std::size_t e) {
                for (std::size_t task = b; task < e; ++task) {
                    const uint32_t m = static_cast<uint32_t>(task / h4);
                    const uint32_t d0 = static_cast<uint32_t>((task % h4) << 2u);
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    const bool full4 = (d0 + 4u <= H);
                    for (uint32_t k = 0u; k < K_top; ++k) {
                        const std::size_t pi = static_cast<std::size_t>(m) * K_top + k;
                        const int32_t eid = ids_ptr[pi];
                        if (eid < 0) continue;
                        const float w = w_ptr[pi];
                        const uint8_t* d_e = dn_raw + static_cast<std::size_t>(eid) * dn_eb;
                        const float* af = act_ptr + pi * FF;
                        const BlockQ8_1* aq = act_q8_ptr ? (act_q8_ptr + pi * nb_ff) : nullptr;
                        if (full4) {
                            float o4[4];
                            dot_x4(p.down_dtype, af, aq, d_e, dn_rb, d0, FF, o4);
                            acc[0] += w * o4[0]; acc[1] += w * o4[1];
                            acc[2] += w * o4[2]; acc[3] += w * o4[3];
                        } else {
                            for (uint32_t d = d0; d < H; ++d) {
                                acc[d - d0] += w * vec_dot_quant_f32(p.down_dtype, af, d_e + static_cast<std::size_t>(d) * dn_rb, FF);
                            }
                        }
                    }
                    if (has_shexp) {
                        const float sw = sh_scale[m];
                        const float* sh_af = sh_act_ptr + static_cast<std::size_t>(m) * SFF;
                        const BlockQ8_1* sh_aq = sh_act_q8_ptr ? (sh_act_q8_ptr + static_cast<std::size_t>(m) * nb_sff) : nullptr;
                        if (full4) {
                            float o4[4];
                            dot_x4(sh_dt, sh_af, sh_aq, sh_dn_raw, sh_rb_ff, d0, SFF, o4);
                            acc[0] += sw * o4[0]; acc[1] += sw * o4[1];
                            acc[2] += sw * o4[2]; acc[3] += sw * o4[3];
                        } else {
                            for (uint32_t d = d0; d < H; ++d) {
                                acc[d - d0] += sw * vec_dot_quant_f32(sh_dt, sh_af, sh_dn_raw + static_cast<std::size_t>(d) * sh_rb_ff, SFF);
                            }
                        }
                    }
                    float* od = out_f32 + static_cast<std::size_t>(m) * H + d0;
                    const uint32_t rem = std::min<uint32_t>(4u, H - d0);
                    for (uint32_t j = 0u; j < rem; ++j) od[j] += acc[j];
                }
            });
            return Status::ok();
        }

        // Prefill path (M > 4): group tokens by expert in a zero-alloc thread_local CSR
        // so each active expert's weights are read ONCE from RAM with zero per-layer heap churn!
        struct TokW { uint32_t tok; float w; };
        static thread_local std::vector<uint32_t> tl_exp_cnt;
        static thread_local std::vector<uint32_t> tl_exp_off;
        static thread_local std::vector<uint32_t> tl_exp_cur;
        static thread_local std::vector<TokW>     tl_exp_toks;
        static thread_local std::vector<uint32_t> tl_active_eids;

        tl_exp_cnt.assign(E, 0u);
        for (std::size_t pi = 0u; pi < n_pairs; ++pi) {
            const int32_t eid = tl_ids[pi];
            if (eid >= 0 && static_cast<uint32_t>(eid) < E) {
                ++tl_exp_cnt[static_cast<uint32_t>(eid)];
            }
        }
        tl_exp_off.resize(static_cast<std::size_t>(E) + 1u);
        tl_active_eids.clear();
        uint32_t csr_tot = 0u;
        for (uint32_t e = 0u; e < E; ++e) {
            tl_exp_off[e] = csr_tot;
            const uint32_t c = tl_exp_cnt[e];
            if (c > 0u) tl_active_eids.push_back(e);
            csr_tot += c;
        }
        tl_exp_off[E] = csr_tot;
        tl_exp_cur.assign(tl_exp_off.begin(), tl_exp_off.begin() + E);
        tl_exp_toks.resize(csr_tot);
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t k = 0u; k < K_top; ++k) {
                const std::size_t pi = static_cast<std::size_t>(m) * K_top + k;
                const int32_t eid = tl_ids[pi];
                if (eid < 0 || static_cast<uint32_t>(eid) >= E) continue;
                const uint32_t ue = static_cast<uint32_t>(eid);
                tl_exp_toks[tl_exp_cur[ue]++] = {m, tl_w[pi]};
            }
        }

        // LPT ordering (heaviest experts first) paired with strict 1-expert atomic work stealing
        // prevents multi-heavy-expert static chunk clumping on Thread 0!
        std::sort(tl_active_eids.begin(), tl_active_eids.end(), [&](uint32_t a, uint32_t b) {
            return tl_exp_cnt[a] > tl_exp_cnt[b];
        });

        const uint32_t mb_s1 = (x_q8_all != nullptr)
            ? std::min(q8_1_mx4_max_m(p.up_dtype, H),
                       p.non_gated ? 16u : q8_1_mx4_max_m(p.gate_dtype, H))
            : 0u;
        const uint32_t mb_s2 = s2_need_q8 ? q8_1_mx4_max_m(p.down_dtype, FF) : 0u;

        const std::size_t n_active = tl_active_eids.size();
        const uint32_t* active_eids_p = tl_active_eids.data();
        const uint32_t* exp_off_p     = tl_exp_off.data();
        const uint32_t* exp_cnt_p     = tl_exp_cnt.data();
        const TokW*     exp_toks_p    = tl_exp_toks.data();
        const std::size_t n_workers = std::min(n_active, pool_.num_threads());
        const std::size_t mh_elems = static_cast<std::size_t>(M) * H;
        // Lock-free per-worker accumulators when total footprint fits comfortably in L3 (<= 16 MiB):
        // eliminates per-expert mutex locks and intermediate local_o copy traffic!
        const bool use_lockfree_accum = (n_workers > 1u) && (n_workers * mh_elems * sizeof(float) <= (16u << 20u));
        static thread_local std::vector<float> tl_worker_accum;
        if (use_lockfree_accum && tl_worker_accum.size() < n_workers * mh_elems) {
            tl_worker_accum.resize(n_workers * mh_elems);
        }
        float* worker_accum_all = use_lockfree_accum ? tl_worker_accum.data() : nullptr;

        std::atomic<std::size_t> next_exp{0u};
        std::mutex merge_mu;
        pool_.parallel_for_static(n_workers, [&](std::size_t wid, std::size_t) {
            static thread_local std::vector<float> act_buf;
            static thread_local std::vector<BlockQ8_1> act_q8_buf;
            static thread_local std::vector<float> local_o;
            float* my_accum = use_lockfree_accum ? (worker_accum_all + wid * mh_elems) : nullptr;
            if (my_accum) std::memset(my_accum, 0, mh_elems * sizeof(float));
            while (true) {
                const std::size_t idx = next_exp.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= n_active) break;
                const uint32_t eid = active_eids_p[idx];
                const TokW* toks = exp_toks_p + exp_off_p[eid];
                const std::size_t nt = exp_cnt_p[eid];
                if (act_buf.size() < nt * FF) act_buf.resize(nt * FF);
                if (s2_need_q8 && act_q8_buf.size() < nt * nb_ff) act_q8_buf.resize(nt * nb_ff);
                if (!use_lockfree_accum && local_o.size() < nt * H) local_o.resize(nt * H);

                const uint8_t* u_e = up_raw + static_cast<std::size_t>(eid) * up_eb;
                const uint8_t* g_e = p.non_gated ? nullptr : (gt_raw + static_cast<std::size_t>(eid) * gt_eb);
                const uint8_t* d_e = dn_raw + static_cast<std::size_t>(eid) * dn_eb;

                // Stage 1: Gate + Up + Act (unified mx4 weight reuse up to 16 tokens across quant dtypes when nt >= 2!)
                uint32_t r0 = 0u;
                if (mb_s1 > 0u && nt >= 2u) {
                    for (; r0 + 4u <= FF; r0 += 4u) {
                        const uint8_t* u0 = u_e + static_cast<std::size_t>(r0) * up_rb;
                        const uint8_t* g0 = p.non_gated ? nullptr : (g_e + static_cast<std::size_t>(r0) * gt_rb);
                        for (std::size_t tb = 0u; tb < nt; tb += mb_s1) {
                            const uint32_t mc = static_cast<uint32_t>(std::min<std::size_t>(mb_s1, nt - tb));
                            const BlockQ8_1* arows[16];
                            for (uint32_t j = 0u; j < mc; ++j) {
                                arows[j] = x_q8_all + static_cast<std::size_t>(toks[tb + j].tok) * nb_h;
                            }
                            float umx[16][4];
                            vec_dot_q8_1_quant_mx4_simd(p.up_dtype, arows, mc, u0, u0 + up_rb, u0 + 2u * up_rb, u0 + 3u * up_rb, H, umx);
                            if (p.non_gated) {
                                for (uint32_t j = 0u; j < mc; ++j) {
                                    float* dst = act_buf.data() + (tb + j) * FF + r0;
                                    for (int c = 0; c < 4; ++c) dst[c] = apply_nongated(umx[j][c]);
                                }
                            } else {
                                float gmx[16][4];
                                vec_dot_q8_1_quant_mx4_simd(p.gate_dtype, arows, mc, g0, g0 + gt_rb, g0 + 2u * gt_rb, g0 + 3u * gt_rb, H, gmx);
                                for (uint32_t j = 0u; j < mc; ++j) {
                                    cpu::fast_silu_mul_x4(gmx[j], umx[j], act_buf.data() + (tb + j) * FF + r0, p.gelu);
                                }
                            }
                        }
                    }
                } else {
                    for (; r0 + 4u <= FF; r0 += 4u) {
                        for (std::size_t ti = 0u; ti < nt; ++ti) {
                            const uint32_t m = toks[ti].tok;
                            const float* af = x_f32 + static_cast<std::size_t>(m) * H;
                            const BlockQ8_1* aq = x_q8_all ? (x_q8_all + static_cast<std::size_t>(m) * nb_h) : nullptr;
                            float u4[4];
                            dot_x4(p.up_dtype, af, aq, u_e, up_rb, r0, H, u4);
                            float* dst = act_buf.data() + ti * FF + r0;
                            if (p.non_gated) {
                                for (int c = 0; c < 4; ++c) dst[c] = apply_nongated(u4[c]);
                            } else {
                                float g4[4];
                                dot_x4(p.gate_dtype, af, aq, g_e, gt_rb, r0, H, g4);
                                cpu::fast_silu_mul_x4(g4, u4, dst, p.gelu);
                            }
                        }
                    }
                }
                for (; r0 < FF; ++r0) {
                    for (std::size_t ti = 0u; ti < nt; ++ti) {
                        const float* af = x_f32 + static_cast<std::size_t>(toks[ti].tok) * H;
                        const float uv = vec_dot_quant_f32(p.up_dtype, af, u_e + static_cast<std::size_t>(r0) * up_rb, H);
                        act_buf[ti * FF + r0] = p.non_gated
                            ? apply_nongated(uv)
                            : apply_gated(vec_dot_quant_f32(p.gate_dtype, af, g_e + static_cast<std::size_t>(r0) * gt_rb, H), uv);
                    }
                }

                if (s2_need_q8) {
                    for (std::size_t ti = 0u; ti < nt; ++ti) {
                        quantize_row_q8_1(act_buf.data() + ti * FF, act_q8_buf.data() + ti * nb_ff, FF);
                    }
                }

                // Stage 2: Down projection with unified mx4 weight reuse up to 16 tokens across all nt tokens!
                uint32_t d0 = 0u;
                if (mb_s2 > 0u && nt >= 2u) {
                    for (; d0 + 4u <= H; d0 += 4u) {
                        const uint8_t* p0 = d_e + static_cast<std::size_t>(d0) * dn_rb;
                        for (std::size_t tb = 0u; tb < nt; tb += mb_s2) {
                            const uint32_t mc = static_cast<uint32_t>(std::min<std::size_t>(mb_s2, nt - tb));
                            const BlockQ8_1* arows[16];
                            for (uint32_t j = 0u; j < mc; ++j) arows[j] = act_q8_buf.data() + (tb + j) * nb_ff;
                            float omx[16][4];
                            vec_dot_q8_1_quant_mx4_simd(p.down_dtype, arows, mc, p0, p0 + dn_rb, p0 + 2u * dn_rb, p0 + 3u * dn_rb, FF, omx);
                            if (my_accum) {
                                for (uint32_t j = 0u; j < mc; ++j) {
                                    const float w = toks[tb + j].w;
                                    float* dst = my_accum + static_cast<std::size_t>(toks[tb + j].tok) * H + d0;
                                    for (int c = 0; c < 4; ++c) dst[c] += omx[j][c] * w;
                                }
                            } else {
                                for (uint32_t j = 0u; j < mc; ++j) {
                                    const float w = toks[tb + j].w;
                                    float* dst = local_o.data() + (tb + j) * H + d0;
                                    for (int c = 0; c < 4; ++c) dst[c] = omx[j][c] * w;
                                }
                            }
                        }
                    }
                } else {
                    for (; d0 + 4u <= H; d0 += 4u) {
                        for (std::size_t ti = 0u; ti < nt; ++ti) {
                            const float* af = act_buf.data() + ti * FF;
                            const BlockQ8_1* aq = s2_need_q8 ? (act_q8_buf.data() + ti * nb_ff) : nullptr;
                            float o4[4];
                            dot_x4(p.down_dtype, af, aq, d_e, dn_rb, d0, FF, o4);
                            const float w = toks[ti].w;
                            if (my_accum) {
                                float* dst = my_accum + static_cast<std::size_t>(toks[ti].tok) * H + d0;
                                for (int c = 0; c < 4; ++c) dst[c] += o4[c] * w;
                            } else {
                                float* dst = local_o.data() + ti * H + d0;
                                for (int c = 0; c < 4; ++c) dst[c] = o4[c] * w;
                            }
                        }
                    }
                }
                for (; d0 < H; ++d0) {
                    for (std::size_t ti = 0u; ti < nt; ++ti) {
                        const float v = vec_dot_quant_f32(p.down_dtype, act_buf.data() + ti * FF, d_e + static_cast<std::size_t>(d0) * dn_rb, FF);
                        if (my_accum) my_accum[static_cast<std::size_t>(toks[ti].tok) * H + d0] += v * toks[ti].w;
                        else          local_o[ti * H + d0] = v * toks[ti].w;
                    }
                }

                if (!my_accum) {
                    std::lock_guard<std::mutex> lk(merge_mu);
                    for (std::size_t ti = 0u; ti < nt; ++ti) {
                        float* gdst = out_f32 + static_cast<std::size_t>(toks[ti].tok) * H;
                        const float* lsrc = local_o.data() + ti * H;
                        for (uint32_t d = 0u; d < H; ++d) gdst[d] += lsrc[d];
                    }
                }
            }
        });
        if (use_lockfree_accum) {
            pool_.parallel_for(M, [&](std::size_t b, std::size_t e) {
                for (std::size_t m = b; m < e; ++m) {
                    float* gdst = out_f32 + m * H;
                    for (std::size_t wid = 0u; wid < n_workers; ++wid) {
                        const float* src = worker_accum_all + wid * mh_elems + m * H;
                        for (uint32_t d = 0u; d < H; ++d) gdst[d] += src[d];
                    }
                }
            });
        }
        return Status::ok();
    }

    Status op_inkling2_attn_res_mix(Stream&, const Buffer* const* states, uint32_t n_states,
                                    const Buffer& query, Buffer& out,
                                    uint32_t M, uint32_t n_queries, uint32_t H, float eps) override {
        if (M == 0u || n_queries == 0u || H == 0u || n_states == 0u) {
            return Status::invalid_argument("cpu op_inkling2_attn_res_mix invalid shape");
        }
        const auto* qp = static_cast<const float*>(query.host_ptr());
        auto* op = static_cast<float*>(out.host_ptr());
        const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
        pool_.parallel_for(static_cast<std::size_t>(M) * n_queries, [&](std::size_t begin, std::size_t end) {
            std::vector<float> inv_rms(n_states);
            std::vector<float> probs(n_states);
            for (std::size_t idx = begin; idx < end; ++idx) {
                const uint32_t q = static_cast<uint32_t>(idx / M);
                const uint32_t t = static_cast<uint32_t>(idx % M);
                const float* qrow = qp + static_cast<std::size_t>(q) * H;
                float mx = -3.402823466e+38f;
                for (uint32_t i = 0u; i < n_states; ++i) {
                    const float* srow = static_cast<const float*>(states[i]->host_ptr()) + static_cast<std::size_t>(t) * H;
                    float ss = 0.0f;
                    float dot = 0.0f;
                    for (uint32_t d = 0u; d < H; ++d) {
                        const float x = srow[d];
                        ss += x * x;
                        dot += x * qrow[d];
                    }
                    const float ir = 1.0f / std::sqrt(ss / static_cast<float>(H) + eps);
                    inv_rms[i] = ir;
                    const float sc = dot * ir * inv_sqrt_h;
                    probs[i] = sc;
                    if (sc > mx) mx = sc;
                }
                float sum = 0.0f;
                for (uint32_t i = 0u; i < n_states; ++i) {
                    probs[i] = std::exp(probs[i] - mx);
                    sum += probs[i];
                }
                const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                for (uint32_t i = 0u; i < n_states; ++i) probs[i] *= inv_sum * inv_rms[i];

                float* dst = op + (static_cast<std::size_t>(q) * M + t) * H;
                std::memset(dst, 0, static_cast<std::size_t>(H) * sizeof(float));
                for (uint32_t i = 0u; i < n_states; ++i) {
                    const float* srow = static_cast<const float*>(states[i]->host_ptr()) + static_cast<std::size_t>(t) * H;
                    const float w = probs[i];
                    for (uint32_t d = 0u; d < H; ++d) dst[d] += w * srow[d];
                }
            }
        });
        return Status::ok();
    }

    Status op_inkling2_sconv_res(Stream&, const Buffer& x, const Buffer& taps,
                                 const Buffer* dyn_taps, Buffer& state, Buffer& out,
                                 uint32_t M, uint32_t C, uint32_t n_heads, uint32_t kconv,
                                 bool advance_state) override {
        if (M == 0u || C == 0u || kconv == 0u || kconv > 8u) {
            return Status::invalid_argument("cpu op_inkling2_sconv_res invalid shape");
        }
        const auto* xp = static_cast<const float*>(x.host_ptr());
        const auto* tp = static_cast<const float*>(taps.host_ptr());
        const auto* dp = dyn_taps ? static_cast<const float*>(dyn_taps->host_ptr()) : nullptr;
        auto* sp_buf = static_cast<float*>(state.host_ptr());
        auto* op = static_cast<float*>(out.host_ptr());
        const uint32_t km1 = kconv - 1u;
        const uint32_t head_dim = (n_heads > 0u) ? (C / n_heads) : C;
        const float inv_norm = 1.0f / std::sqrt(static_cast<float>((dp ? 2u : 1u) * kconv + 1u));

        pool_.parallel_for(C, [&](std::size_t begin, std::size_t end) {
            float hist[8];
            float st_taps[8];
            for (std::size_t c = begin; c < end; ++c) {
                const uint32_t h = (head_dim > 0u) ? static_cast<uint32_t>(c / head_dim) : 0u;
                for (uint32_t s = 0u; s < km1; ++s) hist[s] = sp_buf[static_cast<std::size_t>(s) * C + c];
                for (uint32_t lag = 0u; lag < kconv; ++lag) st_taps[lag] = tp[static_cast<std::size_t>(lag) * C + c];
                for (uint32_t t = 0u; t < M; ++t) {
                    const float xt = xp[static_cast<std::size_t>(t) * C + c];
                    const float* dt_row = dp ? (dp + (static_cast<std::size_t>(t) * n_heads + h) * kconv) : nullptr;
                    float acc = 0.0f;
                    for (uint32_t lag = 0u; lag < kconv; ++lag) {
                        const float xs = (lag == 0u) ? xt : hist[km1 - lag];
                        const float w = st_taps[lag] + (dt_row ? dt_row[lag] : 0.0f);
                        acc += xs * w;
                    }
                    op[static_cast<std::size_t>(t) * C + c] = (xt + acc) * inv_norm;
                    if (km1 > 0u) {
                        for (uint32_t s = 0u; s + 1u < km1; ++s) hist[s] = hist[s + 1u];
                        hist[km1 - 1u] = xt;
                    }
                }
                if (advance_state && km1 > 0u) {
                    for (uint32_t s = 0u; s < km1; ++s) sp_buf[static_cast<std::size_t>(s) * C + c] = hist[s];
                }
            }
        });
        return Status::ok();
    }

    Status op_inkling2_l2clip_vnorm_kv_store(Stream&,
                                             Buffer& q, const Buffer& q_scale,
                                             const Buffer& k_src, const Buffer& v_src,
                                             Buffer& r, const Buffer& r_scale,
                                             Buffer& k_dst, Buffer& v_dst,
                                             uint32_t M, uint32_t pos_offset,
                                             uint32_t nh, uint32_t nkv, uint32_t hd, uint32_t d_rel,
                                             float qk_clip, float rel_clip,
                                             float log_n_floor, float log_alpha, float eps,
                                             KVDType kv_dtype) override {
        if (M == 0u || nh == 0u || nkv == 0u || hd == 0u) {
            return Status::invalid_argument("cpu op_inkling2_l2clip_vnorm_kv_store invalid shape");
        }
        auto* qp = static_cast<float*>(q.host_ptr());
        const auto* qsc = q_scale.size_bytes() ? static_cast<const float*>(q_scale.host_ptr()) : nullptr;
        const auto* ksp = static_cast<const float*>(k_src.host_ptr());
        const auto* vsp = static_cast<const float*>(v_src.host_ptr());
        auto* rp = (d_rel > 0u && r.size_bytes()) ? static_cast<float*>(r.host_ptr()) : nullptr;
        const auto* rsc = (d_rel > 0u && r_scale.size_bytes()) ? static_cast<const float*>(r_scale.host_ptr()) : nullptr;
        auto* kdp = static_cast<uint8_t*>(k_dst.host_ptr());
        auto* vdp = static_cast<uint8_t*>(v_dst.host_ptr());
        const std::size_t h_stride = kv_head_stride_bytes(kv_dtype, hd);

        pool_.parallel_for(M, [&](std::size_t begin, std::size_t end) {
            std::vector<float> tmp(hd);
            for (std::size_t tok = begin; tok < end; ++tok) {
                const uint32_t dst_pos = pos_offset + static_cast<uint32_t>(tok);
                float tau = 1.0f;
                if (log_n_floor > 0.0f && log_alpha != 0.0f) {
                    const float ratio = static_cast<float>(dst_pos + 1u) / log_n_floor;
                    if (ratio > 1.0f) tau = 1.0f + log_alpha * std::log(ratio);
                }
                for (uint32_t h = 0u; h < nh; ++h) {
                    float* qh = qp + (tok * nh + h) * hd;
                    const float* qsc_row = qsc ? (qsc + static_cast<std::size_t>(h) * hd) : nullptr;
                    float ss = 0.0f;
                    for (uint32_t d = 0u; d < hd; ++d) {
                        const float v = qh[d] * (qsc_row ? qsc_row[d] : 1.0f);
                        qh[d] = v;
                        ss += v * v;
                    }
                    float mult = tau;
                    if (qk_clip > 0.0f) {
                        const float cf = std::min(1.0f, std::max(0.0f, qk_clip / (std::sqrt(ss) + 1e-6f)));
                        mult *= cf;
                    }
                    for (uint32_t d = 0u; d < hd; ++d) qh[d] *= mult;

                    if (rp) {
                        float* rh = rp + (tok * nh + h) * d_rel;
                        const float* rsc_row = rsc ? (rsc + static_cast<std::size_t>(h) * d_rel) : nullptr;
                        float rss = 0.0f;
                        for (uint32_t d = 0u; d < d_rel; ++d) {
                            const float v = rh[d] * (rsc_row ? rsc_row[d] : 1.0f);
                            rh[d] = v;
                            rss += v * v;
                        }
                        float rmult = tau;
                        if (rel_clip > 0.0f) {
                            const float cf = std::min(1.0f, std::max(0.0f, rel_clip / (std::sqrt(rss) + 1e-6f)));
                            rmult *= cf;
                        }
                        for (uint32_t d = 0u; d < d_rel; ++d) rh[d] *= rmult;
                    }
                }
                for (uint32_t kvh = 0u; kvh < nkv; ++kvh) {
                    const float* kh = ksp + (tok * nkv + kvh) * hd;
                    float kss = 0.0f;
                    for (uint32_t d = 0u; d < hd; ++d) {
                        tmp[d] = kh[d];
                        kss += kh[d] * kh[d];
                    }
                    if (qk_clip > 0.0f) {
                        const float cf = std::min(1.0f, std::max(0.0f, qk_clip / (std::sqrt(kss) + 1e-6f)));
                        for (uint32_t d = 0u; d < hd; ++d) tmp[d] *= cf;
                    }
                    kv_encode_heads(kv_dtype, tmp.data(),
                                    kdp + (static_cast<std::size_t>(dst_pos) * nkv + kvh) * h_stride, 1u, hd);

                    const float* vh = vsp + (tok * nkv + kvh) * hd;
                    float vss = 0.0f;
                    for (uint32_t d = 0u; d < hd; ++d) vss += vh[d] * vh[d];
                    const float inv_rms = 1.0f / std::sqrt(vss / static_cast<float>(hd) + eps);
                    for (uint32_t d = 0u; d < hd; ++d) tmp[d] = vh[d] * inv_rms;
                    kv_encode_heads(kv_dtype, tmp.data(),
                                    vdp + (static_cast<std::size_t>(dst_pos) * nkv + kvh) * h_stride, 1u, hd);
                }
            }
        });
        return Status::ok();
    }

    Status op_inkling2_attn_rel_sink(Stream&, const Buffer& q,
                                     const Buffer& k_cache, const Buffer& v_cache,
                                     const Buffer& r, const Buffer& rel_proj,
                                     const Buffer& sink, const Buffer& gate, Buffer& out,
                                     uint32_t M, uint32_t seq_kv, uint32_t pos_offset,
                                     uint32_t nh, uint32_t nkv, uint32_t hd, uint32_t d_rel,
                                     uint32_t extent, uint32_t window, KVDType kv_dtype) override {
        if (M == 0u || nh == 0u || nkv == 0u || hd == 0u) {
            return Status::invalid_argument("cpu op_inkling2_attn_rel_sink invalid shape");
        }
        const auto* qp = static_cast<const float*>(q.host_ptr());
        const auto* kcp = static_cast<const uint8_t*>(k_cache.host_ptr());
        const auto* vcp = static_cast<const uint8_t*>(v_cache.host_ptr());
        const auto* rp = (d_rel > 0u && r.size_bytes()) ? static_cast<const float*>(r.host_ptr()) : nullptr;
        const auto* relp = (d_rel > 0u && rel_proj.size_bytes()) ? static_cast<const float*>(rel_proj.host_ptr()) : nullptr;
        const auto* sinkp = sink.size_bytes() ? static_cast<const float*>(sink.host_ptr()) : nullptr;
        const auto* gatep = gate.size_bytes() ? static_cast<const float*>(gate.host_ptr()) : nullptr;
        auto* op = static_cast<float*>(out.host_ptr());

        const uint32_t gqa = nh / nkv;
        const std::size_t h_stride = kv_head_stride_bytes(kv_dtype, hd);
        const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(hd));

        pool_.parallel_for(static_cast<std::size_t>(M) * nh, [&](std::size_t begin, std::size_t end) {
            std::vector<float> ktmp(hd);
            std::vector<float> vtmp(hd);
            std::vector<float> oacc(hd);
            for (std::size_t idx = begin; idx < end; ++idx) {
                const uint32_t tq = static_cast<uint32_t>(idx / nh);
                const uint32_t h  = static_cast<uint32_t>(idx % nh);
                const uint32_t kvh = h / gqa;
                const uint32_t pos_q = pos_offset + tq;
                const uint32_t max_kv = std::min(seq_kv, pos_q + 1u);
                const uint32_t min_kv = (window > 0u && max_kv > window) ? (max_kv - window) : 0u;
                const float* qh = qp + (static_cast<std::size_t>(tq) * nh + h) * hd;
                const float* rh = rp ? (rp + (static_cast<std::size_t>(tq) * nh + h) * d_rel) : nullptr;

                std::fill(oacc.begin(), oacc.end(), 0.0f);
                float w_max = sinkp ? sinkp[static_cast<std::size_t>(tq) * nh + h] : -3.402823466e+38f;
                float w_sum = sinkp ? 1.0f : 0.0f;

                for (uint32_t j = min_kv; j < max_kv; ++j) {
                    kv_decode_head(kv_dtype, kcp + (static_cast<std::size_t>(j) * nkv + kvh) * h_stride,
                                   ktmp.data(), hd, true);
                    float dot = 0.0f;
                    for (uint32_t d = 0u; d < hd; ++d) dot += qh[d] * ktmp[d];
                    float bias = 0.0f;
                    const uint32_t dist = pos_q - j;
                    if (relp && rh && dist < extent) {
                        const float* pr = relp + static_cast<std::size_t>(dist) * d_rel;
                        for (uint32_t dr = 0u; dr < d_rel; ++dr) bias += rh[dr] * pr[dr];
                    }
                    const float score = dot * inv_sqrt_hd + bias;
                    const float m_new = std::max(w_max, score);
                    const float alpha = (w_max > -1.0e30f) ? std::exp(w_max - m_new) : 0.0f;
                    const float p = std::exp(score - m_new);
                    w_sum = w_sum * alpha + p;
                    w_max = m_new;

                    kv_decode_head(kv_dtype, vcp + (static_cast<std::size_t>(j) * nkv + kvh) * h_stride,
                                   vtmp.data(), hd, true);
                    for (uint32_t d = 0u; d < hd; ++d) oacc[d] = oacc[d] * alpha + p * vtmp[d];
                }
                const float inv_s = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
                const float* gh = gatep ? (gatep + (static_cast<std::size_t>(tq) * nh + h) * hd) : nullptr;
                float* oh = op + (static_cast<std::size_t>(tq) * nh + h) * hd;
                for (uint32_t d = 0u; d < hd; ++d) {
                    float v = oacc[d] * inv_s;
                    if (gh) v *= 1.0f / (1.0f + std::exp(-gh[d]));
                    oh[d] = v;
                }
            }
        });
        return Status::ok();
    }

    Status op_inkling2_rms_concat(Stream&, const Buffer& x, const Buffer& msg,
                                  Buffer& out, uint32_t M, uint32_t H, float eps) override {
        if (M == 0u || H == 0u) return Status::ok();
        const auto* xp = static_cast<const float*>(x.host_ptr());
        const auto* mp = static_cast<const float*>(msg.host_ptr());
        auto* op = static_cast<float*>(out.host_ptr());
        pool_.parallel_for(M, [&](std::size_t begin, std::size_t end) {
            for (std::size_t t = begin; t < end; ++t) {
                const float* xr = xp + t * H;
                const float* mr = mp + t * H;
                float* dst = op + t * (2u * H);
                float sx = 0.0f, sm = 0.0f;
                for (uint32_t d = 0u; d < H; ++d) {
                    sx += xr[d] * xr[d];
                    sm += mr[d] * mr[d];
                }
                const float irx = 1.0f / std::sqrt(sx / static_cast<float>(H) + eps);
                const float irm = 1.0f / std::sqrt(sm / static_cast<float>(H) + eps);
                for (uint32_t d = 0u; d < H; ++d) {
                    dst[d] = xr[d] * irx;
                    dst[H + d] = mr[d] * irm;
                }
            }
        });
        return Status::ok();
    }

    Status op_inkling2_controller_blend(Stream&, const Buffer& x, const Buffer& msg,
                                        const Buffer& forget_in, const Buffer& gain_in,
                                        Buffer& out, uint32_t M, uint32_t H) override {
        const std::size_t count = static_cast<std::size_t>(M) * H;
        if (count == 0u) return Status::ok();
        const auto* xp = static_cast<const float*>(x.host_ptr());
        const auto* mp = static_cast<const float*>(msg.host_ptr());
        const auto* fp = static_cast<const float*>(forget_in.host_ptr());
        const auto* gp = static_cast<const float*>(gain_in.host_ptr());
        auto* op = static_cast<float*>(out.host_ptr());
        pool_.parallel_for(count, [&](std::size_t begin, std::size_t end) {
            for (std::size_t i = begin; i < end; ++i) {
                const float xv = xp[i];
                const float mv = mp[i];
                op[i] = xv - std::tanh(fp[i]) * xv + std::tanh(gp[i]) * mv;
            }
        });
        return Status::ok();
    }

    Status op_inkling2_situ_mul(Stream&, const Buffer& gate, const Buffer& up,
                                Buffer& out, std::size_t count,
                                float gate_cap, float up_cap) override {
        if (count == 0u) return Status::ok();
        const auto* gp = static_cast<const float*>(gate.host_ptr());
        const auto* up_p = static_cast<const float*>(up.host_ptr());
        auto* op = static_cast<float*>(out.host_ptr());
        pool_.parallel_for(count, [&](std::size_t begin, std::size_t end) {
            for (std::size_t i = begin; i < end; ++i) {
                const float g = gp[i];
                const float u = up_p[i];
                const float gc = (gate_cap > 0.0f) ? (gate_cap * std::tanh(g / gate_cap)) : g;
                const float a  = gc / (1.0f + std::exp(-g));
                const float uc = (up_cap > 0.0f) ? (up_cap * std::tanh(u / up_cap)) : u;
                op[i] = a * uc;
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
