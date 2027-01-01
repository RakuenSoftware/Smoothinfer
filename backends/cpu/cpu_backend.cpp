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
                                 QuantBit::W8A8_NATIVE |
                                 QuantBit::AllGgml;
        info_.extra_info = "simd=" + features_.flags_summary +
                           " threads=" + std::to_string(pool_.num_threads());
    }

    const DeviceInfo& info() const noexcept override { return info_; }
    DeviceInfo& mutable_info() noexcept override { return info_; }
    QsBackendCaps qs_caps() const noexcept override {
        QsBackendCaps caps{};
        caps.has_avx2 = (features_.simd == cpu::SimdLevel::Avx2Fma || features_.simd == cpu::SimdLevel::Avx512F);
        caps.has_avx512 = (features_.simd == cpu::SimdLevel::Avx512F);
        caps.has_avx512_vnni = features_.has_avx512_vnni;
        caps.supports_packed_int4_kv = true;
        caps.supports_multiplane_gemm = caps.has_avx2;
        caps.max_act_planes = caps.has_avx2 ? 2u : 1u;
        const QsArithmetic arith = caps.has_avx512 ? QsArithmetic::CpuSimdAvx512
                                 : (caps.has_avx2 ? QsArithmetic::CpuSimdAvx2 : QsArithmetic::ScalarF32);
        caps.preferred_kv_arith = arith;
        caps.preferred_gemm_arith = arith;
        return caps;
    }
    void set_qs_policy(const QsPolicy& policy) noexcept override {
        if (qs_policy_.policy_id != policy.policy_id ||
            qs_policy_.act_levels != policy.act_levels) {
            cpu::invalidate_gemm_a_preq_cache();
        }
        qs_policy_ = policy;
    }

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
            if (!p.reuse_a_preq) cpu::invalidate_gemm_a_preq_cache();
            cpu::gemm_f32(pool_, features_.simd,
                          static_cast<const float*>(a.host_ptr()),
                          static_cast<const float*>(b.host_ptr()),
                          static_cast<float*>(c.host_ptr()), p);
        } else {
            if (!p.trans_b) {
                return Status::invalid_argument("cpu:0 quantized op_gemm requires trans_b=true");
            }
            if (p.b_dtype == DType::I8 && p.w8a8_act_mode != W8A8ActMode::None &&
                (!p.b_row_scales || !p.b_row_scales->host_ptr())) {
                return Status::invalid_argument("cpu:0 native W8A8 op_gemm requires host-accessible b_row_scales");
            }
            cpu::gemm_quant_f32(pool_, features_,
                                static_cast<const float*>(a.host_ptr()),
                                b.host_ptr(),
                                static_cast<float*>(c.host_ptr()), p, qs_policy_);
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
                                             M, FF, H, gate_dt, up_dt, gelu, qs_policy_)) {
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
                                    M, Q_dim, KV_dim, H, q_dt, k_dt, v_dt, qs_policy_)) {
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
        const std::size_t k_head_stride = kv_k_head_stride_bytes(p.kv_dtype, p.head_dim);
        const std::size_t v_head_stride = kv_v_head_stride_bytes(p.kv_dtype, p.head_dim);
        const std::size_t v_dst_off = static_cast<std::size_t>(p.dst_pos_offset) * p.n_kv_heads * v_head_stride;
        const uint32_t total_heads = p.seq_q * p.n_kv_heads;
        const auto* ks_p = static_cast<const float*>(k_src.host_ptr());
        const auto* vs_p = static_cast<const float*>(v_src.host_ptr());
        auto* vd_p = static_cast<uint8_t*>(v_dst.host_ptr()) + v_dst_off;
        if (kv_dtype_is_kpc(p.kv_dtype)) {
            auto* k_base = static_cast<uint8_t*>(k_dst.host_ptr());
            const uint32_t pg_beg = kv_kpc_tok_page(p.dst_pos_offset);
            const uint32_t pg_end = kv_kpc_tok_page(p.dst_pos_offset + p.seq_q - 1u) + 1u;
            const uint32_t n_pgs  = pg_end - pg_beg;
            if (n_pgs >= 2u) {
                pool_.parallel_for(n_pgs, [&](std::size_t pi0, std::size_t pi1) {
                    for (std::size_t pi = pi0; pi < pi1; ++pi) {
                        const uint32_t pg = pg_beg + static_cast<uint32_t>(pi);
                        const uint32_t pt0 = kv_kpc_page_t0(pg);
                        const uint32_t t_abs_beg = std::max(p.dst_pos_offset, pt0);
                        const uint32_t t_abs_end = std::min(p.dst_pos_offset + p.seq_q, pt0 + kv_kpc_page_len(pg));
                        if (t_abs_end <= t_abs_beg) continue;
                        const uint32_t ti = t_abs_beg - p.dst_pos_offset;
                        kv_store_kpc_pages(p.kv_dtype,
                                           ks_p + static_cast<std::size_t>(ti) * p.n_kv_heads * p.head_dim,
                                           k_base, t_abs_beg, t_abs_end - t_abs_beg, p.n_kv_heads, p.head_dim);
                    }
                });
            } else {
                kv_store_kpc_pages(p.kv_dtype, ks_p, k_base, p.dst_pos_offset, p.seq_q, p.n_kv_heads, p.head_dim);
            }
            if (total_heads >= 16u) {
                pool_.parallel_for(total_heads, [&](std::size_t begin, std::size_t end) {
                    kv_encode_v_heads(p.kv_dtype, vs_p + begin * p.head_dim, vd_p + begin * v_head_stride,
                                      static_cast<uint32_t>(end - begin), p.head_dim);
                });
            } else {
                kv_encode_v_heads(p.kv_dtype, vs_p, vd_p, total_heads, p.head_dim);
            }
            return Status::ok();
        }
        const std::size_t k_dst_off = static_cast<std::size_t>(p.dst_pos_offset) * p.n_kv_heads * k_head_stride;
        auto* kd_p = static_cast<uint8_t*>(k_dst.host_ptr()) + k_dst_off;
        if (total_heads >= 16u) {
            pool_.parallel_for(total_heads, [&](std::size_t begin, std::size_t end) {
                const uint32_t cnt = static_cast<uint32_t>(end - begin);
                kv_encode_k_heads(p.kv_dtype, ks_p + begin * p.head_dim, kd_p + begin * k_head_stride, cnt, p.head_dim);
                kv_encode_v_heads(p.kv_dtype, vs_p + begin * p.head_dim, vd_p + begin * v_head_stride, cnt, p.head_dim);
            });
        } else {
            kv_encode_k_heads(p.kv_dtype, ks_p, kd_p, total_heads, p.head_dim);
            kv_encode_v_heads(p.kv_dtype, vs_p, vd_p, total_heads, p.head_dim);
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
        return cpu::moe_fused_ffn_cpu(pool_, x, router_logits, gate_exps, up_exps, down_exps,
                                      out, p, shexp_gate, shexp_up, shexp_down,
                                      shexp_gate_inp, router_bias);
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
        const std::size_t k_stride = kv_k_head_stride_bytes(kv_dtype, hd);
        const std::size_t v_stride = kv_v_head_stride_bytes(kv_dtype, hd);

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
                    kv_encode_k_heads(kv_dtype, tmp.data(),
                                      kdp + (static_cast<std::size_t>(dst_pos) * nkv + kvh) * k_stride, 1u, hd);

                    const float* vh = vsp + (tok * nkv + kvh) * hd;
                    float vss = 0.0f;
                    for (uint32_t d = 0u; d < hd; ++d) vss += vh[d] * vh[d];
                    const float inv_rms = 1.0f / std::sqrt(vss / static_cast<float>(hd) + eps);
                    for (uint32_t d = 0u; d < hd; ++d) tmp[d] = vh[d] * inv_rms;
                    kv_encode_v_heads(kv_dtype, tmp.data(),
                                      vdp + (static_cast<std::size_t>(dst_pos) * nkv + kvh) * v_stride, 1u, hd);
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
        const std::size_t k_stride = kv_k_head_stride_bytes(kv_dtype, hd);
        const std::size_t v_stride = kv_v_head_stride_bytes(kv_dtype, hd);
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

                const bool is_fp_micro = kv_dtype_is_fp_micro(kv_dtype) && kv_dtype != KVDType::F16_NVFP4 && !kv_dtype_is_qs_int(kv_dtype) && (hd & 15u) == 0u;
                // Direct zero-FP16/FP32-dequant helper for FP8/MXFP8/MXFP4/NVFP4/Q8_NVFP4 Inkling2 attention
                auto decode_blk16_s16 = [&](KVDType eff_dt, const uint8_t* ptr, uint32_t b, int16_t out16[16], float& b_sc) {
                    static constexpr int16_t kE2m1[16] = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12};
                    const uint32_t sc_b16 = (((hd + 15u) >> 4u) + 3u) & ~3u;
                    const uint32_t sc_b32 = (((hd + 31u) >> 5u) + 3u) & ~3u;
                    float h_sc = 1.0f;
                    if (eff_dt == KVDType::I8) {
                        std::memcpy(&h_sc, ptr, sizeof(float));
                        b_sc = h_sc;
                        const auto* p16 = reinterpret_cast<const int8_t*>(ptr + 4u + b * 16u);
                        for (int i = 0; i < 16; ++i) out16[i] = static_cast<int16_t>(p16[i]);
                        return;
                    }
                    if (eff_dt == KVDType::Q8_NVFP4) {
                        const uint32_t sc_b32_f16 = ((((hd + 31u) >> 5u) * 2u) + 3u) & ~3u;
                        uint16_t sc_h = 0u;
                        std::memcpy(&sc_h, ptr + (b >> 1u) * 2u, sizeof(uint16_t));
                        b_sc = f16_to_f32(sc_h);
                        const auto* p16 = reinterpret_cast<const int8_t*>(ptr + sc_b32_f16 + b * 16u);
                        for (int i = 0; i < 16; ++i) out16[i] = static_cast<int16_t>(p16[i]);
                        return;
                    }
                    if (eff_dt == KVDType::NVFP4 || eff_dt == KVDType::FP8) {
                        std::memcpy(&h_sc, ptr, sizeof(float));
                        if (eff_dt == KVDType::NVFP4) h_sc *= 0.5f;
                    } else if (eff_dt == KVDType::MXFP4) {
                        h_sc = 0.5f;
                    }
                    if (eff_dt == KVDType::NVFP4) {
                        b_sc = h_sc * fp8_e4m3_to_f32(ptr[4u + b] & 0x7Fu);
                        const uint8_t* p8 = ptr + 4u + sc_b16 + b * 8u;
                        for (int i = 0; i < 8; ++i) {
                            out16[2 * i + 0] = kE2m1[p8[i] & 0x0Fu];
                            out16[2 * i + 1] = kE2m1[(p8[i] >> 4u) & 0x0Fu];
                        }
                    } else if (eff_dt == KVDType::MXFP4) {
                        b_sc = h_sc * ue8m0_to_f32(ptr[b >> 1u]);
                        const uint8_t* p8 = ptr + sc_b32 + b * 8u;
                        for (int i = 0; i < 8; ++i) {
                            out16[2 * i + 0] = kE2m1[p8[i] & 0x0Fu];
                            out16[2 * i + 1] = kE2m1[(p8[i] >> 4u) & 0x0Fu];
                        }
                    } else {
                        const uint8_t* p16 = ptr + ((eff_dt == KVDType::FP8) ? 4u : sc_b32) + b * 16u;
                        uint32_t emax = 1u;
                        for (int i = 0; i < 16; ++i) {
                            const uint32_t e = (p16[i] >> 3u) & 0x0Fu;
                            if (e > emax) emax = e;
                        }
                        const float pow2_sc = std::ldexp(1.0f, static_cast<int>(emax) - 13);
                        b_sc = h_sc * ((eff_dt == KVDType::MXFP8) ? ue8m0_to_f32(ptr[b >> 1u]) : 1.0f) * pow2_sc;
                        for (int i = 0; i < 16; ++i) {
                            const uint32_t u = p16[i];
                            const uint32_t e = (u >> 3u) & 0x0Fu;
                            const uint32_t m = u & 7u;
                            const uint32_t sig = (e > 0u) ? (8u | m) : m;
                            const uint32_t sh  = emax - ((e > 0u) ? e : 1u);
                            const int32_t mag  = static_cast<int32_t>(((sig << 3u) + ((1u << sh) >> 1u)) >> sh);
                            out16[i] = static_cast<int16_t>((u & 0x80u) ? -mag : mag);
                        }
                    }
                };
                std::vector<int16_t> q_s16;
                std::vector<float> q_bsc;
                if (is_fp_micro) {
                    const uint32_t nb16 = hd >> 4u;
                    q_s16.resize(hd);
                    q_bsc.resize(nb16);
                    for (uint32_t b = 0u; b < nb16; ++b) {
                        float am = 0.0f;
                        for (uint32_t i = 0u; i < 16u; ++i) am = std::max(am, std::fabs(qh[b * 16u + i]));
                        q_bsc[b] = am * (1.0f / 32767.0f);
                        const float inv = (am > 0.0f) ? (32767.0f / am) : 0.0f;
                        for (uint32_t i = 0u; i < 16u; ++i) {
                            q_s16[b * 16u + i] = static_cast<int16_t>(std::clamp(static_cast<int>(std::lrintf(qh[b * 16u + i] * inv)), -32767, 32767));
                        }
                    }
                }

                for (uint32_t j = min_kv; j < max_kv; ++j) {
                    float dot = 0.0f;
                    const uint8_t* kp_tok = kcp + (static_cast<std::size_t>(j) * nkv + kvh) * k_stride;
                    if (is_fp_micro) {
                        const uint32_t nb16 = hd >> 4u;
                        for (uint32_t b = 0u; b < nb16; ++b) {
                            int16_t ks[16]; float k_sc = 0.0f;
                            decode_blk16_s16(kv_k_dtype(kv_dtype), kp_tok, b, ks, k_sc);
                            int32_t acc = 0;
                            for (int i = 0; i < 16; ++i) acc += static_cast<int32_t>(ks[i]) * static_cast<int32_t>(q_s16[b * 16u + i]);
                            dot += static_cast<float>(acc) * (q_bsc[b] * k_sc);
                        }
                    } else {
                        kv_decode_k_head(kv_dtype, kp_tok, ktmp.data(), hd, true);
                        for (uint32_t d = 0u; d < hd; ++d) dot += qh[d] * ktmp[d];
                    }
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

                    const uint8_t* vp_tok = vcp + (static_cast<std::size_t>(j) * nkv + kvh) * v_stride;
                    if (is_fp_micro) {
                        const uint32_t nb16 = hd >> 4u;
                        for (uint32_t b = 0u; b < nb16; ++b) {
                            int16_t vs[16]; float v_sc = 0.0f;
                            decode_blk16_s16(kv_v_dtype(kv_dtype), vp_tok, b, vs, v_sc);
                            const float pv = p * v_sc;
                            for (int i = 0; i < 16; ++i) {
                                oacc[b * 16u + i] = oacc[b * 16u + i] * alpha + pv * static_cast<float>(vs[i]);
                            }
                        }
                    } else {
                        kv_decode_v_head(kv_dtype, vp_tok, vtmp.data(), hd, true);
                        for (uint32_t d = 0u; d < hd; ++d) oacc[d] = oacc[d] * alpha + p * vtmp[d];
                    }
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
