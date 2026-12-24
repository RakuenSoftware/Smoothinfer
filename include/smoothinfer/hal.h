#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "smoothinfer/status.h"
#include "smoothinfer/tensor.h"

#define SI_HAL_ABI_VERSION 5u

namespace si {

class Device;

enum class DeviceKind : uint32_t {
    Cpu = 0,
    IntegratedGpu,
    DiscreteGpu,
    Npu,
};

inline const char* device_kind_name(DeviceKind kind) noexcept {
    switch (kind) {
        case DeviceKind::Cpu: return "CPU";
        case DeviceKind::IntegratedGpu: return "iGPU";
        case DeviceKind::DiscreteGpu: return "dGPU";
        case DeviceKind::Npu: return "NPU";
    }
    return "Unknown";
}

enum class MemDomain : uint32_t {
    DeviceLocal = 0,
    UnifiedShared,
    HostPinned,
    DmaBuf,
};

inline const char* mem_domain_name(MemDomain domain) noexcept {
    switch (domain) {
        case MemDomain::DeviceLocal: return "DeviceLocal";
        case MemDomain::UnifiedShared: return "UnifiedShared";
        case MemDomain::HostPinned: return "HostPinned";
        case MemDomain::DmaBuf: return "DmaBuf";
    }
    return "Unknown";
}

struct DeviceInfo {
    std::string id;            // e.g. "cpu:0", "vulkan:0", "xdna:0"
    std::string backend_name;  // e.g. "cpu", "vulkan", "xdna"
    std::string name;          // Human-readable hardware name
    std::string vendor;        // e.g. "AMD", "Intel", "NVIDIA"
    std::string arch;          // e.g. "x86_avx512", "gfx1103", "xdna1", "sm_120"
    DeviceKind kind = DeviceKind::Cpu;
    uint32_t device_index = 0;

    uint64_t mem_total_bytes = 0;
    uint64_t mem_avail_bytes = 0;
    bool unified_memory = false;
    bool supports_dmabuf = false;
    // Devices sharing the same non-zero coherent_host_group_id share one physical unified RAM
    // domain (e.g. CPU + 780M iGPU + XDNA1 NPU on an APU), enabling zero-copy handoffs.
    uint32_t coherent_host_group_id = 0;

    uint32_t compute_units = 0;  // CPU threads, GPU CUs/SMs, or NPU AIE tiles
    uint32_t clock_mhz = 0;

    // Calibrated / hardware-reported performance profile.
    double bw_read_gbps = 0.0;
    double bw_write_gbps = 0.0;
    double tflops_f32 = 0.0;
    double tflops_bf16 = 0.0;
    double tflops_fp8 = 0.0;
    double tflops_int8 = 0.0;
    double tflops_w4 = 0.0;

    uint64_t supported_ops = OpBit::None;
    uint64_t supported_quants = QuantBit::None;

    std::string extra_info;  // Driver/firmware/SIMD telemetry string
};

// Opaque handle representing a memory allocation owned by a Device.
class Buffer {
public:
    virtual ~Buffer() = default;

    virtual Device& device() const noexcept = 0;
    virtual std::size_t size_bytes() const noexcept = 0;
    virtual MemDomain domain() const noexcept = 0;

    // Non-null when host-mappable / unified / pinned.
    virtual void* host_ptr() const noexcept = 0;

    // Returns a duplicated Linux DMA-BUF file descriptor (caller owns fd and must close it),
    // or a negative error code if not exportable.
    virtual int export_dmabuf_fd() const noexcept { return -1; }

    // Backend-internal handle (VkBuffer, CUdeviceptr, DRM handle, etc.).
    virtual void* native_handle() const noexcept { return nullptr; }
};

using BufferPtr = std::shared_ptr<Buffer>;

// Execution queue / stream abstraction per device.
class Stream {
public:
    virtual ~Stream() = default;
    virtual Device& device() const noexcept = 0;
    virtual Status synchronize() = 0;
};

// ---------------------------------------------------------------------------
// Core compute operation parameter descriptors (Milestone 0)
// ---------------------------------------------------------------------------

// C[M, N] = alpha * op(A) * op(B) + beta * C
// When trans_b == false: A[M, K], B[K, N], C[M, N]
// When trans_b == true:  A[M, K], B[N, K], C[M, N] (standard LLM linear projection)
struct GemmParams {
    uint32_t M = 0;
    uint32_t N = 0;
    uint32_t K = 0;
    bool trans_b = true;
    float alpha = 1.0f;
    float beta = 0.0f;
    DType dtype = DType::F32;     // Activation & output dtype (F32)
    DType b_dtype = DType::F32;   // Weight matrix B dtype (F32/F16/BF16/Q8_0/Q4_0/Q4_K/Q6_K)
};

// Out[t, d] = Table[token_ids[t], d] * scale
struct EmbeddingParams {
    uint32_t tokens = 0;
    uint32_t hidden_dim = 0;
    uint32_t vocab_size = 0;
    DType weight_dtype = DType::F32;
    float scale = 1.0f;
};

// Y[i] += scale * X[i]
struct ScaleAddParams {
    uint32_t count = 0;
    float scale = 1.0f;
};

// Y[r, c] += Bias[c]
struct BiasAddParams {
    uint32_t rows = 0;
    uint32_t cols = 0;
};

// Y[row, col] = (X[row, col] / rms(X[row, :])) * (add_one ? (1 + W[col]) : W[col])
struct RmsNormParams {
    uint32_t rows = 0;
    uint32_t cols = 0;
    float eps = 1e-5f;
    bool add_one = false;  // Gemma-style (1 + weight) RMSNorm
};

// Rotary positional embedding over X[tokens, n_heads, head_dim] -> Y[tokens, n_heads, head_dim]
struct RopeParams {
    uint32_t tokens = 0;
    uint32_t n_heads = 0;
    uint32_t head_dim = 0;
    uint32_t pos_offset = 0;
    float theta = 10000.0f;
    bool neox_style = true;  // true: pair (i, i + head_dim/2); false: interleaved (2i, 2i+1)
};

// Y[i] = (gelu ? gelu_tanh(Gate[i]) : silu(Gate[i])) * Up[i]
struct SiluMulParams {
    uint32_t count = 0;
    bool gelu = false;  // true -> GeGLU (Gemma); false -> SwiGLU (Llama/Qwen/Mistral)
};

// Row-wise softmax over X[rows, cols] -> Y[rows, cols]
struct SoftmaxParams {
    uint32_t rows = 0;
    uint32_t cols = 0;
};

// Fused in-place per-head Q/K RMSNorm (optional) + RoPE in a single dispatch.
struct QkNormRopeParams {
    uint32_t tokens = 0;
    uint32_t n_q_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t pos_offset = 0;
    float theta = 10000.0f;
    float eps = 1e-5f;
    bool neox_style = true;
    bool add_one = false;
};

// Scaled dot-product attention (supports GQA: n_heads % n_kv_heads == 0,
// sliding-window attention, Gemma softcapping, and quantized KV caches F32/F16/I8/I4R).
// Q[seq_q, n_heads, head_dim], K[seq_kv, n_kv_heads, kv_head_stride], V[seq_kv, n_kv_heads, kv_head_stride]
// -> Out[seq_q, n_heads, head_dim]
struct AttentionParams {
    uint32_t seq_q = 0;
    uint32_t seq_kv = 0;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t pos_offset = 0;  // query[t] attends to key[<= pos_offset + t] when causal == true
    float scale = 0.0f;       // 0.0 -> auto 1/sqrt(head_dim)
    bool causal = true;
    uint32_t sliding_window = 0;  // 0 -> full attention; >0 -> attend to last sliding_window keys
    float logit_softcap = 0.0f;   // 0.0 -> disabled; >0 -> cap * tanh(score / cap)
    KVDType kv_dtype = KVDType::F32;
};

// On-device KV quantize/rotate/store: writes F32 k_src/v_src [seq_q, n_kv_heads, head_dim]
// into paged KV pools k_dst/v_dst at token offset dst_pos_offset in packed kv_dtype format.
struct KvStoreParams {
    uint32_t seq_q = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t dst_pos_offset = 0;
    KVDType kv_dtype = KVDType::F32;
};

// Y[i] = A[i] + B[i]
struct AddParams {
    uint32_t count = 0;
};

class Device {
public:
    virtual ~Device() = default;

    virtual const DeviceInfo& info() const noexcept = 0;
    virtual DeviceInfo& mutable_info() noexcept = 0;

    virtual StatusOr<BufferPtr> allocate(std::size_t bytes, MemDomain domain = MemDomain::DeviceLocal) = 0;

    virtual StatusOr<BufferPtr> import_dmabuf(int dmabuf_fd, std::size_t bytes) {
        (void)dmabuf_fd;
        (void)bytes;
        return Status::unimplemented(info().id + " does not implement DMA-BUF import");
    }

    virtual Status copy_to_device(Buffer& dst, std::size_t dst_offset,
                                  const void* src, std::size_t bytes) = 0;
    virtual Status copy_from_device(void* dst, const Buffer& src, std::size_t src_offset,
                                    std::size_t bytes) = 0;

    // Optional asynchronous device-to-device copy on the same Device (recorded on stream).
    virtual Status copy_buffer(Stream& stream, const Buffer& src, std::size_t src_offset,
                               Buffer& dst, std::size_t dst_offset, std::size_t bytes) {
        (void)stream; (void)src; (void)src_offset; (void)dst; (void)dst_offset; (void)bytes;
        return Status::unimplemented(info().id + " does not implement async copy_buffer");
    }

    // Optional direct same-vendor P2P DMA (e.g. NVLink/PCIe P2P across CUDA or HIP GPUs).
    virtual bool can_access_peer(const Device& other) const noexcept {
        (void)other;
        return false;
    }

    virtual Status copy_from_peer(Buffer& dst, std::size_t dst_offset,
                                  const Buffer& src, std::size_t src_offset,
                                  std::size_t bytes) {
        (void)dst; (void)dst_offset; (void)src; (void)src_offset; (void)bytes;
        return Status::unimplemented(info().id + " does not implement P2P peer copy");
    }

    virtual Stream& default_stream() noexcept = 0;
    virtual Status synchronize() = 0;

    // Core compute primitives (F32 in Milestone 0; quantized/mixed dtypes expand in Milestone 1+).
    virtual Status op_gemm(Stream& stream, const Buffer& a, const Buffer& b, Buffer& c,
                           const GemmParams& params) {
        (void)stream; (void)a; (void)b; (void)c; (void)params;
        return Status::unimplemented(info().id + ": op_gemm not implemented");
    }

    virtual Status op_rmsnorm(Stream& stream, const Buffer& x, const Buffer& w, Buffer& y,
                              const RmsNormParams& params) {
        (void)stream; (void)x; (void)w; (void)y; (void)params;
        return Status::unimplemented(info().id + ": op_rmsnorm not implemented");
    }

    virtual Status op_rope(Stream& stream, const Buffer& x, Buffer& y, const RopeParams& params) {
        (void)stream; (void)x; (void)y; (void)params;
        return Status::unimplemented(info().id + ": op_rope not implemented");
    }

    virtual Status op_silu_mul(Stream& stream, const Buffer& gate, const Buffer& up, Buffer& y,
                               const SiluMulParams& params) {
        (void)stream; (void)gate; (void)up; (void)y; (void)params;
        return Status::unimplemented(info().id + ": op_silu_mul not implemented");
    }

    virtual Status op_softmax(Stream& stream, const Buffer& x, Buffer& y,
                              const SoftmaxParams& params) {
        (void)stream; (void)x; (void)y; (void)params;
        return Status::unimplemented(info().id + ": op_softmax not implemented");
    }

    virtual Status op_attention(Stream& stream, const Buffer& q, const Buffer& k, const Buffer& v,
                                Buffer& out, const AttentionParams& params) {
        (void)stream; (void)q; (void)k; (void)v; (void)out; (void)params;
        return Status::unimplemented(info().id + ": op_attention not implemented");
    }

    virtual Status op_add(Stream& stream, const Buffer& a, const Buffer& b, Buffer& y,
                          const AddParams& params) {
        (void)stream; (void)a; (void)b; (void)y; (void)params;
        return Status::unimplemented(info().id + ": op_add not implemented");
    }

    virtual Status op_embedding(Stream& stream, const Buffer& table, const Buffer& token_ids,
                                Buffer& out, const EmbeddingParams& params) {
        (void)stream; (void)table; (void)token_ids; (void)out; (void)params;
        return Status::unimplemented(info().id + ": op_embedding not implemented");
    }

    virtual Status op_scale_add(Stream& stream, const Buffer& x, Buffer& y,
                                const ScaleAddParams& params) {
        (void)stream; (void)x; (void)y; (void)params;
        return Status::unimplemented(info().id + ": op_scale_add not implemented");
    }

    virtual Status op_bias_add(Stream& stream, const Buffer& bias, Buffer& y,
                               const BiasAddParams& params) {
        (void)stream; (void)bias; (void)y; (void)params;
        return Status::unimplemented(info().id + ": op_bias_add not implemented");
    }

    // Fused in-place optional Q/K RMSNorm + RoPE (default fallback uses op_rmsnorm + op_rope).
    virtual Status op_qk_norm_rope(Stream& stream, Buffer& q, Buffer& k,
                                   const Buffer* q_norm_w, const Buffer* k_norm_w,
                                   const QkNormRopeParams& p) {
        Status st;
        auto q_tmp = allocate(q.size_bytes(), MemDomain::DeviceLocal);
        if (!q_tmp) return q_tmp.status();
        auto k_tmp = allocate(k.size_bytes(), MemDomain::DeviceLocal);
        if (!k_tmp) return k_tmp.status();
        const Buffer* q_in = &q;
        const Buffer* k_in = &k;
        if (q_norm_w) {
            st = op_rmsnorm(stream, q, *q_norm_w, **q_tmp,
                            {.rows = p.tokens * p.n_q_heads, .cols = p.head_dim,
                             .eps = p.eps, .add_one = p.add_one});
            if (!st) return st;
            q_in = q_tmp->get();
        }
        if (k_norm_w) {
            st = op_rmsnorm(stream, k, *k_norm_w, **k_tmp,
                            {.rows = p.tokens * p.n_kv_heads, .cols = p.head_dim,
                             .eps = p.eps, .add_one = p.add_one});
            if (!st) return st;
            k_in = k_tmp->get();
        }
        auto q_out = allocate(q.size_bytes(), MemDomain::DeviceLocal);
        if (!q_out) return q_out.status();
        auto k_out = allocate(k.size_bytes(), MemDomain::DeviceLocal);
        if (!k_out) return k_out.status();
        st = op_rope(stream, *q_in, **q_out,
                     {.tokens = p.tokens, .n_heads = p.n_q_heads, .head_dim = p.head_dim,
                      .pos_offset = p.pos_offset, .theta = p.theta, .neox_style = p.neox_style});
        if (!st) return st;
        st = op_rope(stream, *k_in, **k_out,
                     {.tokens = p.tokens, .n_heads = p.n_kv_heads, .head_dim = p.head_dim,
                      .pos_offset = p.pos_offset, .theta = p.theta, .neox_style = p.neox_style});
        if (!st) return st;
        if (copy_buffer(stream, **q_out, 0, q, 0, q.size_bytes()).is_ok() &&
            copy_buffer(stream, **k_out, 0, k, 0, k.size_bytes()).is_ok()) {
            return Status::ok();
        }
        std::vector<uint8_t> tmp_bytes(std::max(q.size_bytes(), k.size_bytes()));
        if (!(st = copy_from_device(tmp_bytes.data(), **q_out, 0, q.size_bytes()))) return st;
        if (!(st = copy_to_device(q, 0, tmp_bytes.data(), q.size_bytes()))) return st;
        if (!(st = copy_from_device(tmp_bytes.data(), **k_out, 0, k.size_bytes()))) return st;
        return copy_to_device(k, 0, tmp_bytes.data(), k.size_bytes());
    }

    // On-device KV quantize/rotate/store (returns unimplemented when backend defers to host staging).
    virtual Status op_kv_store(Stream& stream, const Buffer& k_src, const Buffer& v_src,
                               Buffer& k_dst, Buffer& v_dst, const KvStoreParams& params) {
        (void)stream; (void)k_src; (void)v_src; (void)k_dst; (void)v_dst; (void)params;
        return Status::unimplemented(info().id + ": op_kv_store not implemented");
    }
};

class Backend {
public:
    virtual ~Backend() = default;

    virtual std::string name() const = 0;
    virtual std::string version() const = 0;
    virtual Status initialize() = 0;
    virtual std::vector<Device*> devices() = 0;
};

} // namespace si

// Dynamic plugin ABI exported by libsi_<backend>.so
extern "C" {
using si_create_backend_fn = si::Backend* (*)(uint32_t* out_abi_version);
using si_destroy_backend_fn = void (*)(si::Backend* backend);
}
