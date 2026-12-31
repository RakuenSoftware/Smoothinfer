#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <span>
#include <vector>

#include "smoothinfer/qs.h"
#include "smoothinfer/status.h"
#include "smoothinfer/tensor.h"

#define SI_HAL_ABI_VERSION 8u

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
    bool reuse_a_preq = false;    // Caller guarantees A unchanged since preceding op_gemm on stream
    uint32_t ldc = 0;             // Output C row stride in floats (0 => N) for zero-copy N-split
    uint32_t c_col_offset = 0;    // Output C column offset in floats for N-split slice
    uint32_t max_threads = 0;     // Optional CPU thread cap (0 => default) for APU wattage-aware co-execution
    float nvfp4_uniform_d = 0.0f; // >0 => BlockNVFP4 uniform b.d lossless repack (applied inside cuBLASLt branch only)
    const Buffer* b_row_scales = nullptr;  // Optional F32[N] per-output-channel weight scales (W8A8)
    float a_static_scale = 0.0f;           // > 0 => StaticPerTensor activation scale (W8A8)
    W8A8ActMode w8a8_act_mode = W8A8ActMode::None;
    uint32_t a_scale_policy_id = 0u;       // Distinct ID for (w8a8_act_mode, a_static_scale)
    QsGemmRole qs_role = QsGemmRole::General; // Semantic projection role for generalized QS routing
    uint8_t qs_act_levels = 0u;               // Explicit activation planes (0 => resolve from Device::qs_policy())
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
    uint32_t slice_offset = 0; // Optional contiguous output slice offset (0 = full row)
    uint32_t slice_cols = 0;   // Optional output slice width (0 = full cols)
};

// Rotary positional embedding over X[tokens, n_heads, head_dim] -> Y[tokens, n_heads, head_dim]
struct RopeParams {
    uint32_t tokens = 0;
    uint32_t n_heads = 0;
    uint32_t head_dim = 0;
    uint32_t pos_offset = 0;
    float theta = 10000.0f;
    bool neox_style = true;  // true: pair (i, i + rot/2); false: interleaved (2i, 2i+1)
    uint32_t rope_dim = 0;   // 0 = full head_dim; >0 = rotate only first rope_dim dims
    bool rope_proportional = false;  // Gemma 4 proportional RoPE: denom=head_dim, NeoX pair (i, i+head_dim/2)
};

// Y[i] = (gelu ? gelu_tanh(Gate[i]) : silu(Gate[i])) * Up[i]
struct SiluMulParams {
    uint32_t count = 0;
    bool gelu = false;  // true -> GeGLU (Gemma); false -> SwiGLU (Llama/Qwen/Mistral)
    bool emit_q8_preq = false;
    uint32_t preq_rows = 0;
    uint32_t preq_cols = 0;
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
    uint32_t rope_dim = 0;   // 0 = full head_dim; >0 = partial rotary dim
    bool weightless_qk_norm = false;  // Apply RMSNorm(eps) to Q & K without learned weights (Muse-Glimmer)
    bool skip_rope = false;           // Skip RoPE after QK-norm (NoPE layers)
    bool v_norm = false;              // Apply parameter-free per-head RMSNorm to V before KV store (Gemma 4)
    bool rope_proportional = false;   // Gemma 4 proportional RoPE: denom=head_dim, NeoX pair (i, i+head_dim/2)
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
    const Buffer* out_gate = nullptr;  // Optional post-attention sigmoid gate [seq_q, n_heads * head_dim]
    bool emit_f16_preq = false;        // Optional inline FP16x2 prequant into backend scratch for next GEMV
    bool emit_q8_preq  = false;        // Optional inline Q8_1 prequant into backend scratch for next Q8_0 GEMV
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
    uint32_t dst_stride = 0;
    uint32_t src_stride = 0;
    uint32_t dst_col_off = 0;
};

// Hyper-Connection (HC) multi-stream residual ops (Qwen4-Exp).
struct HcParams {
    uint32_t tokens = 0;
    uint32_t hidden_dim = 0;
    uint32_t hc_count = 4;
    uint32_t low_rank = 0;
    float eps = 1e-6f;
    bool add_one = false;
    DType down_inj_dtype = DType::F32;
    DType up_dtype = DType::F32;
};

// De-interleaves gated Q projection qg[tokens, n_heads, 2*head_dim] -> q & gate [tokens, n_heads, head_dim].
struct QGateSplitParams {
    uint32_t tokens = 0;
    uint32_t n_heads = 0;
    uint32_t head_dim = 0;
};

// Elementwise or per-row scalar sigmoid gating:
//   scalar_gate == false: y[i] *= sigmoid(gate[i])
//   scalar_gate == true:  y[r, c] *= sigmoid(gate[r])
struct SigmoidMulParams {
    uint32_t rows = 0;
    uint32_t cols = 0;
    bool scalar_gate = false;
    bool emit_f16_preq = false;
};

// On-device Gated DeltaNet (GDN) / Gated DeltaProduct (GDP) step.
struct GdnGpuParams {
    uint32_t seq_len = 0;
    uint32_t conv_dim = 0;
    uint32_t conv_kernel = 4;
    uint32_t n_k_heads = 0;
    uint32_t n_v_heads = 0;
    uint32_t head_k_dim = 0;
    uint32_t head_v_dim = 0;
    uint32_t qkvz_stride = 0;
    uint32_t ba_stride = 0;
    float norm_eps = 1e-6f;
    bool a_is_neg_exp = true;
    bool sigmoid_gate = true;
    bool tiled_v_heads = false;
    uint32_t householder_count = 1;  // 1 = standard GDN; 3 = NemoChonk GDP
    float decay_min = 0.0f;          // < 0 clamps log-decay g to [decay_min, 0]
    bool gate_before_norm = false;   // NemoChonk GDP: silu(z) -> RMSNorm -> * ssm_norm[vh*hv+d]
};

// On-device Qwen4-Exp Per-Layer Embedding (PLE) gate + dilated causal conv1d + residual add.
struct PleGpuParams {
    uint32_t seq_len = 0;
    uint32_t hidden_dim = 0;
    uint32_t hc_count = 4;
    uint32_t conv_width = 4;
    uint32_t dilation = 3;
    float rms_eps = 1e-6f;
    bool add_one = false;
};

// On-device fused stacked-expert MoE FFN (+ optional fused gated shared expert!).
struct MoeFusedParams {
    uint32_t M = 0;
    uint32_t H = 0;
    uint32_t FF = 0;
    uint32_t num_experts = 0;
    uint32_t top_k = 0;
    bool norm_topk_prob = true;
    bool gelu = false;
    DType gate_dtype = DType::F32;
    DType up_dtype = DType::F32;
    DType down_dtype = DType::F32;
    // Optional fused gated shared expert (0 when absent)
    uint32_t shexp_ff = 0;
    DType shexp_dtype = DType::F32;
    // NemoChonk extensions: non-gated ReLU-clamp-sqr, sigmoid router + bias + weights scale
    bool non_gated = false;
    float relu_clamp = 0.0f;
    bool sigmoid_gating = false;
    bool router_bias_on_logits = false;
    float weights_scale = 1.0f;
    // When true, router_logits holds preselected int32_t top_ids[M * top_k] (with -1 = skip)
    // and router_bias holds preselected float top_weights[M * top_k] (used by GPU Hot-Expert Cache).
    bool preselected_topk = false;
    // When true, negative entries in expert_slot_map are skipped by GPU (dispatched to async CPU tail!).
    bool skip_neg_slots = false;
    // When true, MXFP4 VRAM experts use 2-plane split layout ([N*(K/2) E2M1] + [N*(K/32) E8M0]) for uint4 loads!
    bool split_mxfp4 = false;
    // When true, accumulate into `out` without zeroing it first (used by streamed multi-tile GPU MoE prefill).
    bool accumulate_out = false;
    // When true (with !sigmoid_gating && !preselected_topk), multiply each selected expert weight by
    // router_bias[eid] after softmax + top-K + optional renorm (Gemma 4 per_expert_scale, zero host sync!).
    bool post_topk_expert_scale = false;
    uint32_t ep_start = 0;        // Expert-parallel local shard start index (ep_count == 0 -> all experts)
    uint32_t ep_count = 0;        // Expert-parallel local shard expert count (remaps global [ep_start..ep_start+ep_count) -> [0..ep_count), else -1)
};

// Zero-Sync GPU-Driven CPU Tail Mailbox Slot (allocated in GPU-mapped HostPinned memory on rank 0).
struct alignas(64) CpuTailLayerSlot {
    uint32_t req_seq;
    uint32_t done_seq;
    uint32_t seq_q;
    uint32_t n_miss;
    uint32_t miss_tok_mask;
    uint32_t miss_tok[64];
    uint32_t miss_eid[64];
    float    miss_w[64];
    float    lat_in[8 * 1024];
    float    lat_out[8 * 1024];
};

class Device {
public:
    virtual ~Device() = default;

    virtual const DeviceInfo& info() const noexcept = 0;
    virtual DeviceInfo& mutable_info() noexcept = 0;
    virtual uint64_t query_free_mem_bytes() const noexcept { return info().mem_avail_bytes; }
    virtual uint64_t reusable_scratch_bytes() const noexcept { return 0u; }

    virtual StatusOr<BufferPtr> allocate(std::size_t bytes, MemDomain domain = MemDomain::DeviceLocal) = 0;

    virtual StatusOr<BufferPtr> import_dmabuf(int dmabuf_fd, std::size_t bytes) {
        (void)dmabuf_fd;
        (void)bytes;
        return Status::unimplemented(info().id + " does not implement DMA-BUF import");
    }

    virtual Status copy_to_device(Buffer& dst, std::size_t dst_offset,
                                  const void* src, std::size_t bytes) = 0;
    // Non-blocking H2D copy queued on stream (event-synchronized pinned ring on CUDA; falls back to copy_to_device).
    virtual Status copy_to_device_async(Stream& stream, Buffer& dst, std::size_t dst_offset,
                                        const void* src, std::size_t bytes) {
        (void)stream;
        return copy_to_device(dst, dst_offset, src, bytes);
    }

    virtual Status sync_bg_copies_on_default() { return Status::ok(); }
    virtual Status wait_bg_copies_host() { return Status::ok(); }
    virtual Status copy_from_device(void* dst, const Buffer& src, std::size_t src_offset,
                                    std::size_t bytes) = 0;
    // Optional asynchronous D2H copy into pinned host memory on `stream` (caller synchronizes stream).
    virtual Status copy_from_device_async(Stream& stream, void* dst, const Buffer& src,
                                          std::size_t src_offset, std::size_t bytes) {
        (void)stream;
        return copy_from_device(dst, src, src_offset, bytes);
    }

    // Optional host memory pinning for zero-copy 55 GB/s PCIe 5.0 DMA (e.g. Regime 2 preloaded MoE weights).
    virtual bool register_host_memory(void* ptr, std::size_t bytes) {
        (void)ptr; (void)bytes;
        return false;
    }
    virtual void unregister_host_memory(void* ptr) {
        (void)ptr;
    }

    // Optional async background H2D copy with hardware event handoff to compute stream (zero CPU sync!).
    virtual Status copy_to_device_bg_async(Buffer& dst, std::size_t dst_offset,
                                           const void* src, std::size_t bytes,
                                           uint32_t event_slot, bool src_is_pinned = false) {
        (void)event_slot;
        return copy_to_device_bg(dst, dst_offset, src, bytes, src_is_pinned);
    }
    virtual Status wait_bg_copy_on_stream(Stream& stream, uint32_t event_slot) {
        (void)stream; (void)event_slot;
        return Status::ok();
    }
    virtual Status record_compute_event(Stream& stream, uint32_t event_slot) {
        (void)stream; (void)event_slot;
        return Status::ok();
    }
    virtual Status wait_compute_event_on_bg(uint32_t event_slot) {
        (void)event_slot;
        return Status::ok();
    }
    virtual Status wait_compute_event_host(uint32_t event_slot) {
        (void)event_slot;
        return default_stream().synchronize();
    }
    // Returns only after the H2D DMA completes on the background stream so the caller can safely publish the slot.
    virtual Status copy_to_device_bg(Buffer& dst, std::size_t dst_offset,
                                     const void* src, std::size_t bytes,
                                     bool src_is_pinned = false) {
        (void)src_is_pinned;
        return copy_to_device(dst, dst_offset, src, bytes);
    }

    // Optional asynchronous device-to-device copy on the same Device (recorded on stream).
    virtual Status copy_buffer(Stream& stream, const Buffer& src, std::size_t src_offset,
                               Buffer& dst, std::size_t dst_offset, std::size_t bytes) {
        (void)stream; (void)src; (void)src_offset; (void)dst; (void)dst_offset; (void)bytes;
        return Status::unimplemented(info().id + " does not implement async copy_buffer");
    }

    // Optional asynchronous 2D strided device-to-device copy on the same Device (e.g. Gemma 4 PLE prefill).
    virtual Status copy_buffer_2d(Stream& stream,
                                  const Buffer& src, std::size_t src_offset, std::size_t src_pitch,
                                  Buffer& dst, std::size_t dst_offset, std::size_t dst_pitch,
                                  std::size_t width_bytes, std::size_t height) {
        for (std::size_t row = 0; row < height; ++row) {
            Status st = copy_buffer(stream, src, src_offset + row * src_pitch,
                                    dst, dst_offset + row * dst_pitch, width_bytes);
            if (!st) return st;
        }
        return Status::ok();
    }

    struct BufferCopyOp {
        const Buffer* src = nullptr;
        std::size_t src_offset = 0;
        Buffer* dst = nullptr;
        std::size_t dst_offset = 0;
        std::size_t bytes = 0;
    };
    virtual Status copy_buffers_batch(Stream& stream, std::span<const BufferCopyOp> ops) {
        for (const auto& op : ops) {
            if (!op.src || !op.dst || op.bytes == 0) continue;
            Status st = copy_buffer(stream, *op.src, op.src_offset, *op.dst, op.dst_offset, op.bytes);
            if (!st) return st;
        }
        return Status::ok();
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

    // Optional hardware P2P in-place sum allreduce across a 2-GPU peer pair (buf0 on *this, buf1 on peer).
    // Synchronizes via on-GPU events and writes buf0[i] = buf1[i] = buf0[i] + buf1[i] with zero host staging!
    virtual Status op_allreduce_peer_pair(Device& peer, Buffer& buf0, Buffer& buf1, uint32_t count) {
        (void)peer; (void)buf0; (void)buf1; (void)count;
        return Status::unimplemented(info().id + " does not implement direct P2P allreduce");
    }
    // Fused 2-GPU P2P BF16 AllReduce + NemoChonk Static Hyper-Connection Write (eliminates 80 launches/step!).
    virtual Status op_allreduce_static_hc_write_peer_pair(
        Device& peer,
        Buffer& y0, Buffer& y1,
        Buffer& h0, Buffer& h1,
        const Buffer& mix0, const Buffer& mix1,
        const Buffer& w0, const Buffer& w1,
        uint32_t tokens, uint32_t hidden_dim, uint32_t hc_count) {
        (void)peer; (void)y0; (void)y1; (void)h0; (void)h1;
        (void)mix0; (void)mix1; (void)w0; (void)w1;
        (void)tokens; (void)hidden_dim; (void)hc_count;
        return Status::unimplemented(info().id + ": op_allreduce_static_hc_write_peer_pair not implemented");
    }
    // Fused 2-GPU P2P BF16 AllReduce + Static HC=3 Write + Next HC=3 Read + RMSNorm + Q8_1 (+ optional secondary shortcut read).
    virtual Status op_allreduce_static_hc_write_read_peer_pair(
        Device& peer,
        Buffer& y0, Buffer& y1,
        Buffer& h0, Buffer& h1,
        const Buffer& mix0, const Buffer& mix1,
        const Buffer& ww0, const Buffer& ww1,
        const Buffer& wr0, const Buffer& wr1,
        const Buffer& wn0, const Buffer& wn1,
        Buffer& xout0, Buffer& xout1,
        const Buffer* swr0, const Buffer* swr1,
        const Buffer* swn0, const Buffer* swn1,
        Buffer* sxout0, Buffer* sxout1,
        uint32_t tokens, uint32_t hidden_dim, uint32_t hc_count, float eps, bool emit_q8) {
        (void)peer; (void)y0; (void)y1; (void)h0; (void)h1;
        (void)mix0; (void)mix1; (void)ww0; (void)ww1;
        (void)wr0; (void)wr1; (void)wn0; (void)wn1;
        (void)xout0; (void)xout1; (void)swr0; (void)swr1;
        (void)swn0; (void)swn1; (void)sxout0; (void)sxout1;
        (void)tokens; (void)hidden_dim; (void)hc_count; (void)eps; (void)emit_q8;
        return Status::unimplemented(info().id + ": op_allreduce_static_hc_write_read_peer_pair not implemented");
    }
    // Fused 2-GPU P2P BF16 AllReduce + RMSNorm + optional Q8_1 (NemoChonk latent MoE routed_norm: eliminates 28 launches/step!).
    virtual Status op_allreduce_rmsnorm_q8_peer_pair(
        Device& peer,
        const Buffer& x0, const Buffer& x1,
        const Buffer& w0, const Buffer& w1,
        Buffer& y0, Buffer& y1,
        uint32_t rows, uint32_t cols,
        float eps, bool add_one, bool emit_q8) {
        (void)peer; (void)x0; (void)x1; (void)w0; (void)w1; (void)y0; (void)y1;
        (void)rows; (void)cols; (void)eps; (void)add_one; (void)emit_q8;
        return Status::unimplemented(info().id + ": op_allreduce_rmsnorm_q8_peer_pair not implemented");
    }
    // Fused 2-GPU P2P BF16 AllReduce + PostNorm + Residual Add + Next PreNorm (+ optional FP16x2/Q8_1 prequant + Gemma4 router/pre2 norms).
    virtual Status op_allreduce_postnorm_add_prenorm_peer_pair(
        Device& peer,
        Buffer& x0, Buffer& x1,
        const Buffer& h_in0, const Buffer& h_in1,
        const Buffer& w_post0, const Buffer& w_post1,
        const Buffer& w_pre0, const Buffer& w_pre1,
        Buffer& h_out0, Buffer& h_out1,
        Buffer& y_out0, Buffer& y_out1,
        uint32_t rows, uint32_t cols,
        float post_eps, float pre_eps, bool add_one, bool emit_f16_preq,
        bool emit_q8_preq = false,
        const Buffer* w_rtr0 = nullptr, const Buffer* w_rtr1 = nullptr,
        Buffer* rtr_out0 = nullptr, Buffer* rtr_out1 = nullptr,
        const Buffer* w_pre2_0 = nullptr, const Buffer* w_pre2_1 = nullptr,
        Buffer* exp_out0 = nullptr, Buffer* exp_out1 = nullptr,
        bool emit_exp_q8 = false, bool emit_exp_f16 = false, float layer_scalar = 1.0f,
        bool skip_prenorm = false) {
        (void)peer; (void)x0; (void)x1; (void)h_in0; (void)h_in1;
        (void)w_post0; (void)w_post1; (void)w_pre0; (void)w_pre1;
        (void)h_out0; (void)h_out1; (void)y_out0; (void)y_out1;
        (void)rows; (void)cols; (void)post_eps; (void)pre_eps; (void)add_one; (void)emit_f16_preq;
        (void)emit_q8_preq; (void)w_rtr0; (void)w_rtr1; (void)rtr_out0; (void)rtr_out1;
        (void)w_pre2_0; (void)w_pre2_1; (void)exp_out0; (void)exp_out1; (void)emit_exp_q8;
        (void)emit_exp_f16; (void)layer_scalar; (void)skip_prenorm;
        return Status::unimplemented(info().id + ": op_allreduce_postnorm_add_prenorm_peer_pair not implemented");
    }

    // Fused single-launch MoE Router GEMV + Softmax + Top-K + Renorm + optional PostScale/EP filter.
    virtual Status op_moe_router_topk(Stream& s, const Buffer& x, const Buffer& router_w,
                                      Buffer& top_ids, Buffer& top_w,
                                      uint32_t M, uint32_t H, uint32_t E, uint32_t top_k,
                                      DType router_dtype, float router_scale,
                                      bool norm_topk, const Buffer* post_scale = nullptr,
                                      uint32_t ep_start = 0u, uint32_t ep_count = 0u) {
        (void)s; (void)x; (void)router_w; (void)top_ids; (void)top_w;
        (void)M; (void)H; (void)E; (void)top_k; (void)router_dtype; (void)router_scale;
        (void)norm_topk; (void)post_scale; (void)ep_start; (void)ep_count;
        return Status::unimplemented(info().id + ": op_moe_router_topk not implemented");
    }

    // Fused 2-GPU P2P Dual-Arm BF16 AllReduce + PostNorm1 + PostNorm2 + Add + PostNorm + Residual + LayerScalar + optional Next PreNorm (+ Q8_1/FP16).
    virtual Status op_allreduce_dual_postnorm_add_prenorm_peer_pair(
        Device& peer,
        const Buffer& a0, const Buffer& a1,
        const Buffer& b0, const Buffer& b1,
        const Buffer& h_in0, const Buffer& h_in1,
        const Buffer& w_post1_0, const Buffer& w_post1_1,
        const Buffer& w_post2_0, const Buffer& w_post2_1,
        const Buffer& w_post_0, const Buffer& w_post_1,
        const Buffer* w_next_pre0, const Buffer* w_next_pre1,
        Buffer& h_out0, Buffer& h_out1,
        Buffer* y_out0, Buffer* y_out1,
        uint32_t rows, uint32_t cols,
        float rms_eps, float post_eps, float layer_scalar,
        bool add_one, bool emit_f16_preq, bool emit_q8_preq) {
        (void)peer; (void)a0; (void)a1; (void)b0; (void)b1; (void)h_in0; (void)h_in1;
        (void)w_post1_0; (void)w_post1_1; (void)w_post2_0; (void)w_post2_1;
        (void)w_post_0; (void)w_post_1; (void)w_next_pre0; (void)w_next_pre1;
        (void)h_out0; (void)h_out1; (void)y_out0; (void)y_out1;
        (void)rows; (void)cols; (void)rms_eps; (void)post_eps; (void)layer_scalar;
        (void)add_one; (void)emit_f16_preq; (void)emit_q8_preq;
        return Status::unimplemented(info().id + ": op_allreduce_dual_postnorm_add_prenorm_peer_pair not implemented");
    }

    // Fused 2-GPU P2P BF16 AllReduce + Dynamic HC Write + Grouped RMSNorm + Q8_1 (Qwen4: eliminates 80 launches/step!).
    virtual Status op_allreduce_hc_write_norm_q8_peer_pair(
        Device& peer,
        Buffer& y0, Buffer& y1,
        Buffer& h0, Buffer& h1,
        const Buffer& inj0, const Buffer& inj1,
        const Buffer& wnorm0, const Buffer& wnorm1,
        uint32_t tokens, uint32_t hidden_dim, uint32_t hc_count, float eps, bool add_one) {
        (void)peer; (void)y0; (void)y1; (void)h0; (void)h1;
        (void)inj0; (void)inj1; (void)wnorm0; (void)wnorm1;
        (void)tokens; (void)hidden_dim; (void)hc_count; (void)eps; (void)add_one;
        return Status::unimplemented(info().id + ": op_allreduce_hc_write_norm_q8_peer_pair not implemented");
    }

    virtual Stream& default_stream() noexcept = 0;
    virtual Stream* aux_stream() noexcept { return nullptr; }
    virtual Status fork_aux_stream() { return Status::unimplemented("aux_stream unsupported"); }
    virtual Status join_aux_stream() { return Status::unimplemented("aux_stream unsupported"); }
    // Optional opt-in bounded active-spin hint for CPU devices during active hybrid GPU+CPU decode steps.
    virtual void set_active_spin(bool on) noexcept { (void)on; }
    // Generalized backend-agnostic QS capability & policy contract (HAL ABI v8).
    virtual QsBackendCaps qs_caps() const noexcept { return QsBackendCaps{}; }
    virtual void set_qs_policy(const QsPolicy& policy) noexcept { qs_policy_ = policy; }
    virtual QsPolicy qs_policy() const noexcept { return qs_policy_; }
    virtual Status synchronize() = 0;

    // Fast on-device zero-fill (overridden with cudaMemsetAsync / hipMemsetAsync on GPUs to avoid PCIe transfers).
    virtual Status fill_zero(Stream& stream, Buffer& dst, std::size_t offset, std::size_t bytes) {
        (void)stream;
        if (bytes == 0) return Status::ok();
        std::vector<uint8_t> zeros(bytes, 0);
        return copy_to_device(dst, offset, zeros.data(), bytes);
    }

    struct GemmMultiOut {
        const Buffer* b{nullptr};
        Buffer* c{nullptr};
        uint32_t N{0};
        uint32_t c_col_offset{0};
        uint32_t c_row_stride{0}; // 0 -> defaults to N
        DType b_dtype{DType::F32};
        float alpha{1.0f};
        float beta{0.0f};
        const Buffer* b_row_scales{nullptr};
        float a_static_scale{0.0f};
        W8A8ActMode w8a8_act_mode{W8A8ActMode::None};
        uint32_t a_scale_policy_id{0u};
    };

    // Core compute primitives (F32 in Milestone 0; quantized/mixed dtypes expand in Milestone 1+).
    virtual Status op_gemm(Stream& stream, const Buffer& a, const Buffer& b, Buffer& c,
                           const GemmParams& params) {
        (void)stream; (void)a; (void)b; (void)c; (void)params;
        return Status::unimplemented(info().id + ": op_gemm not implemented");
    }

    // Optional fused multi-output GEMM sharing input A [M, K] (quantizes A once, 1 launch, optional strided packing).
    virtual Status op_gemm_multi(Stream& stream, const Buffer& a,
                                 const GemmMultiOut* outs, uint32_t count,
                                 uint32_t M, uint32_t K) {
        (void)stream; (void)a; (void)outs; (void)count; (void)M; (void)K;
        return Status::unimplemented(info().id + ": op_gemm_multi not implemented");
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

    // Optional backend-optimized weight upload (e.g., CUDA Blackwell compact 36B/64 planar+swizzled NVFP4).
    // Returns unimplemented by default so callers fall back to raw allocate() + copy_to_device().
    virtual StatusOr<BufferPtr> upload_quantized_weight(DType dt, const void* src,
                                                        uint64_t rows, uint64_t cols,
                                                        MemDomain domain = MemDomain::DeviceLocal) {
        (void)dt; (void)src; (void)rows; (void)cols; (void)domain;
        return Status::unimplemented(info().id + ": upload_quantized_weight not implemented");
    }

    // Optional fused Gate + Up + SiLU/GELU*Mul: act = act_fn(x @ W_gate^T) * (x @ W_up^T).
    // Optional fused SiLU/GELU-mul + down-proj GEMM (e.g. direct NVFP4 quantize into cuBLASLt FP4 TC,
    // eliminating intermediate act [M, K] DRAM write+read and saving 80+ MiB prefill scratch!).
    virtual Status op_silu_mul_gemm(Stream& stream, const Buffer& gate, const Buffer& up,
                                    const Buffer& w_down, Buffer& out,
                                    uint32_t M, uint32_t N, uint32_t K,
                                    DType down_dt, float alpha, bool gelu) {
        (void)stream; (void)gate; (void)up; (void)w_down; (void)out;
        (void)M; (void)N; (void)K; (void)down_dt; (void)alpha; (void)gelu;
        return Status::unimplemented(info().id + ": op_silu_mul_gemm not implemented");
    }

    virtual Status op_fused_gate_up_silu(Stream& stream, const Buffer& x,
                                         const Buffer& w_gate, const Buffer& w_up, Buffer& act,
                                         uint32_t M, uint32_t FF, uint32_t H,
                                         DType gate_dt, DType up_dt, bool gelu) {
        (void)stream; (void)x; (void)w_gate; (void)w_up; (void)act;
        (void)M; (void)FF; (void)H; (void)gate_dt; (void)up_dt; (void)gelu;
        return Status::unimplemented(info().id + ": op_fused_gate_up_silu not implemented");
    }

    // Optional fused scaled Gate + Up + SiLU*Mul (+ optional FP16x2 prequant for down_proj).
    virtual Status op_fused_gate_up_silu_scaled(Stream& stream, const Buffer& x,
                                                const Buffer& w_gate, const Buffer& w_up, Buffer& act,
                                                uint32_t M, uint32_t FF, uint32_t H,
                                                DType dt, float alpha_gate, float alpha_up,
                                                bool gelu, bool reuse_a_preq, bool emit_f16_preq) {
        (void)stream; (void)x; (void)w_gate; (void)w_up; (void)act;
        (void)M; (void)FF; (void)H; (void)dt; (void)alpha_gate; (void)alpha_up;
        (void)gelu; (void)reuse_a_preq; (void)emit_f16_preq;
        return Status::unimplemented(info().id + ": op_fused_gate_up_silu_scaled not implemented");
    }

    // Optional fused Q + (optional Gate) + K + V projection sharing one FP16x2 activation & 1 launch.
    virtual Status op_fused_qkvg(Stream& stream, const Buffer& x,
                                 const Buffer& wq, const Buffer* wg, const Buffer& wk, const Buffer& wv,
                                 Buffer& q, Buffer* gate, Buffer& k, Buffer& v,
                                 uint32_t M, uint32_t nq, uint32_t ng, uint32_t nk, uint32_t nv, uint32_t K,
                                 DType dt, float aq, float ag, float ak, float av, bool reuse_a_preq) {
        (void)stream; (void)x; (void)wq; (void)wg; (void)wk; (void)wv;
        (void)q; (void)gate; (void)k; (void)v;
        (void)M; (void)nq; (void)ng; (void)nk; (void)nv; (void)K;
        (void)dt; (void)aq; (void)ag; (void)ak; (void)av; (void)reuse_a_preq;
        return Status::unimplemented(info().id + ": op_fused_qkvg not implemented");
    }

    // Fused sandwich post-norm + residual add (+ optional layer_scalar) + optional next pre-norm (+ FP16x2/Q8_1 prequant).
    virtual Status op_postnorm_add_prenorm(Stream& stream,
                                           const Buffer& x, const Buffer& h_in,
                                           const Buffer& w_post, const Buffer& w_pre,
                                           Buffer& h_out, Buffer& y_out,
                                           uint32_t rows, uint32_t cols,
                                           float post_eps, float pre_eps, bool add_one,
                                           bool emit_f16_preq,
                                           float layer_scalar = 1.0f,
                                           bool emit_q8_preq = false,
                                           bool skip_prenorm = false,
                                           int post_add_one_override = -1) {
        (void)stream; (void)x; (void)h_in; (void)w_post; (void)w_pre;
        (void)h_out; (void)y_out; (void)rows; (void)cols;
        (void)post_eps; (void)pre_eps; (void)add_one; (void)emit_f16_preq;
        (void)layer_scalar; (void)emit_q8_preq; (void)skip_prenorm; (void)post_add_one_override;
        return Status::unimplemented(info().id + ": op_postnorm_add_prenorm not implemented");
    }

    // Fused F32 GEMV + GeLU(gate) * strided U slice (eliminates PLE slice copy + gate GEMV + GeLU*mul).
    virtual Status op_gemv_f32_gelu_mul(Stream& stream,
                                        const Buffer& a, const Buffer& b,
                                        const Buffer& u, uint32_t u_off, uint32_t u_stride,
                                        Buffer& out, uint32_t M, uint32_t N, uint32_t K) {
        (void)stream; (void)a; (void)b; (void)u; (void)u_off; (void)u_stride;
        (void)out; (void)M; (void)N; (void)K;
        return Status::unimplemented(info().id + ": op_gemv_f32_gelu_mul not implemented");
    }

    // Optional fused Q + K + V projections sharing one input quantization & parallel barrier.
    virtual Status op_fused_qkv(Stream& stream, const Buffer& x,
                                const Buffer& wq, const Buffer& wk, const Buffer& wv,
                                Buffer& q, Buffer& k, Buffer& v,
                                uint32_t M, uint32_t Q_dim, uint32_t KV_dim, uint32_t H,
                                DType q_dt, DType k_dt, DType v_dt) {
        (void)stream; (void)x; (void)wq; (void)wk; (void)wv; (void)q; (void)k; (void)v;
        (void)M; (void)Q_dim; (void)KV_dim; (void)H; (void)q_dt; (void)k_dt; (void)v_dt;
        return Status::unimplemented(info().id + ": op_fused_qkv not implemented");
    }

    // Fused residual add + RMSNorm: h_out = a + b; y_norm = rmsnorm(h_out, w).
    virtual Status op_add_rmsnorm(Stream& stream, const Buffer& a, const Buffer& b,
                                  const Buffer& w, Buffer& h_out, Buffer& y_norm,
                                  const RmsNormParams& params) {
        Status st = op_add(stream, a, b, h_out, {.count = params.rows * params.cols});
        if (!st) return st;
        return op_rmsnorm(stream, h_out, w, y_norm, params);
    }

    // Fused post-sublayer RMSNorm + residual add + next pre-sublayer RMSNorm (Gemma 2/3/4, Muse Glimmer):
    //   h_out = a + rmsnorm(b, w_post, post_eps, post_add_one)
    //   y_norm = rmsnorm(h_out, w_next, next_eps, next_add_one)
    virtual Status op_postnorm_add_rmsnorm(Stream& stream, const Buffer& a, const Buffer& b,
                                           const Buffer& w_post, const Buffer& w_next,
                                           Buffer& h_out, Buffer& y_norm,
                                           uint32_t rows, uint32_t cols,
                                           float post_eps, bool post_add_one,
                                           float next_eps, bool next_add_one) {
        auto tmp = allocate(static_cast<std::size_t>(rows) * cols * sizeof(float), MemDomain::DeviceLocal);
        if (!tmp) return tmp.status();
        Status st = op_rmsnorm(stream, b, w_post, **tmp,
                               {.rows = rows, .cols = cols, .eps = post_eps, .add_one = post_add_one});
        if (!st) return st;
        return op_add_rmsnorm(stream, a, **tmp, w_next, h_out, y_norm,
                              {.rows = rows, .cols = cols, .eps = next_eps, .add_one = next_add_one});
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
        const Buffer* q_final = q_in;
        const Buffer* k_final = k_in;
        BufferPtr q_out_buf, k_out_buf;
        if (p.theta > 0.0f) {
            auto q_out = allocate(q.size_bytes(), MemDomain::DeviceLocal);
            if (!q_out) return q_out.status();
            auto k_out = allocate(k.size_bytes(), MemDomain::DeviceLocal);
            if (!k_out) return k_out.status();
            st = op_rope(stream, *q_in, **q_out,
                         {.tokens = p.tokens, .n_heads = p.n_q_heads, .head_dim = p.head_dim,
                          .pos_offset = p.pos_offset, .theta = p.theta, .neox_style = p.neox_style,
                          .rope_dim = p.rope_dim, .rope_proportional = p.rope_proportional});
            if (!st) return st;
            st = op_rope(stream, *k_in, **k_out,
                         {.tokens = p.tokens, .n_heads = p.n_kv_heads, .head_dim = p.head_dim,
                          .pos_offset = p.pos_offset, .theta = p.theta, .neox_style = p.neox_style,
                          .rope_dim = p.rope_dim, .rope_proportional = p.rope_proportional});
            if (!st) return st;
            q_out_buf = std::move(*q_out);
            k_out_buf = std::move(*k_out);
            q_final = q_out_buf.get();
            k_final = k_out_buf.get();
        }
        const Buffer* q_copy = q_final;
        const Buffer* k_copy = k_final;
        if (q_copy == &q && k_copy == &k) return Status::ok();
        if ((q_copy == &q || copy_buffer(stream, *q_copy, 0, q, 0, q.size_bytes()).is_ok()) &&
            (k_copy == &k || copy_buffer(stream, *k_copy, 0, k, 0, k.size_bytes()).is_ok())) {
            return Status::ok();
        }
        std::vector<uint8_t> tmp_bytes(std::max(q.size_bytes(), k.size_bytes()));
        if (q_copy != &q) {
            if (!(st = copy_from_device(tmp_bytes.data(), *q_copy, 0, q.size_bytes()))) return st;
            if (!(st = copy_to_device(q, 0, tmp_bytes.data(), q.size_bytes()))) return st;
        }
        if (k_copy != &k) {
            if (!(st = copy_from_device(tmp_bytes.data(), *k_copy, 0, k.size_bytes()))) return st;
            if (!(st = copy_to_device(k, 0, tmp_bytes.data(), k.size_bytes()))) return st;
        }
        return Status::ok();
    }

    // On-device KV quantize/rotate/store (returns unimplemented when backend defers to host staging).
    // Fused Q/K RMSNorm + RoPE + direct KV-cache quantize/store (eliminates 1 launch, 1 barrier,
    // and full K global write/read round-trip per layer!). Returns unimplemented if unsupported.
    virtual Status op_qk_norm_rope_kv_store(Stream& stream, Buffer& q,
                                            const Buffer& k_src, const Buffer& v_src,
                                            const Buffer* q_norm_w, const Buffer* k_norm_w,
                                            Buffer& k_dst, Buffer& v_dst,
                                            const QkNormRopeParams& p, KVDType kv_dtype) {
        (void)stream; (void)q; (void)k_src; (void)v_src; (void)q_norm_w; (void)k_norm_w;
        (void)k_dst; (void)v_dst; (void)p; (void)kv_dtype;
        return Status::unimplemented(info().id + ": op_qk_norm_rope_kv_store not implemented");
    }

    virtual Status op_kv_store(Stream& stream, const Buffer& k_src, const Buffer& v_src,
                               Buffer& k_dst, Buffer& v_dst, const KvStoreParams& params) {
        (void)stream; (void)k_src; (void)v_src; (void)k_dst; (void)v_dst; (void)params;
        return Status::unimplemented(info().id + ": op_kv_store not implemented");
    }

    // Optional Qwen4-Exp Hyper-Connection, Gated Attention, GDN, and Fused Stacked-Expert MoE ops.
    virtual Status op_hc_enter(Stream& stream, const Buffer& x, Buffer& h, const HcParams& p) {
        (void)stream; (void)x; (void)h; (void)p;
        return Status::unimplemented(info().id + ": op_hc_enter not implemented");
    }
    virtual Status op_hc_norm(Stream& stream, const Buffer& h, const Buffer& w, Buffer& n_out, const HcParams& p) {
        (void)stream; (void)h; (void)w; (void)n_out; (void)p;
        return Status::unimplemented(info().id + ": op_hc_norm not implemented");
    }
    virtual Status op_hc_split_gate(Stream& stream, const Buffer& lo_inj, Buffer& lo, Buffer* inj, const HcParams& p) {
        (void)stream; (void)lo_inj; (void)lo; (void)inj; (void)p;
        return Status::unimplemented(info().id + ": op_hc_split_gate not implemented");
    }
    virtual Status op_hc_mix(Stream& stream, const Buffer& n_in, const Buffer& gate, Buffer& x_out, const HcParams& p) {
        (void)stream; (void)n_in; (void)gate; (void)x_out; (void)p;
        return Status::unimplemented(info().id + ": op_hc_mix not implemented");
    }
    virtual Status op_hc_write(Stream& stream, const Buffer& y, const Buffer& inj, Buffer& h, const HcParams& p) {
        (void)stream; (void)y; (void)inj; (void)h; (void)p;
        return Status::unimplemented(info().id + ": op_hc_write not implemented");
    }
    // Optional fused HC (prev_write +) norm + down_inject + split + up + mix in 3 launches!
    virtual Status op_hc_read_fused(Stream& stream, Buffer& h,
                                    const Buffer* prev_y, const Buffer* prev_inj,
                                    const Buffer& w_norm, const Buffer& w_down_inj, const Buffer& w_up,
                                    Buffer& x_out, Buffer& inj_out, const HcParams& p) {
        (void)stream; (void)h; (void)prev_y; (void)prev_inj; (void)w_norm;
        (void)w_down_inj; (void)w_up; (void)x_out; (void)inj_out; (void)p;
        return Status::unimplemented(info().id + ": op_hc_read_fused not implemented");
    }
    virtual Status op_q_gate_split(Stream& stream, const Buffer& qg, Buffer& q, Buffer& gate,
                                   const QGateSplitParams& p) {
        (void)stream; (void)qg; (void)q; (void)gate; (void)p;
        return Status::unimplemented(info().id + ": op_q_gate_split not implemented");
    }
    virtual Status op_sigmoid_mul(Stream& stream, const Buffer& gate, Buffer& y, const SigmoidMulParams& p) {
        (void)stream; (void)gate; (void)y; (void)p;
        return Status::unimplemented(info().id + ": op_sigmoid_mul not implemented");
    }
    virtual Status op_gdn_step(Stream& stream,
                               const Buffer& qkvz, const Buffer* z_sep,
                               const Buffer& ba, const Buffer* alpha_sep,
                               const Buffer& conv_w, const Buffer* a_log,
                               const Buffer* dt_bias, const Buffer* norm_w,
                               Buffer& conv_state, Buffer& ssm_state,
                               Buffer& out, const GdnGpuParams& p,
                               Buffer* snap_conv = nullptr, Buffer* snap_ssm = nullptr) {
        (void)stream; (void)qkvz; (void)z_sep; (void)ba; (void)alpha_sep;
        (void)conv_w; (void)a_log; (void)dt_bias; (void)norm_w;
        (void)conv_state; (void)ssm_state; (void)out; (void)p;
        (void)snap_conv; (void)snap_ssm;
        return Status::unimplemented(info().id + ": op_gdn_step not implemented");
    }
    virtual Status op_ple_gate_conv_add(Stream& stream,
                                        const Buffer& k_proj, const Buffer& v_proj,
                                        const Buffer& w_norm_key, const Buffer& w_norm_query,
                                        const Buffer& w_norm_conv, const Buffer& w_conv1d,
                                        Buffer& conv_hist, Buffer& h_stream,
                                        const PleGpuParams& p) {
        (void)stream; (void)k_proj; (void)v_proj; (void)w_norm_key; (void)w_norm_query;
        (void)w_norm_conv; (void)w_conv1d; (void)conv_hist; (void)h_stream; (void)p;
        return Status::unimplemented(info().id + ": op_ple_gate_conv_add not implemented");
    }
    virtual Status op_moe_fused_ffn(Stream& stream,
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
                                    const Buffer* host_gate_exps = nullptr) {
        (void)stream; (void)x; (void)router_logits; (void)gate_exps;
        (void)up_exps; (void)down_exps; (void)out; (void)p;
        (void)shexp_gate; (void)shexp_up; (void)shexp_down; (void)shexp_gate_inp;
        (void)router_bias; (void)expert_slot_map;
        (void)host_up_exps; (void)host_down_exps; (void)host_gate_exps;
        (void)cputail_slot_dev; (void)cputail_dseq; (void)cputail_hits;
        return Status::unimplemented(info().id + ": op_moe_fused_ffn not implemented");
    }
    virtual Status op_cputail_merge_add(Stream& stream, void* cputail_slot_dev,
                                        uint32_t* cputail_dseq, Buffer& out, uint32_t count) {
        (void)stream; (void)cputail_slot_dev; (void)cputail_dseq; (void)out; (void)count;
        return Status::unimplemented(info().id + ": op_cputail_merge_add not implemented");
    }

    // Optional NemoChonk static multi-stream Hyper-Connection read/write & soft-clamped ReLU^2.
    virtual Status op_hc_static_read(Stream& stream, const Buffer& h_streams,
                                     const Buffer& w_read, const Buffer& norm_w,
                                     Buffer& x_out, const HcParams& p) {
        (void)stream; (void)h_streams; (void)w_read; (void)norm_w; (void)x_out; (void)p;
        return Status::unimplemented(info().id + ": op_hc_static_read not implemented");
    }
    virtual Status op_hc_static_write(Stream& stream, Buffer& h_streams,
                                      const Buffer& mix_w, const Buffer& w_write,
                                      const Buffer& y, const HcParams& p) {
        (void)stream; (void)h_streams; (void)mix_w; (void)w_write; (void)y; (void)p;
        return Status::unimplemented(info().id + ": op_hc_static_write not implemented");
    }
    virtual Status op_relu_clamp_sqr(Stream& stream, const Buffer& x, Buffer& y,
                                     uint32_t count, float cap) {
        (void)stream; (void)x; (void)y; (void)count; (void)cap;
        return Status::unimplemented(info().id + ": op_relu_clamp_sqr not implemented");
    }

    // Optional multi-slot CUDA/HIP Graph capture & replay (slot 0 = trunk/decode, slots 1..3 = MTP draft/verify).
    virtual bool supports_decode_graph() const noexcept { return false; }
    virtual Status begin_decode_graph_capture(uint32_t pos_offset, uint32_t slot = 0u) {
        (void)pos_offset; (void)slot;
        return Status::unimplemented(info().id + ": decode graph capture not supported");
    }
    virtual Status end_decode_graph_capture(uint32_t slot = 0u) {
        (void)slot;
        return Status::unimplemented(info().id + ": decode graph capture not supported");
    }
    virtual Status launch_decode_graph(uint32_t pos_offset, uint32_t slot = 0u) {
        (void)pos_offset; (void)slot;
        return Status::unimplemented(info().id + ": decode graph launch not supported");
    }
    virtual void invalidate_decode_graph(uint32_t slot = 0xFFFFFFFFu) noexcept { (void)slot; }
    virtual void trim_prefill_scratch() noexcept {}

    // Optional on-device F32 argmax (returns winning index via 4-byte D2H instead of 1MB logits copy!).
    virtual StatusOr<int32_t> op_argmax(Stream& stream, const Buffer& x, uint32_t count) {
        (void)stream; (void)x; (void)count;
        return Status::unimplemented(info().id + ": op_argmax not implemented");
    }
    // Optional on-device batched F32 argmax over `rows` rows of `cols` elements (4 bytes/row D2H!).
    virtual StatusOr<std::vector<int32_t>> op_argmax_rows(Stream& stream, const Buffer& x,
                                                          uint32_t rows, uint32_t cols) {
        (void)stream; (void)x; (void)rows; (void)cols;
        return Status::unimplemented(info().id + ": op_argmax_rows not implemented");
    }

    // Optional graph-capturable batched F32 argmax over [rows, cols] -> out_ids[rows], out_vals[rows].
    virtual Status op_argmax_batch_launch(Stream& stream, const Buffer& x, uint32_t rows, uint32_t cols) {
        (void)stream; (void)x; (void)rows; (void)cols;
        return Status::unimplemented(info().id + ": op_argmax_batch not implemented");
    }
    virtual Status op_argmax_batch_read(Stream& stream, uint32_t rows, int32_t* out_ids, float* out_vals) {
        (void)stream; (void)rows; (void)out_ids; (void)out_vals;
        return Status::unimplemented(info().id + ": op_argmax_batch not implemented");
    }

    // Compact per-row survivor set extracted on GPU for exact lossless temperature > 0 sampling
    // without downloading full [rows, vocab] float32 logit matrices over PCIe.
    struct LogitFilterRow {
        static constexpr uint32_t kCap = 256u;
        float max_val = -3.402823466e+38f;
        float sum_exp = 0.0f;
        uint32_t count = 0u;
        uint32_t pad = 0u;
        int32_t ids[kCap];
        float vals[kCap];
    };
    virtual Status op_logit_filter_batch_launch(Stream& stream, const Buffer& x, uint32_t rows, uint32_t cols,
                                                float inv_temp, float keep_delta, float tail_delta, float softcap) {
        (void)stream; (void)x; (void)rows; (void)cols;
        (void)inv_temp; (void)keep_delta; (void)tail_delta; (void)softcap;
        return Status::unimplemented(info().id + ": op_logit_filter_batch not implemented");
    }
    virtual Status op_logit_filter_batch_read(Stream& stream, uint32_t rows, LogitFilterRow* out_rows) {
        (void)stream; (void)rows; (void)out_rows;
        return Status::unimplemented(info().id + ": op_logit_filter_batch not implemented");
    }

    // Quantizes an on-device weight matrix [N, K] into compact 2-bit asymmetric group-64 format
    // (U2G64: [N*(K/4) bytes packed codes] + [N*(K/64)*4 bytes half2(scale, min)]) for MTP draft lm_head.
    virtual Status op_quantize_u2g64(Stream& stream, const Buffer& src, Buffer& dst,
                                     uint32_t N, uint32_t K, DType src_dtype) {
        (void)stream; (void)src; (void)dst; (void)N; (void)K; (void)src_dtype;
        return Status::unimplemented(info().id + ": op_quantize_u2g64 not implemented");
    }
    // Ultra-fast M=1 GEMV against U2G64 quantized weights: C[N] = A[K] @ B_u2g64[N, K]^T.
    virtual Status op_gemv_u2g64_m1(Stream& stream, const Buffer& a, const Buffer& b_u2g64, Buffer& c,
                                    uint32_t N, uint32_t K) {
        (void)stream; (void)a; (void)b_u2g64; (void)c; (void)N; (void)K;
        return Status::unimplemented(info().id + ": op_gemv_u2g64_m1 not implemented");
    }
    // Fused U2G64 M=1 coarse scan + Top-16 EXACT full-precision rerank -> populates argmax_batch[0].
    virtual Status op_gemv_u2g64_rerank_argmax_launch(Stream& stream, const Buffer& a,
                                                      const Buffer& b_u2g64, const Buffer& b_full,
                                                      DType full_dtype, Buffer& logits_scratch,
                                                      uint32_t N, uint32_t K) {
        (void)stream; (void)a; (void)b_u2g64; (void)b_full; (void)full_dtype; (void)logits_scratch;
        (void)N; (void)K;
        return Status::unimplemented(info().id + ": op_gemv_u2g64_rerank_argmax_launch not implemented");
    }
    // 4-bit asymmetric group-64 (U4G64: 4.5 bits/w) quantize & rerank-argmax for zero-loss Qwen4 drafting!
    virtual Status op_quantize_u4g64(Stream& stream, const Buffer& src, Buffer& dst,
                                     uint32_t N, uint32_t K, DType src_dtype) {
        (void)stream; (void)src; (void)dst; (void)N; (void)K; (void)src_dtype;
        return Status::unimplemented(info().id + ": op_quantize_u4g64 not implemented");
    }
    virtual Status op_gemv_u4g64_rerank_argmax_launch(Stream& stream, const Buffer& a,
                                                      const Buffer& b_u4g64, const Buffer& b_full,
                                                      DType full_dtype, Buffer& logits_scratch,
                                                      uint32_t N, uint32_t K) {
        (void)stream; (void)a; (void)b_u4g64; (void)b_full; (void)full_dtype; (void)logits_scratch;
        (void)N; (void)K;
        return Status::unimplemented(info().id + ": op_gemv_u4g64_rerank_argmax_launch not implemented");
    }
    virtual StatusOr<int32_t> op_argmax_offset(Stream& stream, const Buffer& x,
                                               std::size_t elem_offset, uint32_t count) {
        if (elem_offset == 0u) return op_argmax(stream, x, count);
        (void)stream; (void)x; (void)count;
        return Status::unimplemented(info().id + ": op_argmax_offset not implemented");
    }
    virtual Status read_argmax_results(Stream& stream, int32_t* dst, uint32_t rows) {
        (void)stream; (void)dst; (void)rows;
        return Status::unimplemented(info().id + ": read_argmax_results not implemented");
    }

    // Optional 2-bit symmetric + top-128 exact-reranked MTP draft LM head (~72 MiB VRAM, 0.09 ms vs 0.60 ms!).
    virtual Status op_build_draft_head_1bit(Stream& stream, const Buffer& lm_head_w, DType w_dtype,
                                            uint32_t vocab, uint32_t K,
                                            Buffer& out_signs, Buffer& out_scales) {
        (void)stream; (void)lm_head_w; (void)w_dtype; (void)vocab; (void)K;
        (void)out_signs; (void)out_scales;
        return Status::unimplemented(info().id + ": op_build_draft_head_1bit not implemented");
    }
    virtual Status op_draft_head_1bit_argmax_launch(Stream& stream, const Buffer& x,
                                                    const Buffer& signs, const Buffer& scales,
                                                    const Buffer& lm_head_w, DType w_dtype,
                                                    uint32_t vocab, uint32_t K) {
        (void)stream; (void)x; (void)signs; (void)scales; (void)lm_head_w; (void)w_dtype;
        (void)vocab; (void)K;
        return Status::unimplemented(info().id + ": op_draft_head_1bit_argmax_launch not implemented");
    }
    virtual StatusOr<int32_t> op_draft_head_1bit_argmax(Stream& stream, const Buffer& x,
                                                        const Buffer& signs, const Buffer& scales,
                                                        const Buffer& lm_head_w, DType w_dtype,
                                                        uint32_t vocab, uint32_t K) {
        (void)stream; (void)x; (void)signs; (void)scales; (void)lm_head_w; (void)w_dtype;
        (void)vocab; (void)K;
        return Status::unimplemented(info().id + ": op_draft_head_1bit_argmax not implemented");
    }

    // Compact Blackwell planar+swizzled NVFP4 buffer metadata (for pinned-RAM async layer streaming).
    struct Nvfp4PlanarInfo {
        bool active = false;
        uint32_t N = 0;
        uint32_t N_pad = 0;
        uint32_t K = 0;
        std::size_t sf_offset = 0;
        float scale2 = 1.0f;
    };
    virtual StatusOr<Nvfp4PlanarInfo> get_nvfp4_planar_info(const Buffer& buf) const {
        (void)buf;
        return Status::unimplemented(info().id + ": get_nvfp4_planar_info not implemented");
    }
    virtual Status set_nvfp4_planar_info(Buffer& buf, const Nvfp4PlanarInfo& pinfo) {
        (void)buf; (void)pinfo;
        return Status::unimplemented(info().id + ": set_nvfp4_planar_info not implemented");
    }

    // DFlash2 block-diffusion speculative decoding GPU primitives.
    virtual Status op_dflash_tap_copy(Stream& stream, const Buffer& residual, Buffer& tap_src,
                                      uint32_t src_row_start, uint32_t rows, uint32_t hidden,
                                      uint32_t tap_idx, uint32_t n_taps) {
        (void)stream; (void)residual; (void)tap_src; (void)src_row_start;
        (void)rows; (void)hidden; (void)tap_idx; (void)n_taps;
        return Status::unimplemented(info().id + ": op_dflash_tap_copy not implemented");
    }
    virtual Status op_dflash_conv(Stream& stream, const Buffer& x, const Buffer& coef,
                                  const Buffer& base_kernel, Buffer& out,
                                  uint32_t rows, uint32_t hidden, uint32_t coef_pitch,
                                  uint32_t coef_col_off, uint32_t base_row_off,
                                  uint32_t taps, uint32_t group_size, uint32_t block_size) {
        (void)stream; (void)x; (void)coef; (void)base_kernel; (void)out;
        (void)rows; (void)hidden; (void)coef_pitch; (void)coef_col_off;
        (void)base_row_off; (void)taps; (void)group_size; (void)block_size;
        return Status::unimplemented(info().id + ": op_dflash_conv not implemented");
    }
    virtual Status op_dflash_conv_add_rmsnorm(Stream& stream, const Buffer& h, const Buffer& coef,
                                              const Buffer& base_kernel, Buffer& x_res,
                                              const Buffer& norm_w, Buffer& y_norm,
                                              uint32_t rows, uint32_t hidden, uint32_t coef_pitch,
                                              uint32_t coef_col_off, uint32_t base_row_off,
                                              uint32_t taps, uint32_t group_size, uint32_t block_size,
                                              float eps) {
        (void)stream; (void)h; (void)coef; (void)base_kernel; (void)x_res; (void)norm_w; (void)y_norm;
        (void)rows; (void)hidden; (void)coef_pitch; (void)coef_col_off; (void)base_row_off;
        (void)taps; (void)group_size; (void)block_size; (void)eps;
        return Status::unimplemented(info().id + ": op_dflash_conv_add_rmsnorm not implemented");
    }
    virtual Status op_dflash_kv_store(Stream& stream, const Buffer& k_f32, const Buffer& v_f32,
                                      Buffer& ctx_k_f16, Buffer& ctx_v_f16,
                                      uint32_t rows, uint32_t kv_dim,
                                      uint32_t pos_start, uint32_t window) {
        (void)stream; (void)k_f32; (void)v_f32; (void)ctx_k_f16; (void)ctx_v_f16;
        (void)rows; (void)kv_dim; (void)pos_start; (void)window;
        return Status::unimplemented(info().id + ": op_dflash_kv_store not implemented");
    }
    virtual Status op_dflash_attn(Stream& stream, const Buffer& q_f32,
                                  const Buffer& ctx_k_f16, const Buffer& ctx_v_f16,
                                  const Buffer& blk_k_f32, const Buffer& blk_v_f32,
                                  Buffer& out_f32, uint32_t rows,
                                  uint32_t ctx_start_pos, uint32_t ctx_end_pos,
                                  uint32_t q_pos_start, uint32_t window,
                                  uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                                  float scale) {
        (void)stream; (void)q_f32; (void)ctx_k_f16; (void)ctx_v_f16; (void)blk_k_f32; (void)blk_v_f32;
        (void)out_f32; (void)rows; (void)ctx_start_pos; (void)ctx_end_pos; (void)q_pos_start;
        (void)window; (void)n_heads; (void)n_kv_heads; (void)head_dim; (void)scale;
        return Status::unimplemented(info().id + ": op_dflash_attn not implemented");
    }
    virtual Status op_row_topk(Stream& stream, const Buffer& logits,
                               Buffer& out_ids, Buffer& out_vals,
                               uint32_t rows, uint32_t cols, uint32_t k) {
        (void)stream; (void)logits; (void)out_ids; (void)out_vals;
        (void)rows; (void)cols; (void)k;
        return Status::unimplemented(info().id + ": op_row_topk not implemented");
    }
    virtual Status op_gemm_nf2g32(Stream& stream, const Buffer& a, const Buffer& b_nf2,
                                  Buffer& c, uint32_t M, uint32_t N, uint32_t K,
                                  std::size_t sc_offset, float alpha = 1.0f) {
        (void)stream; (void)a; (void)b_nf2; (void)c; (void)M; (void)N; (void)K;
        (void)sc_offset; (void)alpha;
        return Status::unimplemented(info().id + ": op_gemm_nf2g32 not implemented");
    }
    virtual Status op_fused_gate_up_silu_nf2g32(Stream& stream, const Buffer& a,
                                                const Buffer& w_gate, std::size_t sc_off_g,
                                                const Buffer& w_up, std::size_t sc_off_u,
                                                Buffer& act_out, uint32_t M, uint32_t N, uint32_t K) {
        (void)stream; (void)a; (void)w_gate; (void)sc_off_g; (void)w_up; (void)sc_off_u;
        (void)act_out; (void)M; (void)N; (void)K;
        return Status::unimplemented(info().id + ": op_fused_gate_up_silu_nf2g32 not implemented");
    }

    // Inkling 2 / Inkling 2 Mini (inkling2_loop) architecture primitives.
    // 1. Block Attention Residuals mix: s_i = rms(states[i], eps); p = softmax((s_i . query) / sqrt(H)); out = sum p_i * s_i.
    virtual Status op_inkling2_attn_res_mix(Stream& stream, const Buffer* const* states, uint32_t n_states,
                                            const Buffer& query, Buffer& out,
                                            uint32_t M, uint32_t n_queries, uint32_t H, float eps) {
        (void)stream; (void)states; (void)n_states; (void)query; (void)out;
        (void)M; (void)n_queries; (void)H; (void)eps;
        return Status::unimplemented(info().id + ": op_inkling2_attn_res_mix not implemented");
    }
    // 2. Stateful causal short convolution with residual & optional per-head dynamic taps:
    //    out[t] = (x[t] + sum_{lag=0..k-1} x[t-lag] * (taps[lag] + dyn[t,h,lag])) / sqrt((has_dyn?2:1)*k + 1).
    virtual Status op_inkling2_sconv_res(Stream& stream, const Buffer& x, const Buffer& taps,
                                         const Buffer* dyn_taps, Buffer& state, Buffer& out,
                                         uint32_t M, uint32_t C, uint32_t n_heads, uint32_t kconv,
                                         bool advance_state = true) {
        (void)stream; (void)x; (void)taps; (void)dyn_taps; (void)state; (void)out;
        (void)M; (void)C; (void)n_heads; (void)kconv; (void)advance_state;
        return Status::unimplemented(info().id + ": op_inkling2_sconv_res not implemented");
    }
    // 3. Fused Q/K/R L2-clip + optional log-position tau + weightless V RMSNorm + quantized KV store.
    virtual Status op_inkling2_l2clip_vnorm_kv_store(Stream& stream,
                                                     Buffer& q, const Buffer& q_scale,
                                                     const Buffer& k_src, const Buffer& v_src,
                                                     Buffer& r, const Buffer& r_scale,
                                                     Buffer& k_dst, Buffer& v_dst,
                                                     uint32_t M, uint32_t pos_offset,
                                                     uint32_t nh, uint32_t nkv, uint32_t hd, uint32_t d_rel,
                                                     float qk_clip, float rel_clip,
                                                     float log_n_floor, float log_alpha, float eps,
                                                     KVDType kv_dtype) {
        (void)stream; (void)q; (void)q_scale; (void)k_src; (void)v_src; (void)r; (void)r_scale;
        (void)k_dst; (void)v_dst; (void)M; (void)pos_offset; (void)nh; (void)nkv; (void)hd; (void)d_rel;
        (void)qk_clip; (void)rel_clip; (void)log_n_floor; (void)log_alpha; (void)eps; (void)kv_dtype;
        return Status::unimplemented(info().id + ": op_inkling2_l2clip_vnorm_kv_store not implemented");
    }
    // 4. Relative-bias + attention-sink GQA attention with fused sigmoid(gate) output gating.
    virtual Status op_inkling2_attn_rel_sink(Stream& stream, const Buffer& q,
                                             const Buffer& k_cache, const Buffer& v_cache,
                                             const Buffer& r, const Buffer& rel_proj,
                                             const Buffer& sink, const Buffer& gate, Buffer& out,
                                             uint32_t M, uint32_t seq_kv, uint32_t pos_offset,
                                             uint32_t nh, uint32_t nkv, uint32_t hd, uint32_t d_rel,
                                             uint32_t extent, uint32_t window, KVDType kv_dtype) {
        (void)stream; (void)q; (void)k_cache; (void)v_cache; (void)r; (void)rel_proj;
        (void)sink; (void)gate; (void)out; (void)M; (void)seq_kv; (void)pos_offset;
        (void)nh; (void)nkv; (void)hd; (void)d_rel; (void)extent; (void)window; (void)kv_dtype;
        return Status::unimplemented(info().id + ": op_inkling2_attn_rel_sink not implemented");
    }
    // 5. Controller input concat: writes [rms(x, eps) | rms(msg, eps)] into [M, 2*H].
    virtual Status op_inkling2_rms_concat(Stream& stream, const Buffer& x, const Buffer& msg,
                                          Buffer& out, uint32_t M, uint32_t H, float eps) {
        (void)stream; (void)x; (void)msg; (void)out; (void)M; (void)H; (void)eps;
        return Status::unimplemented(info().id + ": op_inkling2_rms_concat not implemented");
    }
    // 6. Controller gated blend: out = x - tanh(f)*x + tanh(g)*msg.
    virtual Status op_inkling2_controller_blend(Stream& stream, const Buffer& x, const Buffer& msg,
                                                const Buffer& forget_in, const Buffer& gain_in,
                                                Buffer& out, uint32_t M, uint32_t H) {
        (void)stream; (void)x; (void)msg; (void)forget_in; (void)gain_in; (void)out; (void)M; (void)H;
        return Status::unimplemented(info().id + ": op_inkling2_controller_blend not implemented");
    }
    // 7. SiTU gated activation with gate & up softcaps:
    //    out = (gate_cap > 0 ? gate_cap*tanh(g/gate_cap) : g) * sigmoid(g) * (up_cap > 0 ? up_cap*tanh(u/up_cap) : u).
    virtual Status op_inkling2_situ_mul(Stream& stream, const Buffer& gate, const Buffer& up,
                                        Buffer& out, std::size_t count,
                                        float gate_cap, float up_cap) {
        (void)stream; (void)gate; (void)up; (void)out; (void)count; (void)gate_cap; (void)up_cap;
        return Status::unimplemented(info().id + ": op_inkling2_situ_mul not implemented");
    }

    // Direct single-allocation load-time upload of N%128==0 planar NVFP4 weights into one concatenated GPU buffer
    // using bounded pinned host staging (zero temporary GPU allocations). Populates out_views[i] as RAII sub-views
    // pointing directly into the returned concatenated buffer with bit-identical packed codes and swizzled scales.
    virtual StatusOr<BufferPtr> upload_concat_nvfp4_weights(const void* const* srcs, const uint64_t* rows,
                                                            uint32_t count, uint64_t cols, MemDomain domain,
                                                            std::vector<BufferPtr>& out_views,
                                                            std::vector<float>& out_rel_scales) {
        (void)srcs; (void)rows; (void)count; (void)cols; (void)domain;
        (void)out_views; (void)out_rel_scales;
        return Status::unimplemented(info().id + ": upload_concat_nvfp4_weights not implemented");
    }

    // Fused prefill NVFP4 FFN: single [M, 2*FF] Gate+Up GEMM (FP16/F32 scratch) -> fused SiLU/GeLU*mul->NVFP4 -> Down GEMM.
    virtual Status op_fused_ffn_nvfp4(Stream& stream, const Buffer& x,
                                      const Buffer& w_gate_up_cat, const Buffer& w_down,
                                      Buffer& scratch_gu, Buffer& out,
                                      uint32_t M, uint32_t FF, uint32_t H,
                                      float rel_g, float rel_u, float alpha_d, bool gelu) {
        (void)stream; (void)x; (void)w_gate_up_cat; (void)w_down; (void)scratch_gu; (void)out;
        (void)M; (void)FF; (void)H; (void)rel_g; (void)rel_u; (void)alpha_d; (void)gelu;
        return Status::unimplemented(info().id + ": op_fused_ffn_nvfp4 not implemented");
    }

    // Fused prefill NVFP4 Q+G+K+V concatenated GEMM + 1-pass split & per-slice rescale.
    virtual Status op_fused_qkvg_cat_nvfp4(Stream& stream, const Buffer& x,
                                           const Buffer& w_cat, Buffer& scratch_cat,
                                           Buffer* const* outs, const uint32_t* ns,
                                           const float* rel_scales, uint32_t count,
                                           uint32_t M, uint32_t K) {
        (void)stream; (void)x; (void)w_cat; (void)scratch_cat; (void)outs;
        (void)ns; (void)rel_scales; (void)count; (void)M; (void)K;
        return Status::unimplemented(info().id + ": op_fused_qkvg_cat_nvfp4 not implemented");
    }

    // Fused sigmoid(gate) * y -> direct multi-plane NVFP4 quantization -> O_proj GEMM (zero DRAM round-trip).
    virtual Status op_sigmoid_mul_gemm(Stream& stream, const Buffer& gate, const Buffer& y,
                                       const Buffer& w_out, Buffer& out,
                                       uint32_t M, uint32_t N, uint32_t K,
                                       DType w_dt, float alpha) {
        (void)stream; (void)gate; (void)y; (void)w_out; (void)out;
        (void)M; (void)N; (void)K; (void)w_dt; (void)alpha;
        return Status::unimplemented(info().id + ": op_sigmoid_mul_gemm not implemented");
    }

protected:
    QsPolicy qs_policy_{};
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
