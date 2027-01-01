#pragma once

#include <atomic>

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "smoothinfer/hal.h"

namespace si::vk {

std::string vk_result_str(VkResult r);

inline bool env_flag_enabled(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v && v[0] == '1';
}

struct HcOpsPush {
    uint32_t mode;
    uint32_t p0;
    uint32_t p1;
    uint32_t p2;
    uint32_t p3;
    uint32_t flags;
    float eps;
};

struct PipelineBundle {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    uint32_t num_bindings = 0;
    uint32_t push_size = 0;
};

class VulkanDevice;

struct VkAllocHandle {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    std::size_t alloc_size = 0;
    MemDomain domain = MemDomain::DeviceLocal;
    void* mapped = nullptr;
    bool poolable = false;
};

class VulkanBuffer final : public Buffer {
public:
    VulkanBuffer(VulkanDevice& dev, VkDevice vk_dev, VkBuffer buf, VkDeviceMemory mem,
                 std::size_t size, std::size_t alloc_size, MemDomain domain, void* mapped,
                 bool dmabuf_exportable, bool poolable, PFN_vkGetMemoryFdKHR get_fd_fn)
        : dev_(dev),
          vk_dev_(vk_dev),
          buf_(buf),
          mem_(mem),
          size_(size),
          alloc_size_(alloc_size),
          domain_(domain),
          mapped_(mapped),
          dmabuf_exportable_(dmabuf_exportable),
          poolable_(poolable),
          get_fd_fn_(get_fd_fn) {}

    ~VulkanBuffer() override;

    Device& device() const noexcept override;
    std::size_t size_bytes() const noexcept override { return size_; }
    MemDomain domain() const noexcept override { return domain_; }
    void* host_ptr() const noexcept override { return mapped_; }
    void* native_handle() const noexcept override { return reinterpret_cast<void*>(buf_); }
    VkBuffer vk_buffer() const noexcept { return buf_; }

    int export_dmabuf_fd() const noexcept override {
        if (!dmabuf_exportable_ || !get_fd_fn_) return -1;
        VkMemoryGetFdInfoKHR info{};
        info.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR;
        info.memory = mem_;
        info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        int fd = -1;
        if (get_fd_fn_(vk_dev_, &info, &fd) != VK_SUCCESS) {
            return -1;
        }
        return fd;
    }

private:
    VulkanDevice& dev_;
    VkDevice vk_dev_ = VK_NULL_HANDLE;
    VkBuffer buf_ = VK_NULL_HANDLE;
    VkDeviceMemory mem_ = VK_NULL_HANDLE;
    std::size_t size_ = 0;
    std::size_t alloc_size_ = 0;
    MemDomain domain_ = MemDomain::DeviceLocal;
    void* mapped_ = nullptr;
    bool dmabuf_exportable_ = false;
    bool poolable_ = false;
    PFN_vkGetMemoryFdKHR get_fd_fn_ = nullptr;
};

class VulkanStream final : public Stream {
public:
    explicit VulkanStream(VulkanDevice& dev) : dev_(dev) {}
    Device& device() const noexcept override;
    Status synchronize() override;

private:
    VulkanDevice& dev_;
};

class VulkanDevice final : public Device {
public:
    VulkanDevice(VkInstance instance, VkPhysicalDevice phys, uint32_t index)
        : instance_(instance), phys_(phys), index_(index), stream_(*this) {}

    ~VulkanDevice() override;

    Status init();

    const DeviceInfo& info() const noexcept override { return info_; }
    DeviceInfo& mutable_info() noexcept override { return info_; }
    QsBackendCaps qs_caps() const noexcept override {
        QsBackendCaps caps{};
        caps.has_dp4a = has_dp4a_q8_;
        caps.has_fp16_mma = has_wmma_f16_;
        caps.has_int8_mma = has_wmma_i8_;
        caps.supports_packed_int4_kv = true;
        caps.supports_multiplane_gemm = false;
        caps.max_act_planes = 2u;
        caps.preferred_kv_arith = has_dp4a_q8_ ? QsArithmetic::GpuDp4a : QsArithmetic::ScalarF32;
        if (has_wmma_i8_) {
            caps.preferred_gemm_arith = QsArithmetic::GpuInt8Mma;
        } else if (has_wmma_f16_) {
            caps.preferred_gemm_arith = QsArithmetic::GpuFp16Wmma;
        } else if (has_dp4a_q8_) {
            caps.preferred_gemm_arith = QsArithmetic::GpuDp4a;
        } else {
            caps.preferred_gemm_arith = QsArithmetic::ScalarF32;
        }
        return caps;
    }
    void set_qs_policy(const QsPolicy& policy) noexcept override {
        qs_policy_ = policy;
    }

    uint64_t query_free_mem_bytes() const noexcept override;

    StatusOr<BufferPtr> allocate(std::size_t bytes, MemDomain domain) override;

    StatusOr<BufferPtr> import_dmabuf(int dmabuf_fd, std::size_t bytes) override;

    void release_buffer(VkAllocHandle h) noexcept;

    Status copy_to_device(Buffer& dst, std::size_t dst_offset,
                          const void* src, std::size_t bytes) override;

    Status copy_from_device(void* dst, const Buffer& src, std::size_t src_offset,
                            std::size_t bytes) override;

    Status copy_buffer(Stream&, const Buffer& src, std::size_t src_offset,
                       Buffer& dst, std::size_t dst_offset, std::size_t bytes) override;

    Stream& default_stream() noexcept override { return stream_; }

    Status synchronize() override;

    // -----------------------------------------------------------------------
    // Core compute op dispatches
    // -----------------------------------------------------------------------

    Status op_add(Stream&, const Buffer& a, const Buffer& b, Buffer& y,
                  const AddParams& p) override;

    Status op_add_rmsnorm(Stream&, const Buffer& a, const Buffer& b, const Buffer& w,
                          Buffer& h_out, Buffer& y_norm, const RmsNormParams& p) override;

    StatusOr<int32_t> op_argmax(Stream&, const Buffer& x, uint32_t count) override;

    StatusOr<std::vector<int32_t>> op_argmax_rows(Stream&, const Buffer& x,
                                                  uint32_t rows, uint32_t cols) override;

    Status op_fused_gate_up_silu(Stream& s, const Buffer& x,
                                 const Buffer& w_gate, const Buffer& w_up, Buffer& act,
                                 uint32_t M, uint32_t FF, uint32_t H,
                                 DType gate_dt, DType up_dt, bool gelu) override;

    Status op_fused_qkv(Stream& s, const Buffer& x,
                        const Buffer& wq, const Buffer& wk, const Buffer& wv,
                        Buffer& q, Buffer& k, Buffer& v,
                        uint32_t M, uint32_t Q_dim, uint32_t KV_dim, uint32_t H,
                        DType q_dt, DType k_dt, DType v_dt) override;

    Status op_silu_mul(Stream&, const Buffer& gate, const Buffer& up, Buffer& y,
                       const SiluMulParams& p) override;

    Status op_rmsnorm(Stream&, const Buffer& x, const Buffer& w, Buffer& y,
                      const RmsNormParams& p) override;

    Status op_softmax(Stream&, const Buffer& x, Buffer& y,
                      const SoftmaxParams& p) override;

    Status op_rope(Stream&, const Buffer& x, Buffer& y, const RopeParams& p) override;

    static uint32_t shader_dtype_code(DType dt) noexcept {
        switch (dt) {
            case DType::F32:      return 0u;
            case DType::F16:      return 1u;
            case DType::BF16:     return 2u;
            case DType::Q8_0:     return 3u;
            case DType::Q4_0:     return 4u;
            case DType::Q4_K:     return 5u;
            case DType::Q6_K:     return 6u;
            case DType::FP8_E4M3: return 7u;
            case DType::MXFP4:    return 8u;
            case DType::Q5_K:     return 9u;
            case DType::Q4_1:     return 10u;
            case DType::Q5_0:     return 11u;
            case DType::Q5_1:     return 12u;
            case DType::Q2_K:     return 13u;
            case DType::Q3_K:     return 14u;
            case DType::IQ4_NL:   return 15u;
            case DType::IQ4_XS:   return 16u;
            case DType::NVFP4:       return 17u;
            case DType::NVFP4_SPLIT: return 18u;
            case DType::IQ2_XXS:     return 19u;
            case DType::IQ2_XS:      return 20u;
            case DType::IQ2_S:       return 21u;
            case DType::IQ3_XXS:     return 22u;
            case DType::IQ3_S:       return 23u;
            case DType::IQ1_S:       return 24u;
            case DType::IQ1_M:       return 25u;
            case DType::I8:          return 26u;
            case DType::MXFP8:       return 27u;
            default:              return 0xFFFFFFFFu;
        }
    }

    Status op_gemm(Stream&, const Buffer& a, const Buffer& b, Buffer& c,
                   const GemmParams& p) override;

    Status op_embedding(Stream&, const Buffer& table, const Buffer& token_ids,
                        Buffer& out, const EmbeddingParams& p) override;

    Status op_scale_add(Stream&, const Buffer& x, Buffer& y,
                        const ScaleAddParams& p) override;

    Status op_bias_add(Stream&, const Buffer& bias, Buffer& y,
                       const BiasAddParams& p) override;

    Status op_qk_norm_rope(Stream&, Buffer& q, Buffer& k,
                           const Buffer* q_norm_w, const Buffer* k_norm_w,
                           const QkNormRopeParams& p) override;

    Status op_qk_norm_rope_kv_store(Stream&, Buffer& q,
                                    const Buffer& k_src, const Buffer& v_src,
                                    const Buffer* q_norm_w, const Buffer* k_norm_w,
                                    Buffer& k_dst, Buffer& v_dst,
                                    const QkNormRopeParams& p, KVDType kv_dtype) override;

    Status op_kv_store(Stream&, const Buffer& k_src, const Buffer& v_src,
                       Buffer& k_dst, Buffer& v_dst, const KvStoreParams& p) override;

    Status op_attention(Stream&, const Buffer& q, const Buffer& k, const Buffer& v,
                        Buffer& out, const AttentionParams& p) override;
    Status op_attention_impl(const Buffer& q, const Buffer& k, const Buffer& v,
                             Buffer& out, const AttentionParams& p);

    Status op_hc_enter(Stream&, const Buffer& x, Buffer& h, const HcParams& p) override;

    Status op_hc_norm(Stream&, const Buffer& h, const Buffer& w, Buffer& n_out, const HcParams& p) override;

    Status op_hc_split_gate(Stream&, const Buffer& lo_inj, Buffer& lo, Buffer* inj, const HcParams& p) override;

    Status op_hc_mix(Stream&, const Buffer& n_in, const Buffer& gate, Buffer& x_out, const HcParams& p) override;

    Status op_hc_write(Stream&, const Buffer& y, const Buffer& inj, Buffer& h, const HcParams& p) override;

    Status op_hc_read_fused(Stream& s, Buffer& h,
                            const Buffer* prev_y, const Buffer* prev_inj,
                            const Buffer& w_norm, const Buffer& w_down_inj, const Buffer& w_up,
                            Buffer& x_out, Buffer& inj_out, const HcParams& p) override;

    Status op_gdn_step(Stream&,
                       const Buffer& qkvz, const Buffer* z_sep,
                       const Buffer& ba, const Buffer* alpha_sep,
                       const Buffer& conv_w, const Buffer* a_log,
                       const Buffer* dt_bias, const Buffer* norm_w,
                       Buffer& conv_state, Buffer& ssm_state,
                       Buffer& out, const GdnGpuParams& p,
                       Buffer* snap_conv = nullptr, Buffer* snap_ssm = nullptr) override;

    Status op_q_gate_split(Stream&, const Buffer& qg, Buffer& q, Buffer& gate, const QGateSplitParams& p) override;

    Status op_sigmoid_mul(Stream&, const Buffer& gate, Buffer& y, const SigmoidMulParams& p) override;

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
                            const Buffer* host_gate_exps = nullptr) override;

private:
    struct InitCaps;

    Status select_compute_queue_family();
    void probe_capabilities_and_extensions(const VkPhysicalDeviceProperties& props, InitCaps& caps);
    Status create_logical_device_and_pools(const InitCaps& caps);
    Status init_core_pipelines(uint32_t w32);
    Status upload_iq_lut();
    void populate_device_info(const VkPhysicalDeviceProperties& props,
                              const VkPhysicalDeviceDriverProperties& driver_props,
                              const InitCaps& caps);
    void reset_scratch_buffers() noexcept;
    void finish_batch_cleanup_locked() noexcept;

    uint32_t find_memory_type(uint32_t type_filter, VkMemoryPropertyFlags required) const noexcept;

    Status create_pipeline(const uint32_t* code, std::size_t words,
                           uint32_t num_bindings, uint32_t push_size,
                           PipelineBundle& out, uint32_t req_subgroup_size = 0,
                           std::initializer_list<std::pair<uint32_t, uint32_t>> spec_consts = {});

    void destroy_pipeline(PipelineBundle& p);

    static uint64_t pool_key(std::size_t alloc_size, MemDomain dom) noexcept {
        return (static_cast<uint64_t>(alloc_size) << 4) | static_cast<uint64_t>(dom);
    }

    void destroy_handle_locked(const VkAllocHandle& h) noexcept;

    void recycle_or_destroy_locked(const VkAllocHandle& h) noexcept;

    void destroy_pooled_buffers_locked() noexcept;

    Status begin_batch_locked();

    Status flush_batch_locked();

    Status copy_buffer_cmd(const VulkanBuffer& src, std::size_t src_off,
                           const VulkanBuffer& dst, std::size_t dst_off, std::size_t bytes,
                           bool sync_immediately);

    static bool contains_buf(const std::vector<VkBuffer>& v, VkBuffer b) noexcept {
        for (VkBuffer x : v) {
            if (x == b) return true;
        }
        return false;
    }

    Status dispatch_compute(const PipelineBundle& pipe,
                            const std::vector<const Buffer*>& buffers,
                            const void* push_data, uint32_t push_size,
                            uint32_t gx, uint32_t gy, uint32_t gz,
                            uint32_t write_mask = 0xFFFFFFFFu,
                            uint64_t work_units = 0,
                            const Buffer* indirect_buf = nullptr,
                            VkDeviceSize indirect_offset = 0);

    static constexpr uint32_t kMaxBatchedOps = 1536;
    static constexpr uint64_t kMaxBatchWorkUnits = 80000000000ull; // 16 G-MACs: 1-batch decode, TDR-safe prefill
    static constexpr std::size_t kMaxPoolableBufBytes = 16ull * 1024ull * 1024ull;
    static constexpr std::size_t kMaxFreePoolBytes = 64ull * 1024ull * 1024ull;
    static constexpr std::size_t kMaxPendingRetireBytes = 64ull * 1024ull * 1024ull;

    bool recording_ = false;
    uint32_t recorded_ops_ = 0;
    uint64_t batch_work_units_ = 0;
    std::vector<VkBuffer> dirty_write_bufs_;
    std::vector<VkBuffer> pending_read_bufs_;
    std::unordered_map<uint64_t, std::vector<VkAllocHandle>> free_pool_;
    std::size_t free_pool_bytes_ = 0;
    std::vector<VkAllocHandle> pending_retire_;
    std::size_t pending_retire_bytes_ = 0;
    std::atomic<uint64_t> allocated_bytes_{0};
    uint64_t uma_safe_cap_bytes_ = 0;

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    uint32_t index_ = 0;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t queue_family_ = 0;
    Status ensure_buf(BufferPtr& slot, std::size_t need_bytes,
                      MemDomain domain = MemDomain::DeviceLocal,
                      std::size_t min_alloc = 0u) {
        if (slot && slot->size_bytes() >= need_bytes) return Status::ok();
        auto b = allocate(std::max(need_bytes, min_alloc), domain);
        if (!b) return b.status();
        slot = std::move(*b);
        return Status::ok();
    }
    BufferPtr iq_lut_buf_;
    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_buf_ = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkPipelineCache pipe_cache_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props_{};

    bool supports_dmabuf_ = false;
    bool has_subgroup_size_32_ = false;
    bool has_fast_sg_gemv_ = false;
    bool has_attn_prefill_ = true;
    bool has_fp16_storage_ = false;
    bool has_fp16_mrow_ = false;
    bool has_dp4a_q8_ = false;
    bool has_wmma_f16_ = false;
    bool has_wmma_i8_ = false;
    uint32_t gemv_sg_ = 32u;
    uint32_t mrow_sg_ = 32u;
    bool has_attn_wmma_ = false;
    bool has_attn_wmma_256_ = false;
    bool has_attn_wmma_512_ = false;
    bool has_attn_wmma_i8_[4][2]{};
    bool has_splitk_gqa_dp4a_ = false;
    uint32_t max_smem_bytes_ = 0u;
    bool has_splitk_gqa_256_ = false;
    bool has_splitk_gqa_512_ = false;
    bool has_splitk_gqa_ = false;
    bool has_push_desc_ = false;
    VkPipeline last_bound_pipeline_ = VK_NULL_HANDLE;
    PFN_vkCmdPushDescriptorSetKHR push_desc_fn_ = nullptr;
    PFN_vkGetMemoryFdKHR get_memory_fd_fn_ = nullptr;
    PFN_vkGetMemoryFdPropertiesKHR get_memory_fd_props_fn_ = nullptr;

    BufferPtr argmax_buf_;
    BufferPtr a_f16_buf_;
    BufferPtr fused_up_buf_;
    BufferPtr attn_po_buf_;
    BufferPtr attn_ml_buf_;
    BufferPtr rht_q_buf_;
    void invalidate_a_caches_locked(VkBuffer buf = VK_NULL_HANDLE) noexcept {
        if (buf == VK_NULL_HANDLE || buf == cached_a_f16_src_) {
            cached_a_f16_src_ = VK_NULL_HANDLE;
            cached_a_f16_elems_ = 0;
        }
        if (buf == VK_NULL_HANDLE || buf == cached_a_q8_src_) {
            cached_a_q8_src_ = VK_NULL_HANDLE;
            cached_a_q8_elems_ = 0;
        }
        if (buf == VK_NULL_HANDLE || buf == cached_a_w8a8_src_) {
            cached_a_w8a8_src_ = VK_NULL_HANDLE;
            cached_a_w8a8_m_ = 0u;
            cached_a_w8a8_k_ = 0u;
            cached_a_w8a8_mode_ = W8A8ActMode::None;
            cached_a_w8a8_policy_ = 0u;
            cached_a_w8a8_sbits_ = 0u;
        }
    }

    BufferPtr a_q8_buf_;
    BufferPtr a_q8_d_buf_;
    BufferPtr a_w8a8_buf_;
    BufferPtr a_w8a8_s_buf_;
    VkBuffer cached_a_f16_src_ = VK_NULL_HANDLE;
    std::size_t cached_a_f16_elems_ = 0;
    VkBuffer cached_a_q8_src_ = VK_NULL_HANDLE;
    std::size_t cached_a_q8_elems_ = 0;
    VkBuffer cached_a_w8a8_src_ = VK_NULL_HANDLE;
    uint32_t cached_a_w8a8_m_ = 0u;
    uint32_t cached_a_w8a8_k_ = 0u;
    W8A8ActMode cached_a_w8a8_mode_ = W8A8ActMode::None;
    uint32_t cached_a_w8a8_policy_ = 0u;
    uint32_t cached_a_w8a8_sbits_ = 0u;

    std::vector<PipelineBundle*> created_pipelines_;
    PipelineBundle pipe_add_{};
    PipelineBundle pipe_add_rmsnorm_{};
    PipelineBundle pipe_argmax_{};
    PipelineBundle pipe_f32_to_f16_{};
    PipelineBundle pipe_f32_to_q8_1_{};
    PipelineBundle pipe_f32_to_w8a8_i8_{};
    PipelineBundle pipe_silu_mul_{};
    PipelineBundle pipe_silu_mul_f16_{};
    PipelineBundle pipe_rmsnorm_{};
    PipelineBundle pipe_softmax_{};
    PipelineBundle pipe_rope_{};
    PipelineBundle pipe_gemm_[4]{};
    PipelineBundle pipe_gemm_dense_gemv_[4][3]{};
    PipelineBundle pipe_gemm_quant_{};
    PipelineBundle pipe_gemm_quant_q8_0_{};
    PipelineBundle pipe_gemm_quant_q8_0_shortk_{};
    PipelineBundle pipe_gemm_quant_q4_k_{};
    PipelineBundle pipe_gemm_quant_q5_k_{};
    PipelineBundle pipe_gemm_quant_q6_k_{};
    PipelineBundle pipe_gemm_quant_nvfp4_{};
    PipelineBundle pipe_gemm_quant_nvfp4_split_{};
    PipelineBundle pipe_gemm_quant_iq3_xxs_{};
    PipelineBundle pipe_gemm_quant_iq4_xs_{};
    PipelineBundle pipe_gemm_quant_q8_0_mrow_[5]{};
    PipelineBundle pipe_gemm_quant_q8_0_dp4a_[8]{};
    PipelineBundle pipe_gemm_w8a8_dp4a_[8]{};
    PipelineBundle pipe_gemm_w8a8_wmma_[2]{};
    PipelineBundle pipe_gemm_quant_q4_k_dp4a_[7]{};
    PipelineBundle pipe_gemm_quant_q5_k_dp4a_[7]{};
    PipelineBundle pipe_gemm_quant_q6_k_dp4a_[7]{};
    PipelineBundle pipe_gemm_quant_q4_k_mrow_[5]{};
    PipelineBundle pipe_gemm_quant_q5_k_mrow_[5]{};
    PipelineBundle pipe_gemm_quant_q6_k_mrow_[5]{};
    PipelineBundle pipe_gemm_quant_nvfp4_mrow_[7]{};
    PipelineBundle pipe_gemm_quant_nvfp4_split_mrow_[7]{};
    PipelineBundle pipe_qkv_q4_k_[2]{};
    PipelineBundle pipe_qkv_q8_0_{};
    PipelineBundle pipe_qkv_nvfp4_{};
    PipelineBundle pipe_gate_up_silu_q4_k_{};
    PipelineBundle pipe_gate_up_silu_q8_0_{};
    PipelineBundle pipe_gate_up_silu_nvfp4_{};
    PipelineBundle pipe_gemm_quant_wmma_[12]{};
    PipelineBundle pipe_gemm_quant_wmma_m16_[12]{};
    PipelineBundle pipe_gemm_quant_nvfp4_wmma_[2]{};
    PipelineBundle pipe_attention_512_{};
    PipelineBundle pipe_attention_{};
    PipelineBundle pipe_attention_prefill_{};
    PipelineBundle pipe_attention_prefill_f32_{};
    uint32_t attn_prefill_f32_br_ = 4u;
    PipelineBundle pipe_attention_prefill_qs_[2][5]{};
    bool has_attn_prefill_qs_ = false;
    uint32_t attn_prefill_qs_br_ = 8u;
    PipelineBundle pipe_attention_prefill_wmma_[3]{};
    PipelineBundle pipe_attention_prefill_wmma_512_{};
    PipelineBundle pipe_attention_splitk_{};
    PipelineBundle pipe_attention_splitk_512_{};
    PipelineBundle pipe_attention_splitk_gqa_[3]{};
    std::unordered_map<uint64_t, PipelineBundle> attn_dp4a_pipes_;
    std::unordered_map<uint64_t, PipelineBundle> attn_wmma_i8_pipes_;
    PipelineBundle pipe_attention_splitk_gqa_256_g2_{};
    PipelineBundle pipe_attention_splitk_gqa_512_g2_{};
    PipelineBundle pipe_attention_splitk_gqa_512_g4_{};
    PipelineBundle pipe_attention_reduce_{};
    PipelineBundle pipe_kv_store_{};
    PipelineBundle pipe_kv_store_kpc_k_{};
    PipelineBundle pipe_kv_store_kpc_v_{};
    PipelineBundle pipe_attention_kpc_splitk_{};
    PipelineBundle pipe_attention_kpc_splitk_dp4a_{};
    PipelineBundle pipe_attention_kpc_prefill_{};
    PipelineBundle pipe_rht_heads_{};
    PipelineBundle pipe_qk_norm_rope_{};
    PipelineBundle pipe_qk_norm_rope_kv_store_{};
    PipelineBundle pipe_embedding_{};
    PipelineBundle pipe_scale_bias_add_{};
    PipelineBundle pipe_hc_ops_{};
    PipelineBundle pipe_hc_norm_q8_{};
    PipelineBundle pipe_hc_split_gate_q8_{};
    PipelineBundle pipe_gdn_step_[5]{};
    bool has_gdn_ = false;
    bool has_gdn_shuf16_ = false;
    PipelineBundle pipe_hc_down_inj_split_q8_0_{};
    PipelineBundle pipe_hc_up_mix_q8_0_{};
    PipelineBundle pipe_hc_down_inj_split_q8_0_dp4a_{};
    PipelineBundle pipe_hc_up_mix_q8_0_dp4a_m1_{};
    PipelineBundle pipe_hc_up_mix_q8_0_dp4a_preq_[4]{};
    PipelineBundle pipe_hc_up_mix_q8_0_dp4a_tiled_{};
    PipelineBundle pipe_moe_topk_softmax_{};
    PipelineBundle pipe_moe_group_experts_{};
    PipelineBundle pipe_moe_group_experts_32_{};
    PipelineBundle pipe_moe_reduce_slots_{};
    PipelineBundle pipe_moe_gate_up_act_nvfp4_{};
    PipelineBundle pipe_moe_down_reduce_nvfp4_{};
    PipelineBundle pipe_moe_gu_grp_nvfp4_wmma_{};
    PipelineBundle pipe_moe_dn_grp_nvfp4_wmma_{};
    std::unordered_map<uint64_t, PipelineBundle> moe_gu_quant_pipes_;
    std::unordered_map<uint32_t, PipelineBundle> moe_dn_quant_pipes_;
    std::unordered_map<uint64_t, PipelineBundle> moe_gu_dp4a_pipes_;
    std::unordered_map<uint32_t, PipelineBundle> moe_dn_dp4a_pipes_;
    std::unordered_map<uint64_t, PipelineBundle> moe_gu_grp_dp4a_pipes_;
    std::unordered_map<uint32_t, PipelineBundle> moe_dn_grp_dp4a_pipes_;

    uint32_t moe_quant_wg_y() const noexcept {
        // Target 128 threads/WG on Intel Xe (16xSIMD8 or 8xSIMD16) to halve SLM activation/LUT reloads & barriers.
        return (gemv_sg_ == 8u) ? 16u : ((gemv_sg_ <= 16u) ? 8u : 4u);
    }

    Status create_vk_buffer(std::size_t size, bool want_dmabuf, VkBuffer& out_buf, const char* err_ctx) const;

    static bool is_quant_moe_dt(DType dt, uint32_t K, bool has_dp4a = false) noexcept {
        if (dt == DType::Q8_0) return (K & 31u) == 0u;
        if ((K & 255u) != 0u) return false;
        if (dt == DType::IQ3_XXS || dt == DType::IQ4_XS ||
            dt == DType::Q4_K || dt == DType::Q5_K || dt == DType::Q6_K) return true;
        return has_dp4a && (dt == DType::IQ2_XXS || dt == DType::IQ2_XS || dt == DType::IQ2_S);
    }

    Status quantize_buf_q8_1(const Buffer& src, std::size_t elems, BufferPtr& q8_buf, BufferPtr& d_buf);

    Status dispatch_gemm_dp4a_prequant(const Buffer& b, Buffer& c, const GemmParams& p,
                                       uint32_t dt_code, uint64_t work);

    Status dispatch_moe_routed_gate_up(const Buffer& x, const Buffer* top_ids_buf,
                                       const Buffer& gate_exps, const Buffer& up_exps,
                                       const MoeFusedParams& p, uint32_t g_dt, uint32_t u_dt,
                                       bool use_dp4a_gu, bool use_grouped_dp4a);

    Status dispatch_moe_routed_down(const Buffer* top_ids_buf, const Buffer* top_w_buf,
                                    const Buffer& down_exps, Buffer& out,
                                    const MoeFusedParams& p, uint32_t d_dt,
                                    bool use_dp4a_dn, bool use_grouped_dp4a);

    Status dispatch_moe_shexp_gate_up(const Buffer& x, const Buffer* shexp_gate,
                                      const Buffer* shexp_up, const Buffer* shexp_gate_inp,
                                      const MoeFusedParams& p, uint32_t sh_dt, bool use_dp4a_sh);

    Status dispatch_moe_shexp_down(const Buffer* shexp_down, Buffer& out,
                                   const MoeFusedParams& p, uint32_t sh_dt, bool use_dp4a_sh);

    static uint32_t dense_dtype_index(DType dt) noexcept {
        return (dt == DType::F32) ? 0u : (dt == DType::F16) ? 1u : (dt == DType::BF16) ? 2u : 3u;
    }

    Status init_gemm_pipelines(uint32_t w32, bool is_intel_gpu);

    Status init_attention_pipelines(uint32_t w32, uint32_t attn_sg, uint32_t max_smem_bytes, bool is_intel_gpu);

    Status init_hc_gdn_moe_pipelines(uint32_t w32, uint32_t attn_sg, bool has_sg_shuffle, bool is_intel_gpu);

    Status ensure_a_f16(const Buffer& a, std::size_t elems);

    Status ensure_a_q8_1(const Buffer& a, std::size_t elems);
    Status ensure_a_w8a8(const Buffer& a, uint32_t M, uint32_t K,
                         W8A8ActMode mode, float static_scale, uint32_t policy_id);

    template <typename Map, typename Key>
    StatusOr<const PipelineBundle*> get_or_create_cached_pipe(
        Map& cache, Key key, const uint32_t* spv, std::size_t spv_words,
        uint32_t num_bindings, uint32_t push_size,
        std::initializer_list<std::pair<uint32_t, uint32_t>> spec_consts) {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (auto it = cache.find(key); it != cache.end()) return &it->second;
        auto [it, _] = cache.emplace(key, PipelineBundle{});
        Status st = create_pipeline(spv, spv_words, num_bindings, push_size, it->second, gemv_sg_, spec_consts);
        if (!st) {
            cache.erase(it);
            return st;
        }
        return &it->second;
    }

    StatusOr<const PipelineBundle*> get_or_create_moe_gu_pipe(uint32_t g_dt, uint32_t u_dt);

    StatusOr<const PipelineBundle*> get_or_create_moe_dn_pipe(uint32_t d_dt);

    StatusOr<const PipelineBundle*> get_or_create_moe_gu_dp4a_pipe(uint32_t g_dt, uint32_t u_dt);

    StatusOr<const PipelineBundle*> get_or_create_moe_dn_dp4a_pipe(uint32_t d_dt);

    StatusOr<const PipelineBundle*> get_or_create_moe_gu_grp_dp4a_pipe(uint32_t g_dt, uint32_t u_dt);

    StatusOr<const PipelineBundle*> get_or_create_moe_dn_grp_dp4a_pipe(uint32_t d_dt);
    StatusOr<const PipelineBundle*> get_or_create_attn_dp4a_pipe(uint32_t hd, uint32_t kv_dt, bool gt8);
    StatusOr<const PipelineBundle*> get_or_create_attn_wmma_i8_pipe(uint32_t hd, uint32_t kv_dt, bool hi_prec, uint32_t g_pack = 1u);
    bool has_moe_nvfp4_ = false;
    bool has_moe_nvfp4_wmma_ = false;
    bool has_moe_quant_ = false;
    bool has_moe_grouped_ = false;
    BufferPtr moe_top_ids_;
    BufferPtr moe_top_w_;
    BufferPtr moe_act_;
    BufferPtr moe_act_f16_;
    BufferPtr moe_act_q8_;
    BufferPtr moe_act_d_;
    BufferPtr moe_slot_list_;
    BufferPtr moe_task_buf_;
    BufferPtr moe_indirect_buf_;
    BufferPtr moe_tmp_out_;
    BufferPtr shexp_top_ids_;
    BufferPtr shexp_top_w_;
    BufferPtr shexp_act_;
    BufferPtr hc_n_;
    BufferPtr hc_lo_;
    BufferPtr hc_lo_inj_;
    BufferPtr gdn_conv_out_;

    DeviceInfo info_{};
    VulkanStream stream_;
    std::mutex queue_mutex_;
};


} // namespace si::vk
