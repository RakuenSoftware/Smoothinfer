#include <vulkan/vulkan.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "smoothinfer/ggml_decode.h"
#include "smoothinfer/hal.h"

// Embedded SPIR-V shaders generated at build time by glslc + EmbedSpirv.cmake.
#include "add_rmsnorm_spv.hpp"
#include "add_spv.hpp"
#include "argmax_spv.hpp"
#include "attention_prefill_spv.hpp"
#include "attention_prefill_wmma_spv.hpp"
#include "attention_prefill_wmma_hd512_spv.hpp"
#include "attention_reduce_spv.hpp"
#include "attention_splitk_gqa_spv.hpp"
#include "attention_splitk_spv.hpp"
#include "attention_spv.hpp"
#include "embedding_spv.hpp"
#include "f32_to_f16_spv.hpp"
#include "f32_to_q8_1_spv.hpp"
#include "f32_to_q8_1_spv.hpp"
#include "gemm_quant_wmma_m16_spv.hpp"
#include "gemm_quant_q4_k_spv.hpp"
#include "gemm_quant_q5_k_spv.hpp"
#include "gemm_quant_gate_up_silu_q4_k_spv.hpp"
#include "gemm_quant_gate_up_silu_q8_0_spv.hpp"
#include "gemm_quant_gate_up_silu_nvfp4_spv.hpp"
#include "gemm_quant_nvfp4_spv.hpp"
#include "gemm_quant_iq3_xxs_spv.hpp"
#include "gemm_quant_iq4_xs_spv.hpp"
#include "gemm_quant_nvfp4_mrow_spv.hpp"
#include "gemm_quant_qkv_nvfp4_spv.hpp"
#include "gemm_quant_q6_k_mrow_spv.hpp"
#include "gemm_quant_q6_k_spv.hpp"
#include "gemm_quant_q4_k_mrow_spv.hpp"
#include "gemm_quant_q5_k_mrow_spv.hpp"
#include "gemm_quant_q8_0_mrow_spv.hpp"
#include "gemm_quant_q8_0_dp4a_spv.hpp"
#include "gemm_quant_k_dp4a_spv.hpp"
#include "gemm_quant_q8_0_dp4a_spv.hpp"
#include "gemm_quant_q8_0_spv.hpp"
#include "gemm_quant_qkv_q4_k_spv.hpp"
#include "gemm_quant_qkv_q8_0_spv.hpp"
#include "gemm_quant_spv.hpp"
#include "gemm_quant_wmma_spv.hpp"
#include "gemm_dense_gemv_spv.hpp"
#include "gemm_spv.hpp"
#include "kv_store_spv.hpp"
#include "qk_norm_rope_spv.hpp"
#include "qk_norm_rope_kv_store_spv.hpp"
#include "rmsnorm_spv.hpp"
#include "rope_spv.hpp"
#include "scale_bias_add_spv.hpp"
#include "hc_ops_spv.hpp"
#include "hc_norm_q8_spv.hpp"
#include "gdn_step_spv.hpp"
#include "hc_fused_q8_0_spv.hpp"
#include "hc_fused_q8_0_dp4a_spv.hpp"
#include "moe_topk_softmax_spv.hpp"
#include "moe_gate_up_act_nvfp4_spv.hpp"
#include "moe_down_reduce_nvfp4_spv.hpp"
#include "moe_gate_up_act_quant_spv.hpp"
#include "moe_down_reduce_quant_spv.hpp"
#include "moe_gate_up_act_dp4a_spv.hpp"
#include "moe_down_reduce_dp4a_spv.hpp"
#include "moe_group_experts_spv.hpp"
#include "moe_gate_up_grouped_dp4a_spv.hpp"
#include "moe_down_grouped_dp4a_spv.hpp"
#include "moe_reduce_slots_spv.hpp"
#include "silu_mul_f16_spv.hpp"
#include "silu_mul_spv.hpp"
#include "softmax_spv.hpp"

namespace si::vk {

namespace {

std::string vendor_name_from_id(uint32_t vendor_id) {
    switch (vendor_id) {
        case 0x1002: return "AMD";
        case 0x8086: return "Intel";
        case 0x10DE: return "NVIDIA";
        case 0x13B5: return "ARM";
        case 0x5143: return "Qualcomm";
        case 0x10005: return "Mesa";
        default: {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "0x%04x", vendor_id);
            return buf;
        }
    }
}

std::string infer_vk_arch(uint32_t vendor_id, uint32_t device_id, const char* dev_name) {
    auto has_name = [&](const char* sub) { return dev_name && std::strstr(dev_name, sub) != nullptr; };
    if (vendor_id == 0x1002) {
        if ((device_id >= 0x7550 && device_id <= 0x759F) || has_name("NAVI4") || has_name("9070") || has_name("9060")) return "gfx1201";
        if (device_id == 0x15bf || device_id == 0x15c8 || has_name("PHOENIX") || has_name("HAWK")) return "gfx1103";
        if (device_id == 0x150e || device_id == 0x1586 || has_name("STRIX")) return "gfx1150";
        if (device_id == 0x744c || (device_id >= 0x7470 && device_id <= 0x748F) || has_name("NAVI3")) return "gfx1100";
        if ((device_id >= 0x73A0 && device_id <= 0x743F) || device_id == 0x1681 || device_id == 0x163F ||
            has_name("NAVI2") || has_name("REMBRANDT") || has_name("VANGOGH")) return "gfx1030";
        if ((device_id >= 0x7310 && device_id <= 0x7362) || has_name("NAVI1")) return "gfx1010";
        if ((device_id >= 0x66A0 && device_id <= 0x66AF) || has_name("VEGA20") || has_name("Radeon VII")) return "gfx906";
    } else if (vendor_id == 0x8086) {
        if ((device_id >= 0xB080 && device_id <= 0xB0BF) || has_name("Xe3")) return "xe3";
        if ((device_id >= 0xE202 && device_id <= 0xE223) || has_name("Arc(tm) B") || has_name("BMG")) return "xe2_hpg";
        if ((device_id >= 0x6420 && device_id <= 0x64B0) || has_name("Lunar Lake") || has_name("Arc(tm) 1")) return "xe2_lpg";
        if ((device_id >= 0x5690 && device_id <= 0x56C1) || has_name("Arc(tm) A") || has_name("Arc(tm) Pro A") || has_name("DG2")) return "xe_hpg";
        if ((device_id >= 0x7D40 && device_id <= 0x7DD5) || has_name("Meteor Lake") || has_name("Arrow Lake") || has_name("Arc(tm) Graphics")) return "xe_lpg";
        if ((device_id >= 0xA780 && device_id <= 0xA7AF) || (device_id >= 0x4680 && device_id <= 0x46DF) ||
            (device_id >= 0x4C80 && device_id <= 0x4C9F) || (device_id >= 0x9A40 && device_id <= 0x9A7F) ||
            (device_id >= 0x4905 && device_id <= 0x4909) ||
            has_name("UHD Graphics 7") || has_name("Iris(R) Xe") || has_name("Xe Graphics") || has_name("DG1")) return "xe_lp";
    } else if (vendor_id == 0x10DE) {
        if ((device_id >= 0x2900 && device_id <= 0x2FFF) || has_name("RTX 50") || has_name("PRO 6000") || has_name("B100") || has_name("B200") || has_name("GB10")) return "blackwell";
        if ((device_id >= 0x2680 && device_id <= 0x28FF) || has_name("RTX 40") || has_name("L40") || has_name("L4")) return "ada";
        if ((device_id >= 0x2300 && device_id <= 0x23FF) || has_name("H100") || has_name("H200")) return "hopper";
        if ((device_id >= 0x20B0 && device_id <= 0x25FF) || has_name("RTX 30") || has_name("A100") || has_name("A40") || has_name("A10")) return "ampere";
        if ((device_id >= 0x1E00 && device_id <= 0x21FF) || has_name("RTX 20") || has_name("GTX 16") || has_name("T4")) return "turing";
        if (device_id == 0x1D81 || has_name("V100") || has_name("TITAN V")) return "volta";
        if ((device_id >= 0x15F0 && device_id <= 0x1DFF) || has_name("GTX 10") || has_name("P100") || has_name("P40") || has_name("Quadro P")) return "pascal";
    }
    char buf[48];
    std::snprintf(buf, sizeof(buf), "vk_%04x_%04x", vendor_id, device_id);
    return buf;
}

std::string vk_result_str(VkResult r) {
    return "VkResult(" + std::to_string(static_cast<int>(r)) + ")";
}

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

    ~VulkanDevice() override {
        if (device_ != VK_NULL_HANDLE) {
            iq_lut_buf_.reset();
            argmax_buf_.reset();
            a_f16_buf_.reset();
            a_q8_buf_.reset();
            a_q8_d_buf_.reset();
            attn_po_buf_.reset();
            attn_ml_buf_.reset();
            moe_top_ids_.reset();
            moe_top_w_.reset();
            moe_act_.reset();
            moe_act_q8_.reset();
            moe_act_d_.reset();
            moe_slot_list_.reset();
            moe_task_buf_.reset();
            moe_indirect_buf_.reset();
            moe_tmp_out_.reset();
            shexp_top_ids_.reset();
            shexp_top_w_.reset();
            shexp_act_.reset();
            hc_n_.reset();
            hc_lo_.reset();
            hc_lo_inj_.reset();
            gdn_conv_out_.reset();
            {
                std::lock_guard<std::mutex> lock(queue_mutex_);
                (void)flush_batch_locked();
                destroy_pooled_buffers_locked();
            }
            vkDeviceWaitIdle(device_);
            destroy_pipeline(pipe_add_);
            destroy_pipeline(pipe_add_rmsnorm_);
            destroy_pipeline(pipe_argmax_);
            destroy_pipeline(pipe_f32_to_f16_);
            destroy_pipeline(pipe_f32_to_q8_1_);
            destroy_pipeline(pipe_silu_mul_);
            destroy_pipeline(pipe_silu_mul_f16_);
            destroy_pipeline(pipe_rmsnorm_);
            destroy_pipeline(pipe_softmax_);
            destroy_pipeline(pipe_rope_);
            for (auto& gp : pipe_gemm_) destroy_pipeline(gp);
            for (auto& gfam : pipe_gemm_dense_gemv_) for (auto& gp : gfam) destroy_pipeline(gp);
            destroy_pipeline(pipe_gemm_quant_);
            destroy_pipeline(pipe_gemm_quant_q8_0_);
            destroy_pipeline(pipe_gemm_quant_q8_0_shortk_);
            destroy_pipeline(pipe_gemm_quant_q4_k_);
            destroy_pipeline(pipe_gemm_quant_q5_k_);
            destroy_pipeline(pipe_gemm_quant_q6_k_);
            destroy_pipeline(pipe_gemm_quant_nvfp4_);
            destroy_pipeline(pipe_gemm_quant_iq3_xxs_);
            destroy_pipeline(pipe_gemm_quant_iq4_xs_);
            for (auto& mp : pipe_gemm_quant_q8_0_mrow_) destroy_pipeline(mp);
            for (auto& dp : pipe_gemm_quant_q8_0_dp4a_) destroy_pipeline(dp);
            for (auto& dp : pipe_gemm_quant_q4_k_dp4a_) destroy_pipeline(dp);
            for (auto& dp : pipe_gemm_quant_q5_k_dp4a_) destroy_pipeline(dp);
            for (auto& dp : pipe_gemm_quant_q6_k_dp4a_) destroy_pipeline(dp);
            for (auto& mp : pipe_gemm_quant_q4_k_mrow_) destroy_pipeline(mp);
            for (auto& mp : pipe_gemm_quant_q5_k_mrow_) destroy_pipeline(mp);
            for (auto& mp : pipe_gemm_quant_q6_k_mrow_) destroy_pipeline(mp);
            for (auto& mp : pipe_gemm_quant_nvfp4_mrow_) destroy_pipeline(mp);
            for (auto& qp : pipe_qkv_q4_k_) destroy_pipeline(qp);
            destroy_pipeline(pipe_qkv_q8_0_);
            destroy_pipeline(pipe_qkv_nvfp4_);
            destroy_pipeline(pipe_gate_up_silu_q4_k_);
            destroy_pipeline(pipe_gate_up_silu_q8_0_);
            destroy_pipeline(pipe_gate_up_silu_nvfp4_);
            for (auto& wp : pipe_gemm_quant_wmma_) destroy_pipeline(wp);
            for (auto& wp : pipe_gemm_quant_wmma_m16_) destroy_pipeline(wp);
            destroy_pipeline(pipe_attention_);
            destroy_pipeline(pipe_attention_512_);
            destroy_pipeline(pipe_attention_prefill_);
            destroy_pipeline(pipe_attention_prefill_f32_);
            for (auto& ap : pipe_attention_prefill_wmma_) destroy_pipeline(ap);
            destroy_pipeline(pipe_attention_prefill_wmma_512_);
            destroy_pipeline(pipe_attention_splitk_);
            destroy_pipeline(pipe_attention_splitk_512_);
            for (auto& gp : pipe_attention_splitk_gqa_) destroy_pipeline(gp);
            destroy_pipeline(pipe_attention_splitk_gqa_256_g2_);
            destroy_pipeline(pipe_attention_splitk_gqa_512_g2_);
            destroy_pipeline(pipe_attention_splitk_gqa_512_g4_);
            destroy_pipeline(pipe_attention_reduce_);
            destroy_pipeline(pipe_kv_store_);
            destroy_pipeline(pipe_qk_norm_rope_);
            destroy_pipeline(pipe_qk_norm_rope_kv_store_);
            destroy_pipeline(pipe_embedding_);
            destroy_pipeline(pipe_scale_bias_add_);
            destroy_pipeline(pipe_hc_ops_);
            destroy_pipeline(pipe_hc_norm_q8_);
            for (auto& gp : pipe_gdn_step_) destroy_pipeline(gp);
            destroy_pipeline(pipe_hc_down_inj_split_q8_0_);
            destroy_pipeline(pipe_hc_up_mix_q8_0_);
            destroy_pipeline(pipe_hc_down_inj_split_q8_0_dp4a_);
            for (auto& p : pipe_hc_up_mix_q8_0_dp4a_) destroy_pipeline(p);
            destroy_pipeline(pipe_moe_topk_softmax_);
            destroy_pipeline(pipe_moe_group_experts_);
            destroy_pipeline(pipe_moe_reduce_slots_);
            destroy_pipeline(pipe_moe_gate_up_act_nvfp4_);
            destroy_pipeline(pipe_moe_down_reduce_nvfp4_);
            for (auto& [_, p] : moe_gu_quant_pipes_) destroy_pipeline(p);
            for (auto& [_, p] : moe_dn_quant_pipes_) destroy_pipeline(p);
            for (auto& [_, p] : moe_gu_dp4a_pipes_) destroy_pipeline(p);
            for (auto& [_, p] : moe_dn_dp4a_pipes_) destroy_pipeline(p);
            for (auto& [_, p] : moe_gu_grp_dp4a_pipes_) destroy_pipeline(p);
            for (auto& [_, p] : moe_dn_grp_dp4a_pipes_) destroy_pipeline(p);
            moe_gu_quant_pipes_.clear();
            moe_dn_quant_pipes_.clear();
            moe_gu_dp4a_pipes_.clear();
            moe_dn_dp4a_pipes_.clear();
            moe_gu_grp_dp4a_pipes_.clear();
            moe_dn_grp_dp4a_pipes_.clear();
            if (pipe_cache_ != VK_NULL_HANDLE) vkDestroyPipelineCache(device_, pipe_cache_, nullptr);
            if (fence_ != VK_NULL_HANDLE) vkDestroyFence(device_, fence_, nullptr);
            if (desc_pool_ != VK_NULL_HANDLE) vkDestroyDescriptorPool(device_, desc_pool_, nullptr);
            if (cmd_pool_ != VK_NULL_HANDLE) vkDestroyCommandPool(device_, cmd_pool_, nullptr);
            vkDestroyDevice(device_, nullptr);
        }
    }

    Status init() {
        VkPhysicalDeviceDriverProperties driver_props{};
        driver_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
        VkPhysicalDeviceProperties2 props2{};
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = &driver_props;
        vkGetPhysicalDeviceProperties2(phys_, &props2);
        const VkPhysicalDeviceProperties& props = props2.properties;

        vkGetPhysicalDeviceMemoryProperties(phys_, &mem_props_);

        // Find a compute-capable queue family (prefer dedicated compute if available, else any).
        uint32_t qf_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qf_count, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qf_count);
        vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qf_count, qfs.data());

        queue_family_ = UINT32_MAX;
        for (uint32_t i = 0; i < qf_count; ++i) {
            if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) &&
                !(qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
                queue_family_ = i;
                break;
            }
        }
        if (queue_family_ == UINT32_MAX) {
            for (uint32_t i = 0; i < qf_count; ++i) {
                if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                    queue_family_ = i;
                    break;
                }
            }
        }
        if (queue_family_ == UINT32_MAX) {
            return Status::device_error("Vulkan physical device has no compute queue family");
        }

        // Enumerate extensions for DMA-BUF and Cooperative Matrix (WMMA) support.
        uint32_t ext_count = 0;
        vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ext_count, nullptr);
        std::vector<VkExtensionProperties> exts(ext_count);
        vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ext_count, exts.data());
        std::unordered_set<std::string> avail_exts;
        for (const auto& e : exts) avail_exts.insert(e.extensionName);

        std::vector<const char*> enabled_exts;
        const bool has_ext_mem_fd = avail_exts.count(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) > 0;
        const bool has_dmabuf = avail_exts.count(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME) > 0;
        if (has_ext_mem_fd) enabled_exts.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
        if (has_dmabuf) enabled_exts.push_back(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
        supports_dmabuf_ = has_ext_mem_fd && has_dmabuf;

        const bool dev_vk13 = (props.apiVersion >= VK_API_VERSION_1_3);
        const bool has_coop_ext = dev_vk13 && (avail_exts.count(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) > 0);

        // Query Vulkan 1.1 / 1.2 / 1.3 + Cooperative Matrix features, Subgroup Size Control, and DP4A properties.
        VkPhysicalDeviceShaderIntegerDotProductProperties dot_props{};
        dot_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES;
        VkPhysicalDeviceSubgroupSizeControlProperties sg_ctrl_props{};
        sg_ctrl_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
        sg_ctrl_props.pNext = &dot_props;
        VkPhysicalDeviceSubgroupProperties sg_props{};
        sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        sg_props.pNext = dev_vk13 ? static_cast<void*>(&sg_ctrl_props) : nullptr;
        VkPhysicalDeviceProperties2 sg_props2{};
        sg_props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        sg_props2.pNext = &sg_props;
        vkGetPhysicalDeviceProperties2(phys_, &sg_props2);

        VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop_feat_q{};
        coop_feat_q.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        VkPhysicalDeviceVulkan13Features vk13_q{};
        vk13_q.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        vk13_q.pNext = has_coop_ext ? &coop_feat_q : nullptr;
        VkPhysicalDeviceVulkan12Features vk12_q{};
        vk12_q.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        vk12_q.pNext = dev_vk13 ? static_cast<void*>(&vk13_q) : nullptr;
        VkPhysicalDeviceVulkan11Features vk11_q{};
        vk11_q.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        vk11_q.pNext = &vk12_q;
        VkPhysicalDeviceFeatures2 feat2_q{};
        feat2_q.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        feat2_q.pNext = &vk11_q;
        vkGetPhysicalDeviceFeatures2(phys_, &feat2_q);

        const bool disable_fast_sg = []() {
            const char* v = std::getenv("SI_VK_DISABLE_FAST_SG");
            return v && v[0] == '1';
        }();
        const bool has_sg_ctrl = !disable_fast_sg && dev_vk13 &&
                                 (vk13_q.subgroupSizeControl == VK_TRUE) &&
                                 (vk13_q.computeFullSubgroups == VK_TRUE) &&
                                 ((sg_ctrl_props.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u);
        auto sg_supported = [&](uint32_t sg) -> bool {
            return has_sg_ctrl && sg_ctrl_props.minSubgroupSize <= sg && sg_ctrl_props.maxSubgroupSize >= sg;
        };
        has_subgroup_size_32_ = sg_supported(32u);
        const bool is_intel_gpu = (props.vendorID == 0x8086);
        const bool is_intel_dgpu = is_intel_gpu && (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);
        // Select optimal subgroup width per architecture:
        // - Intel Xe-LP/LPG iGPU (128 GRFs): SIMD8 for quant GEMV/mrow (0 spills), SIMD16 for attention.
        // - Intel Alchemist/Battlemage dGPU (256 GRFs large-GRF, 16-wide EU): SIMD16 for GEMV/mrow & attention.
        // - AMD RDNA1..4 & NVIDIA Pascal..Blackwell: Wave32/Warp32.
        // - AMD Vega-20 (gfx906, Wave64-only): Wave64 across all quant GEMV/mrow/attention shaders!
        uint32_t picked_gemv_sg = 0u;
        uint32_t picked_attn_sg = 0u;
        if (is_intel_dgpu) {
            picked_gemv_sg = sg_supported(16u) ? 16u : (sg_supported(8u) ? 8u : (sg_supported(32u) ? 32u : 0u));
            picked_attn_sg = sg_supported(16u) ? 16u : (sg_supported(32u) ? 32u : 0u);
        } else if (is_intel_gpu) {
            picked_gemv_sg = sg_supported(8u) ? 8u : (sg_supported(16u) ? 16u : (sg_supported(32u) ? 32u : 0u));
            picked_attn_sg = sg_supported(16u) ? 16u : (sg_supported(8u) ? 8u : (sg_supported(32u) ? 32u : 0u));
        } else if (has_subgroup_size_32_) {
            picked_gemv_sg = 32u;
            picked_attn_sg = 32u;
        } else if (sg_supported(64u)) {
            picked_gemv_sg = 64u;
            picked_attn_sg = 64u;
        }
        if (const char* fsg = std::getenv("SI_VK_FORCE_SG"); fsg && fsg[0] != '\0') {
            const uint32_t fv = static_cast<uint32_t>(std::atoi(fsg));
            if ((fv == 8u || fv == 16u || fv == 32u || fv == 64u) && sg_supported(fv)) {
                picked_gemv_sg = fv;
                picked_attn_sg = fv;
                if (fv != 32u) has_subgroup_size_32_ = false;
            }
        }
        has_fast_sg_gemv_ = (picked_gemv_sg == 8u || picked_gemv_sg == 16u || picked_gemv_sg == 32u || picked_gemv_sg == 64u);
        gemv_sg_ = has_fast_sg_gemv_ ? picked_gemv_sg : 32u;
        mrow_sg_ = gemv_sg_;
        const uint32_t attn_sg = picked_attn_sg;
        const uint32_t max_smem_bytes = props.limits.maxComputeSharedMemorySize;
        has_attn_prefill_ = (max_smem_bytes >= 24576u);

        bool enable_coop = false;
        if (has_coop_ext && coop_feat_q.cooperativeMatrix == VK_TRUE &&
            vk12_q.shaderFloat16 == VK_TRUE && vk11_q.storageBuffer16BitAccess == VK_TRUE &&
            vk12_q.vulkanMemoryModel == VK_TRUE && has_subgroup_size_32_ && max_smem_bytes >= 32768u) {
            auto get_cm_props = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
                vkGetInstanceProcAddr(instance_, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
            if (get_cm_props) {
                uint32_t cm_cnt = 0;
                if (get_cm_props(phys_, &cm_cnt, nullptr) == VK_SUCCESS && cm_cnt > 0) {
                    std::vector<VkCooperativeMatrixPropertiesKHR> cm_props(cm_cnt);
                    for (auto& p : cm_props) p.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                    if (get_cm_props(phys_, &cm_cnt, cm_props.data()) == VK_SUCCESS) {
                        for (const auto& p : cm_props) {
                            if (p.MSize == 16u && p.NSize == 16u && p.KSize == 16u &&
                                p.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                p.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                p.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                p.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                p.scope == VK_SCOPE_SUBGROUP_KHR) {
                                enable_coop = true;
                                break;
                            }
                        }
                    }
                }
            }
        }
        if (const char* dw = std::getenv("SI_VK_DISABLE_WMMA"); dw && dw[0] == '1') {
            enable_coop = false;
        }
        if (enable_coop) {
            enabled_exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        }
        has_wmma_f16_ = enable_coop;
        has_fp16_storage_ = (vk12_q.shaderFloat16 == VK_TRUE) && (vk11_q.storageBuffer16BitAccess == VK_TRUE);
        has_fp16_mrow_ = has_fast_sg_gemv_ && has_fp16_storage_;
        const bool disable_dp4a = []() {
            const char* v = std::getenv("SI_VK_DISABLE_DP4A");
            return v && v[0] == '1';
        }();
        has_dp4a_q8_ = !disable_dp4a && has_fast_sg_gemv_ && dev_vk13 &&
                       (vk13_q.shaderIntegerDotProduct == VK_TRUE) &&
                       (dot_props.integerDotProduct4x8BitPackedSignedAccelerated == VK_TRUE) &&
                       ((sg_props.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0u);
        const bool want_push_desc = (avail_exts.count(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) > 0);
        if (want_push_desc) {
            enabled_exts.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
        }

        VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop_feat_en{};
        coop_feat_en.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        coop_feat_en.cooperativeMatrix = enable_coop ? VK_TRUE : VK_FALSE;

        VkPhysicalDeviceVulkan13Features vk13_en{};
        vk13_en.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        const bool enable_sg_ctrl = has_sg_ctrl && (has_subgroup_size_32_ || has_fast_sg_gemv_ || attn_sg > 0u);
        vk13_en.subgroupSizeControl = enable_sg_ctrl ? VK_TRUE : VK_FALSE;
        vk13_en.computeFullSubgroups = enable_sg_ctrl ? VK_TRUE : VK_FALSE;
        vk13_en.shaderIntegerDotProduct = has_dp4a_q8_ ? VK_TRUE : VK_FALSE;
        vk13_en.pNext = enable_coop ? &coop_feat_en : nullptr;

        VkPhysicalDeviceVulkan12Features vk12_en{};
        vk12_en.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        vk12_en.shaderFloat16 = vk12_q.shaderFloat16;
        vk12_en.vulkanMemoryModel = vk12_q.vulkanMemoryModel;
        vk12_en.vulkanMemoryModelDeviceScope = vk12_q.vulkanMemoryModelDeviceScope;
        vk12_en.pNext = dev_vk13 ? static_cast<void*>(&vk13_en) : nullptr;

        VkPhysicalDeviceVulkan11Features vk11_en{};
        vk11_en.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        vk11_en.storageBuffer16BitAccess = vk11_q.storageBuffer16BitAccess;
        vk11_en.pNext = &vk12_en;

        float priority = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = queue_family_;
        qci.queueCount = 1;
        qci.pQueuePriorities = &priority;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &vk11_en;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = static_cast<uint32_t>(enabled_exts.size());
        dci.ppEnabledExtensionNames = enabled_exts.data();

        VkResult r = vkCreateDevice(phys_, &dci, nullptr, &device_);
        if (r != VK_SUCCESS) {
            return Status::device_error("vkCreateDevice failed: " + vk_result_str(r));
        }

        vkGetDeviceQueue(device_, queue_family_, 0, &queue_);

        if (want_push_desc) {
            push_desc_fn_ = reinterpret_cast<PFN_vkCmdPushDescriptorSetKHR>(
                vkGetDeviceProcAddr(device_, "vkCmdPushDescriptorSetKHR"));
            has_push_desc_ = (push_desc_fn_ != nullptr);
        }

        if (supports_dmabuf_) {
            get_memory_fd_fn_ = reinterpret_cast<PFN_vkGetMemoryFdKHR>(
                vkGetDeviceProcAddr(device_, "vkGetMemoryFdKHR"));
            get_memory_fd_props_fn_ = reinterpret_cast<PFN_vkGetMemoryFdPropertiesKHR>(
                vkGetDeviceProcAddr(device_, "vkGetMemoryFdPropertiesKHR"));
            if (!get_memory_fd_fn_ || !get_memory_fd_props_fn_) {
                supports_dmabuf_ = false;
            }
        }

        // Command pool + primary command buffer + fence.
        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = queue_family_;
        if ((r = vkCreateCommandPool(device_, &cpci, nullptr, &cmd_pool_)) != VK_SUCCESS) {
            return Status::device_error("vkCreateCommandPool failed: " + vk_result_str(r));
        }

        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmd_pool_;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if ((r = vkAllocateCommandBuffers(device_, &cbai, &cmd_buf_)) != VK_SUCCESS) {
            return Status::device_error("vkAllocateCommandBuffers failed: " + vk_result_str(r));
        }

        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if ((r = vkCreateFence(device_, &fci, nullptr, &fence_)) != VK_SUCCESS) {
            return Status::device_error("vkCreateFence failed: " + vk_result_str(r));
        }

        VkPipelineCacheCreateInfo pcci{};
        pcci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        (void)vkCreatePipelineCache(device_, &pcci, nullptr, &pipe_cache_);

        // Descriptor pool supporting batched multi-layer command recording without per-op frees.
        VkDescriptorPoolSize pool_size{};
        pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        pool_size.descriptorCount = 8192;

        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.flags = 0;
        dpci.maxSets = 2048;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &pool_size;
        if ((r = vkCreateDescriptorPool(device_, &dpci, nullptr, &desc_pool_)) != VK_SUCCESS) {
            return Status::device_error("vkCreateDescriptorPool failed: " + vk_result_str(r));
        }

        // Build compute pipelines (using Wave32 subgroupSizeControl & WMMA where supported).
        const uint32_t w32 = has_subgroup_size_32_ ? 32u : 0u;
        Status st;
        if (!(st = create_pipeline(spirv::add_spv, spirv::add_spv_words, 3, 4, pipe_add_))) return st;
        if (!(st = create_pipeline(spirv::add_rmsnorm_spv, spirv::add_rmsnorm_spv_words, 5, 16, pipe_add_rmsnorm_, w32))) return st;
        if (!(st = create_pipeline(spirv::argmax_spv, spirv::argmax_spv_words, 2, 4, pipe_argmax_, w32))) return st;
        if (!(st = create_pipeline(spirv::silu_mul_spv, spirv::silu_mul_spv_words, 3, 8, pipe_silu_mul_))) return st;
        if (has_fp16_storage_) {
            if (!create_pipeline(spirv::f32_to_f16_spv, spirv::f32_to_f16_spv_words, 2, 4, pipe_f32_to_f16_) ||
                !create_pipeline(spirv::silu_mul_f16_spv, spirv::silu_mul_f16_spv_words, 4, 8, pipe_silu_mul_f16_)) {
                has_fp16_storage_ = false;
                has_fp16_mrow_ = false;
                has_wmma_f16_ = false;
            }
        }
        if (!(st = create_pipeline(spirv::rmsnorm_spv, spirv::rmsnorm_spv_words, 3, 16, pipe_rmsnorm_, w32))) return st;
        if (!(st = create_pipeline(spirv::softmax_spv, spirv::softmax_spv_words, 2, 8, pipe_softmax_))) return st;
        if (!(st = create_pipeline(spirv::rope_spv, spirv::rope_spv_words, 2, 28, pipe_rope_))) return st;
        for (uint32_t gd = 0u; gd < 4u; ++gd) {
            if (!(st = create_pipeline(spirv::gemm_spv, spirv::gemm_spv_words, 3, 24, pipe_gemm_[gd], 0u, {{0u, gd}}))) return st;
        }
        if (!(st = create_pipeline(spirv::gemm_quant_spv, spirv::gemm_quant_spv_words, 4, 32, pipe_gemm_quant_, is_intel_gpu ? 0u : w32))) return st;
        if (has_fast_sg_gemv_) {
            static constexpr uint32_t kDenseGemvM[3] = {1u, 4u, 8u};
            const uint32_t dense_wg_y = moe_quant_wg_y();
            for (uint32_t gd = 0u; gd < 4u; ++gd) {
                for (uint32_t mi = 0u; mi < 3u; ++mi) {
                    if (!(st = create_pipeline(spirv::gemm_dense_gemv_spv, spirv::gemm_dense_gemv_spv_words,
                                               3, 24, pipe_gemm_dense_gemv_[gd][mi], gemv_sg_,
                                               {{0u, gd}, {1u, gemv_sg_}, {2u, kDenseGemvM[mi]}, {4u, dense_wg_y}}))) return st;
                }
            }
            if (!(st = create_pipeline(spirv::gemm_quant_q8_0_spv, spirv::gemm_quant_q8_0_spv_words, 3, 24, pipe_gemm_quant_q8_0_, gemv_sg_, {{1u, gemv_sg_}, {2u, 0u}}))) return st;
            if (!(st = create_pipeline(spirv::gemm_quant_q8_0_spv, spirv::gemm_quant_q8_0_spv_words, 3, 24, pipe_gemm_quant_q8_0_shortk_, gemv_sg_, {{1u, gemv_sg_}, {2u, 1u}}))) return st;
            if (!(st = create_pipeline(spirv::gemm_quant_q4_k_spv, spirv::gemm_quant_q4_k_spv_words, 3, 24, pipe_gemm_quant_q4_k_, gemv_sg_, {{1u, gemv_sg_}}))) return st;
            if (!(st = create_pipeline(spirv::gemm_quant_q5_k_spv, spirv::gemm_quant_q5_k_spv_words, 3, 24, pipe_gemm_quant_q5_k_, gemv_sg_, {{1u, gemv_sg_}}))) return st;
            if (!(st = create_pipeline(spirv::gemm_quant_q6_k_spv, spirv::gemm_quant_q6_k_spv_words, 3, 24, pipe_gemm_quant_q6_k_, gemv_sg_, {{1u, gemv_sg_}}))) return st;
            if (!(st = create_pipeline(spirv::gemm_quant_nvfp4_spv, spirv::gemm_quant_nvfp4_spv_words, 3, 24, pipe_gemm_quant_nvfp4_, gemv_sg_, {{1u, gemv_sg_}}))) return st;
            if (!(st = create_pipeline(spirv::gemm_quant_iq3_xxs_spv, spirv::gemm_quant_iq3_xxs_spv_words, 4, 24, pipe_gemm_quant_iq3_xxs_, gemv_sg_, {{1u, gemv_sg_}}))) return st;
            if (!(st = create_pipeline(spirv::gemm_quant_iq4_xs_spv, spirv::gemm_quant_iq4_xs_spv_words, 3, 24, pipe_gemm_quant_iq4_xs_, gemv_sg_, {{1u, gemv_sg_}}))) return st;
            if (has_dp4a_q8_) {
                if (!create_pipeline(spirv::f32_to_q8_1_spv, spirv::f32_to_q8_1_spv_words, 3, 4, pipe_f32_to_q8_1_)) {
                    has_dp4a_q8_ = false;
                } else {
                    static constexpr uint32_t kDp4aM[8] = {1u, 4u, 5u, 6u, 7u, 8u, 12u, 16u};
                    const uint32_t wg_y = moe_quant_wg_y();
                    auto init_dp4a_family = [&](const uint32_t* spv, std::size_t words,
                                                PipelineBundle* arr, uint32_t spec_dt, uint32_t cnt = 7u) {
                        for (uint32_t di = 0u; di < cnt && has_dp4a_q8_; ++di) {
                            const Status pst = (spec_dt == 0u)
                                ? create_pipeline(spv, words, 4, 24, arr[di], mrow_sg_,
                                                  {{0u, kDp4aM[di]}, {1u, mrow_sg_}, {4u, wg_y}})
                                : create_pipeline(spv, words, 4, 24, arr[di], mrow_sg_,
                                                  {{0u, kDp4aM[di]}, {1u, mrow_sg_}, {2u, spec_dt}, {4u, wg_y}});
                            if (!pst) has_dp4a_q8_ = false;
                        }
                    };
                    init_dp4a_family(spirv::gemm_quant_q8_0_dp4a_spv, spirv::gemm_quant_q8_0_dp4a_spv_words, pipe_gemm_quant_q8_0_dp4a_, 0u, 8u);
                    init_dp4a_family(spirv::gemm_quant_k_dp4a_spv, spirv::gemm_quant_k_dp4a_spv_words, pipe_gemm_quant_q4_k_dp4a_, 5u);
                    init_dp4a_family(spirv::gemm_quant_k_dp4a_spv, spirv::gemm_quant_k_dp4a_spv_words, pipe_gemm_quant_q5_k_dp4a_, 9u);
                    init_dp4a_family(spirv::gemm_quant_k_dp4a_spv, spirv::gemm_quant_k_dp4a_spv_words, pipe_gemm_quant_q6_k_dp4a_, 6u);
                }
            }
            if (has_fp16_mrow_) {
                auto init_mrow_family = [&](const uint32_t* spv, std::size_t words, PipelineBundle* arr) {
                    for (uint32_t m_spec = 4u; m_spec <= 8u && has_fp16_mrow_; ++m_spec) {
                        if (!create_pipeline(spv, words, 3, 24, arr[m_spec - 4u], mrow_sg_,
                                             {{0u, m_spec}, {1u, mrow_sg_}})) {
                            has_fp16_mrow_ = false;
                        }
                    }
                };
                init_mrow_family(spirv::gemm_quant_q8_0_mrow_spv, spirv::gemm_quant_q8_0_mrow_spv_words, pipe_gemm_quant_q8_0_mrow_);
                init_mrow_family(spirv::gemm_quant_q4_k_mrow_spv, spirv::gemm_quant_q4_k_mrow_spv_words, pipe_gemm_quant_q4_k_mrow_);
                init_mrow_family(spirv::gemm_quant_q5_k_mrow_spv, spirv::gemm_quant_q5_k_mrow_spv_words, pipe_gemm_quant_q5_k_mrow_);
                init_mrow_family(spirv::gemm_quant_q6_k_mrow_spv, spirv::gemm_quant_q6_k_mrow_spv_words, pipe_gemm_quant_q6_k_mrow_);
                init_mrow_family(spirv::gemm_quant_nvfp4_mrow_spv, spirv::gemm_quant_nvfp4_mrow_spv_words, pipe_gemm_quant_nvfp4_mrow_);
            }
            if (!(st = create_pipeline(spirv::gemm_quant_qkv_q4_k_spv, spirv::gemm_quant_qkv_q4_k_spv_words, 7, 12, pipe_qkv_q4_k_[0], mrow_sg_, {{0u, 0u}, {1u, mrow_sg_}}))) return st;
            if (!(st = create_pipeline(spirv::gemm_quant_qkv_q4_k_spv, spirv::gemm_quant_qkv_q4_k_spv_words, 7, 12, pipe_qkv_q4_k_[1], mrow_sg_, {{0u, 1u}, {1u, mrow_sg_}}))) return st;
            if (!(st = create_pipeline(spirv::gemm_quant_qkv_q8_0_spv, spirv::gemm_quant_qkv_q8_0_spv_words, 7, 12, pipe_qkv_q8_0_, gemv_sg_, {{1u, gemv_sg_}}))) return st;
            if (!(st = create_pipeline(spirv::gemm_quant_gate_up_silu_q4_k_spv, spirv::gemm_quant_gate_up_silu_q4_k_spv_words, 4, 12, pipe_gate_up_silu_q4_k_, gemv_sg_, {{1u, gemv_sg_}}))) return st;
            if (!(st = create_pipeline(spirv::gemm_quant_gate_up_silu_q8_0_spv, spirv::gemm_quant_gate_up_silu_q8_0_spv_words, 4, 12, pipe_gate_up_silu_q8_0_, gemv_sg_, {{1u, gemv_sg_}}))) return st;
            if (!(st = create_pipeline(spirv::gemm_quant_gate_up_silu_nvfp4_spv, spirv::gemm_quant_gate_up_silu_nvfp4_spv_words, 4, 12, pipe_gate_up_silu_nvfp4_, gemv_sg_, {{1u, gemv_sg_}}))) return st;
            if (!(st = create_pipeline(spirv::gemm_quant_qkv_nvfp4_spv, spirv::gemm_quant_qkv_nvfp4_spv_words, 7, 12, pipe_qkv_nvfp4_, gemv_sg_, {{1u, gemv_sg_}}))) return st;
        }
        if (has_wmma_f16_) {
            for (uint32_t dt = 0u; dt < 12u; ++dt) {
                if (!create_pipeline(spirv::gemm_quant_wmma_spv, spirv::gemm_quant_wmma_spv_words,
                                     3, 28, pipe_gemm_quant_wmma_[dt], 32u, {{0u, dt}}) ||
                    !create_pipeline(spirv::gemm_quant_wmma_m16_spv, spirv::gemm_quant_wmma_m16_spv_words,
                                     3, 28, pipe_gemm_quant_wmma_m16_[dt], 32u, {{0u, dt}})) {
                    has_wmma_f16_ = false;
                    break;
                }
            }
        }
        if (has_wmma_f16_) {
            has_attn_wmma_ = create_pipeline(spirv::attention_prefill_wmma_spv, spirv::attention_prefill_wmma_spv_words,
                                             4, 44, pipe_attention_prefill_wmma_[0], 32u, {{0u, 64u}}).is_ok() &&
                             create_pipeline(spirv::attention_prefill_wmma_spv, spirv::attention_prefill_wmma_spv_words,
                                             4, 44, pipe_attention_prefill_wmma_[1], 32u, {{0u, 128u}}).is_ok();
            has_attn_wmma_256_ = has_attn_wmma_ && max_smem_bytes >= 49152u &&
                             create_pipeline(spirv::attention_prefill_wmma_spv, spirv::attention_prefill_wmma_spv_words,
                                             4, 44, pipe_attention_prefill_wmma_[2], 32u, {{0u, 256u}}).is_ok();
            has_attn_wmma_512_ = has_attn_wmma_ && max_smem_bytes >= 65536u &&
                             create_pipeline(spirv::attention_prefill_wmma_hd512_spv, spirv::attention_prefill_wmma_hd512_spv_words,
                                             4, 44, pipe_attention_prefill_wmma_512_, 32u).is_ok();
        }
        const uint32_t attn_steps_256 = (attn_sg > 0u) ? (256u / attn_sg) : 8u;
        const uint32_t attn_steps_512 = (attn_sg > 0u) ? (512u / attn_sg) : 16u;
        const uint32_t attn_sg_val    = (attn_sg > 0u) ? attn_sg : 32u;
        if (!(st = create_pipeline(spirv::attention_spv, spirv::attention_spv_words, 4, 44, pipe_attention_, attn_sg, {{0u, attn_steps_256}, {1u, attn_sg_val}}))) return st;
        if (!(st = create_pipeline(spirv::attention_spv, spirv::attention_spv_words, 4, 44, pipe_attention_512_, attn_sg, {{0u, attn_steps_512}, {1u, attn_sg_val}}))) return st;
        if (has_attn_prefill_) {
            const uint32_t exact_sg = (attn_sg > 0u) ? 1u : 0u;
            const uint32_t f32_br   = (attn_sg_val <= 32u) ? 8u : 4u;
            attn_prefill_f32_br_ = f32_br;
            if (!create_pipeline(spirv::attention_prefill_spv, spirv::attention_prefill_spv_words, 4, 44, pipe_attention_prefill_, attn_sg,
                                 {{0u, attn_steps_256}, {1u, attn_sg_val}, {2u, exact_sg}, {3u, 0u}, {4u, 4u}})) {
                has_attn_prefill_ = false;
            } else {
                (void)create_pipeline(spirv::attention_prefill_spv, spirv::attention_prefill_spv_words, 4, 44, pipe_attention_prefill_f32_, attn_sg,
                                      {{0u, attn_steps_256}, {1u, attn_sg_val}, {2u, exact_sg}, {3u, 1u}, {4u, f32_br}});
            }
        }
        if (!(st = create_pipeline(spirv::attention_splitk_spv, spirv::attention_splitk_spv_words, 5, 36, pipe_attention_splitk_, attn_sg, {{0u, attn_steps_256}, {1u, attn_sg_val}}))) return st;
        if (!(st = create_pipeline(spirv::attention_splitk_spv, spirv::attention_splitk_spv_words, 5, 36, pipe_attention_splitk_512_, attn_sg, {{0u, attn_steps_512}, {1u, attn_sg_val}}))) return st;
        // Skip GQA-unrolled SIMD32 splitk on 128-GRF Intel Xe-LP (spills 150-1700 regs vs 0 spills on SIMD16 splitk).
        if (has_subgroup_size_32_ && !is_intel_gpu) {
            static constexpr uint32_t kGqaVals[3] = {2u, 4u, 8u};
            has_splitk_gqa_ = true;
            for (uint32_t gi = 0u; gi < 3u; ++gi) {
                if (!create_pipeline(spirv::attention_splitk_gqa_spv, spirv::attention_splitk_gqa_spv_words,
                                     5, 36, pipe_attention_splitk_gqa_[gi], 32u, {{0u, kGqaVals[gi]}, {1u, 4u}})) {
                    has_splitk_gqa_ = false;
                    break;
                }
            }
            has_splitk_gqa_256_ = has_splitk_gqa_ &&
                create_pipeline(spirv::attention_splitk_gqa_spv, spirv::attention_splitk_gqa_spv_words,
                                5, 36, pipe_attention_splitk_gqa_256_g2_, 32u, {{0u, 2u}, {1u, 8u}}).is_ok();
            has_splitk_gqa_512_ = has_splitk_gqa_ &&
                create_pipeline(spirv::attention_splitk_gqa_spv, spirv::attention_splitk_gqa_spv_words,
                                5, 36, pipe_attention_splitk_gqa_512_g2_, 32u, {{0u, 2u}, {1u, 16u}}).is_ok() &&
                create_pipeline(spirv::attention_splitk_gqa_spv, spirv::attention_splitk_gqa_spv_words,
                                5, 36, pipe_attention_splitk_gqa_512_g4_, 32u, {{0u, 4u}, {1u, 16u}}).is_ok();
        }
        if (!(st = create_pipeline(spirv::attention_reduce_spv, spirv::attention_reduce_spv_words, 3, 16, pipe_attention_reduce_))) return st;
        if (!(st = create_pipeline(spirv::kv_store_spv, spirv::kv_store_spv_words, 4, 20, pipe_kv_store_, w32))) return st;
        if (!(st = create_pipeline(spirv::qk_norm_rope_spv, spirv::qk_norm_rope_spv_words, 4, 36, pipe_qk_norm_rope_, w32))) return st;
        if (!(st = create_pipeline(spirv::qk_norm_rope_kv_store_spv, spirv::qk_norm_rope_kv_store_spv_words, 7, 40, pipe_qk_norm_rope_kv_store_, w32))) return st;
        if (!(st = create_pipeline(spirv::embedding_spv, spirv::embedding_spv_words, 4, 20, pipe_embedding_))) return st;
        if (!(st = create_pipeline(spirv::scale_bias_add_spv, spirv::scale_bias_add_spv_words, 2, 16, pipe_scale_bias_add_))) return st;
        if (!(st = create_pipeline(spirv::hc_ops_spv, spirv::hc_ops_spv_words, 5, 28, pipe_hc_ops_))) return st;
        const bool disable_gdn = []() {
            const char* v = std::getenv("SI_VK_DISABLE_GDN");
            return v && v[0] == '1';
        }();
        has_gdn_ = !disable_gdn;
        if (has_gdn_) {
            has_gdn_shuf16_ = (attn_sg >= 16u) &&
                              ((sg_props.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0u);
            static constexpr uint32_t kGdnLx[4] = {64u, 64u, 128u, 64u};
            for (uint32_t pass = 0u; pass < 4u && has_gdn_; ++pass) {
                const uint32_t req_sg = ((pass >= 1u) && has_gdn_shuf16_) ? attn_sg : 0u;
                const uint32_t shuf_c = ((pass >= 1u) && has_gdn_shuf16_) ? 1u : 0u;
                if (!create_pipeline(spirv::gdn_step_spv, spirv::gdn_step_spv_words, 8, 64,
                                     pipe_gdn_step_[pass], req_sg, {{0u, pass}, {1u, kGdnLx[pass]}, {2u, shuf_c}})) {
                    has_gdn_ = false;
                }
            }
            if (has_gdn_ && has_gdn_shuf16_) {
                if (!create_pipeline(spirv::gdn_step_spv, spirv::gdn_step_spv_words, 8, 64,
                                     pipe_gdn_step_[4], attn_sg, {{0u, 2u}, {1u, 128u}, {2u, 2u}})) {
                    has_gdn_shuf16_ = false;
                }
            }
        }
        if (has_fast_sg_gemv_) {
            if (!(st = create_pipeline(spirv::hc_fused_q8_0_spv, spirv::hc_fused_q8_0_spv_words, 4, 16, pipe_hc_down_inj_split_q8_0_, gemv_sg_, {{1u, gemv_sg_}, {2u, 0u}}))) return st;
            if (!(st = create_pipeline(spirv::hc_fused_q8_0_spv, spirv::hc_fused_q8_0_spv_words, 4, 16, pipe_hc_up_mix_q8_0_, gemv_sg_, {{1u, gemv_sg_}, {2u, 1u}}))) return st;
            if (has_dp4a_q8_) {
                static constexpr uint32_t kHcUpM[3] = {1u, 4u, 8u};
                const uint32_t hc_wg_y = moe_quant_wg_y();
                bool hc_ok = create_pipeline(spirv::hc_fused_q8_0_dp4a_spv, spirv::hc_fused_q8_0_dp4a_spv_words,
                                             5, 16, pipe_hc_down_inj_split_q8_0_dp4a_, gemv_sg_,
                                             {{1u, gemv_sg_}, {2u, 0u}, {3u, 1u}, {4u, hc_wg_y}}).is_ok();
                for (uint32_t mi = 0u; mi < 3u && hc_ok; ++mi) {
                    hc_ok = create_pipeline(spirv::hc_fused_q8_0_dp4a_spv, spirv::hc_fused_q8_0_dp4a_spv_words,
                                            5, 16, pipe_hc_up_mix_q8_0_dp4a_[mi], gemv_sg_,
                                            {{1u, gemv_sg_}, {2u, 1u}, {3u, kHcUpM[mi]}, {4u, hc_wg_y}}).is_ok();
                }
                if (hc_ok) {
                    if (!create_pipeline(spirv::hc_norm_q8_spv, spirv::hc_norm_q8_spv_words,
                                         7, 24, pipe_hc_norm_q8_).is_ok()) {
                        destroy_pipeline(pipe_hc_norm_q8_);
                    }
                } else {
                    destroy_pipeline(pipe_hc_down_inj_split_q8_0_dp4a_);
                    for (auto& p : pipe_hc_up_mix_q8_0_dp4a_) destroy_pipeline(p);
                }
            }
        }
        const bool has_moe_topk =
            create_pipeline(spirv::moe_topk_softmax_spv, spirv::moe_topk_softmax_spv_words,
                            4, 28, pipe_moe_topk_softmax_, w32).is_ok();
        if (has_moe_topk && has_fp16_storage_) {
            const uint32_t moe_req_sg = has_fast_sg_gemv_ ? gemv_sg_ : 0u;
            const uint32_t moe_wg_x = gemv_sg_;
            has_moe_nvfp4_ =
                create_pipeline(spirv::moe_gate_up_act_nvfp4_spv, spirv::moe_gate_up_act_nvfp4_spv_words,
                                5, 20, pipe_moe_gate_up_act_nvfp4_, moe_req_sg, {{1u, moe_wg_x}}).is_ok() &&
                create_pipeline(spirv::moe_down_reduce_nvfp4_spv, spirv::moe_down_reduce_nvfp4_spv_words,
                                5, 16, pipe_moe_down_reduce_nvfp4_, moe_req_sg, {{1u, moe_wg_x}}).is_ok();
        }
        has_moe_quant_ = has_moe_topk && has_fast_sg_gemv_;
        has_moe_grouped_ = has_moe_quant_ && has_dp4a_q8_ &&
            create_pipeline(spirv::moe_group_experts_spv, spirv::moe_group_experts_spv_words,
                            4, 20, pipe_moe_group_experts_).is_ok() &&
            create_pipeline(spirv::moe_reduce_slots_spv, spirv::moe_reduce_slots_spv_words,
                            3, 16, pipe_moe_reduce_slots_).is_ok();

        // Populate DeviceInfo.
        info_.id = "vulkan:" + std::to_string(index_);
        info_.backend_name = "vulkan";
        info_.name = props.deviceName;
        info_.vendor = vendor_name_from_id(props.vendorID);
        info_.arch = infer_vk_arch(props.vendorID, props.deviceID, props.deviceName);
        info_.device_index = index_;

        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            info_.kind = DeviceKind::DiscreteGpu;
        } else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
            info_.kind = DeviceKind::IntegratedGpu;
        } else {
            info_.kind = DeviceKind::Cpu;
        }

        // Sum device-local heaps (on APUs, also consider shared host-visible heap if larger).
        uint64_t dev_local_mem = 0;
        uint64_t max_heap = 0;
        for (uint32_t i = 0; i < mem_props_.memoryHeapCount; ++i) {
            max_heap = std::max<uint64_t>(max_heap, mem_props_.memoryHeaps[i].size);
            if (mem_props_.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                dev_local_mem += mem_props_.memoryHeaps[i].size;
            }
        }
        if (info_.kind == DeviceKind::IntegratedGpu) {
            info_.mem_total_bytes = std::max(dev_local_mem, max_heap);
        } else {
            info_.mem_total_bytes = dev_local_mem > 0 ? dev_local_mem : max_heap;
        }
        info_.mem_avail_bytes = info_.mem_total_bytes;

        info_.unified_memory = (info_.kind == DeviceKind::IntegratedGpu || info_.kind == DeviceKind::Cpu);
        info_.supports_dmabuf = supports_dmabuf_;
        info_.coherent_host_group_id = info_.unified_memory ? 1u : 0u;
        info_.supported_ops = OpBit::CoreM0 | OpBit::MoeRoute;
        // Upload read-only 33.9 KiB GGML IQ1/IQ2/IQ3 grid LUT buffer once for native GPU decoding.
        {
            std::vector<uint32_t> lut(8736u, 0u);
            using namespace rad_ggml_tbl;
            std::memcpy(lut.data() + 0u,    rad_ggml_ksigns_iq2xs, sizeof(rad_ggml_ksigns_iq2xs));
            std::memcpy(lut.data() + 32u,   rad_ggml_iq2xxs_grid,  sizeof(rad_ggml_iq2xxs_grid));
            std::memcpy(lut.data() + 544u,  rad_ggml_iq2xs_grid,   sizeof(rad_ggml_iq2xs_grid));
            std::memcpy(lut.data() + 1568u, rad_ggml_iq2s_grid,    sizeof(rad_ggml_iq2s_grid));
            std::memcpy(lut.data() + 3616u, rad_ggml_iq3xxs_grid,  sizeof(rad_ggml_iq3xxs_grid));
            std::memcpy(lut.data() + 3872u, rad_ggml_iq3s_grid,    sizeof(rad_ggml_iq3s_grid));
            std::memcpy(lut.data() + 4384u, rad_ggml_iq1s_grid,    sizeof(rad_ggml_iq1s_grid));
            for (uint32_t i = 0u; i < 256u; ++i) {
                const uint32_t lo = static_cast<uint32_t>(static_cast<uint8_t>(rad_ggml_kvalues_iq4nl[i & 15u]));
                const uint32_t hi = static_cast<uint32_t>(static_cast<uint8_t>(rad_ggml_kvalues_iq4nl[i >> 4u]));
                lut[8480u + i] = lo | (hi << 16u);
            }
            auto lb = allocate(lut.size() * sizeof(uint32_t), MemDomain::DeviceLocal);
            if (!lb) return lb.status();
            if (Status ust = copy_to_device(**lb, 0, lut.data(), lut.size() * sizeof(uint32_t)); !ust) return ust;
            iq_lut_buf_ = std::move(*lb);
        }

        info_.supported_quants = QuantBit::F32 | QuantBit::F16 | QuantBit::BF16 |
                                 QuantBit::FP8_E4M3 | QuantBit::I8 | QuantBit::MXFP4 | QuantBit::MXFP8 |
                                 QuantBit::NVFP4 | QuantBit::NVFP4_SPLIT | QuantBit::AllGgml;

        char extra[640];
        std::snprintf(extra, sizeof(extra), "vk=%u.%u.%u driver=%s (%s) dmabuf=%s wmma=%s fp16_mrow=%s fast_sg=%s wave32=%s sg=%u/%u smem=%uKB",
                      VK_API_VERSION_MAJOR(props.apiVersion),
                      VK_API_VERSION_MINOR(props.apiVersion),
                      VK_API_VERSION_PATCH(props.apiVersion),
                      driver_props.driverName,
                      driver_props.driverInfo,
                      supports_dmabuf_ ? "yes" : "no",
                      has_wmma_f16_ ? "f16" : "no",
                      has_fp16_mrow_ ? "yes" : "no",
                      has_fast_sg_gemv_ ? "yes" : "no",
                      has_subgroup_size_32_ ? "yes" : "no",
                      gemv_sg_, attn_sg_val, max_smem_bytes / 1024u);
        info_.extra_info = extra;

        return Status::ok();
    }

    const DeviceInfo& info() const noexcept override { return info_; }
    DeviceInfo& mutable_info() noexcept override { return info_; }

    StatusOr<BufferPtr> allocate(std::size_t bytes, MemDomain domain) override {
        if (bytes == 0) bytes = 64;
        const std::size_t vk_alloc_size = ((bytes + 63) / 64) * 64;
        const bool want_dmabuf = (domain == MemDomain::DmaBuf);
        if (want_dmabuf && !supports_dmabuf_) {
            return Status::unimplemented(info_.id + " does not support VK_EXT_external_memory_dma_buf");
        }

        // Fast path: reuse an idle cached buffer from the per-size transient pool (zero ioctls!).
        const bool poolable = !want_dmabuf && vk_alloc_size <= kMaxPoolableBufBytes;
        if (poolable) {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            const uint64_t key = pool_key(vk_alloc_size, domain);
            auto it = free_pool_.find(key);
            if (it != free_pool_.end() && !it->second.empty()) {
                VkAllocHandle h = it->second.back();
                it->second.pop_back();
                free_pool_bytes_ -= h.alloc_size;
                return BufferPtr(std::make_shared<VulkanBuffer>(
                    *this, device_, h.buf, h.mem, bytes, h.alloc_size, domain, h.mapped,
                    false, true, get_memory_fd_fn_));
            }
        }

        VkBuffer buf = VK_NULL_HANDLE;
        if (Status cst = create_vk_buffer(vk_alloc_size, want_dmabuf, buf, nullptr); !cst) return cst;

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, buf, &req);

        uint32_t mem_type = UINT32_MAX;
        bool map_memory = false;

        uint32_t fallback_mem_type = UINT32_MAX;
        if (domain == MemDomain::UnifiedShared && !want_dmabuf) {
            // Prefer HOST_CACHED GTT (WB-cached on CPU -> 42 GB/s CPU + 75 GB/s GPU on APUs!)
            // instead of uncached WC BAR (150 MB/s CPU reads), falling back to DEVICE_LOCAL if GTT is full.
            mem_type = find_memory_type(
                req.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                    VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
            fallback_mem_type = find_memory_type(
                req.memoryTypeBits,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            if (mem_type != UINT32_MAX) {
                map_memory = true;
            }
        }
        if (mem_type == UINT32_MAX &&
            (want_dmabuf || domain == MemDomain::UnifiedShared || domain == MemDomain::HostPinned ||
             info_.unified_memory)) {
            // On LLC-coherent UMA iGPUs (e.g. Intel UHD 770 Xe-LP), prefer DEVICE_LOCAL | HOST_VISIBLE |
            // HOST_COHERENT | HOST_CACHED so CPU reads hit shared LLC instead of uncached WC (~30+ GB/s vs 150 MB/s).
            // Falls back cleanly to DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT on AMD RADV.
            if (info_.unified_memory && !want_dmabuf) {
                mem_type = find_memory_type(
                    req.memoryTypeBits,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
                if (mem_type != UINT32_MAX) {
                    fallback_mem_type = find_memory_type(
                        req.memoryTypeBits,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
                }
            }
            if (mem_type == UINT32_MAX) {
                mem_type = find_memory_type(
                    req.memoryTypeBits,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            }
            if (mem_type == UINT32_MAX) {
                mem_type = find_memory_type(
                    req.memoryTypeBits,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            }
            if (mem_type != UINT32_MAX) {
                map_memory = true;
            }
        }
        if (mem_type == UINT32_MAX) {
            mem_type = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        }
        if (mem_type == UINT32_MAX) {
            vkDestroyBuffer(device_, buf, nullptr);
            return Status::out_of_memory("No suitable Vulkan memory type");
        }

        VkExportMemoryAllocateInfo export_info{};
        export_info.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
        export_info.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

        VkMemoryDedicatedAllocateInfo dedicated_info{};
        dedicated_info.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
        dedicated_info.buffer = buf;

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mem_type;
        if (want_dmabuf) {
            export_info.pNext = &dedicated_info;
            mai.pNext = &export_info;
        }

        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkResult r = vkAllocateMemory(device_, &mai, nullptr, &mem);
        if (r != VK_SUCCESS && fallback_mem_type != UINT32_MAX && fallback_mem_type != mem_type) {
            mai.memoryTypeIndex = fallback_mem_type;
            r = vkAllocateMemory(device_, &mai, nullptr, &mem);
        }
        if (r != VK_SUCCESS) {
            vkDestroyBuffer(device_, buf, nullptr);
            return Status::out_of_memory("vkAllocateMemory failed: " + vk_result_str(r));
        }

        r = vkBindBufferMemory(device_, buf, mem, 0);
        if (r != VK_SUCCESS) {
            vkFreeMemory(device_, mem, nullptr);
            vkDestroyBuffer(device_, buf, nullptr);
            return Status::device_error("vkBindBufferMemory failed: " + vk_result_str(r));
        }

        void* mapped = nullptr;
        if (map_memory) {
            if (vkMapMemory(device_, mem, 0, vk_alloc_size, 0, &mapped) != VK_SUCCESS) {
                mapped = nullptr;
            }
        }

        return BufferPtr(std::make_shared<VulkanBuffer>(
            *this, device_, buf, mem, bytes, vk_alloc_size, domain, mapped,
            want_dmabuf, poolable, get_memory_fd_fn_));
    }

    StatusOr<BufferPtr> import_dmabuf(int dmabuf_fd, std::size_t bytes) override {
        if (!supports_dmabuf_ || !get_memory_fd_props_fn_) {
            return Status::unimplemented(info_.id + " does not support DMA-BUF import");
        }
        if (dmabuf_fd < 0 || bytes == 0) {
            return Status::invalid_argument("Invalid DMA-BUF fd or size");
        }

        // Vulkan takes ownership of the fd passed to VkImportMemoryFdInfoKHR on success,
        // so duplicate the caller's fd first.
        int dup_fd = ::dup(dmabuf_fd);
        if (dup_fd < 0) {
            return Status::io_error("dup(dmabuf_fd) failed");
        }

        VkMemoryFdPropertiesKHR fd_props{};
        fd_props.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;
        VkResult r = get_memory_fd_props_fn_(
            device_, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, dup_fd, &fd_props);
        if (r != VK_SUCCESS) {
            ::close(dup_fd);
            return Status::device_error("vkGetMemoryFdPropertiesKHR failed: " + vk_result_str(r));
        }

        VkBuffer buf = VK_NULL_HANDLE;
        if (Status cst = create_vk_buffer(bytes, true, buf, "import_dmabuf"); !cst) {
            ::close(dup_fd);
            return cst;
        }

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, buf, &req);

        const uint32_t valid_bits = req.memoryTypeBits & fd_props.memoryTypeBits;
        uint32_t mem_type = find_memory_type(
            valid_bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (mem_type == UINT32_MAX) {
            mem_type = find_memory_type(valid_bits, 0);
        }
        if (mem_type == UINT32_MAX) {
            vkDestroyBuffer(device_, buf, nullptr);
            ::close(dup_fd);
            return Status::device_error("No compatible Vulkan memory type for imported DMA-BUF");
        }

        VkImportMemoryFdInfoKHR import_info{};
        import_info.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
        import_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        import_info.fd = dup_fd;

        VkMemoryDedicatedAllocateInfo dedicated_info{};
        dedicated_info.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
        dedicated_info.buffer = buf;
        import_info.pNext = &dedicated_info;

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext = &import_info;
        mai.allocationSize = std::max<VkDeviceSize>(req.size, bytes);
        mai.memoryTypeIndex = mem_type;

        VkDeviceMemory mem = VK_NULL_HANDLE;
        r = vkAllocateMemory(device_, &mai, nullptr, &mem);
        if (r != VK_SUCCESS) {
            vkDestroyBuffer(device_, buf, nullptr);
            ::close(dup_fd);
            return Status::device_error("vkAllocateMemory (import_dmabuf) failed: " + vk_result_str(r));
        }
        // On success, Vulkan owns dup_fd.

        r = vkBindBufferMemory(device_, buf, mem, 0);
        if (r != VK_SUCCESS) {
            vkFreeMemory(device_, mem, nullptr);
            vkDestroyBuffer(device_, buf, nullptr);
            return Status::device_error("vkBindBufferMemory (import_dmabuf) failed: " + vk_result_str(r));
        }

        void* mapped = nullptr;
        if (mem_props_.memoryTypes[mem_type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
            if (vkMapMemory(device_, mem, 0, bytes, 0, &mapped) != VK_SUCCESS) {
                mapped = nullptr;
            }
        }

        return BufferPtr(std::make_shared<VulkanBuffer>(
            *this, device_, buf, mem, bytes, bytes, MemDomain::DmaBuf, mapped,
            false, false, get_memory_fd_fn_));
    }

    void release_buffer(VkAllocHandle h) noexcept {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        invalidate_a_caches_locked(h.buf);
        if (recording_) {
            // Defer destruction/recycling until the open command buffer finishes executing!
            pending_retire_bytes_ += h.alloc_size;
            pending_retire_.push_back(h);
            return;
        }
        recycle_or_destroy_locked(h);
    }

    Status copy_to_device(Buffer& dst, std::size_t dst_offset,
                          const void* src, std::size_t bytes) override {
        if (dst_offset + bytes > dst.size_bytes()) {
            return Status::invalid_argument("vulkan copy_to_device out of range");
        }
        if (bytes == 0) return Status::ok();
        if (dst.host_ptr()) {
            {
                std::lock_guard<std::mutex> lock(queue_mutex_);
                invalidate_a_caches_locked();
                if (recording_) {
                    Status st = flush_batch_locked();
                    if (!st) return st;
                }
            }
            std::memcpy(static_cast<uint8_t*>(dst.host_ptr()) + dst_offset, src, bytes);
            return Status::ok();
        }
        // Staging path for non-host-visible discrete VRAM.
        auto stage_or = allocate(bytes, MemDomain::HostPinned);
        if (!stage_or) return stage_or.status();
        std::memcpy((*stage_or)->host_ptr(), src, bytes);
        return copy_buffer_cmd(static_cast<const VulkanBuffer&>(**stage_or), 0,
                               static_cast<const VulkanBuffer&>(dst), dst_offset, bytes, true);
    }

    Status copy_from_device(void* dst, const Buffer& src, std::size_t src_offset,
                            std::size_t bytes) override {
        if (src_offset + bytes > src.size_bytes()) {
            return Status::invalid_argument("vulkan copy_from_device out of range");
        }
        if (bytes == 0) return Status::ok();
        if (src.host_ptr()) {
            {
                std::lock_guard<std::mutex> lock(queue_mutex_);
                if (recording_) {
                    Status st = flush_batch_locked();
                    if (!st) return st;
                }
            }
            std::memcpy(dst, static_cast<const uint8_t*>(src.host_ptr()) + src_offset, bytes);
            return Status::ok();
        }
        auto stage_or = allocate(bytes, MemDomain::HostPinned);
        if (!stage_or) return stage_or.status();
        Status st = copy_buffer_cmd(static_cast<const VulkanBuffer&>(src), src_offset,
                                    static_cast<const VulkanBuffer&>(**stage_or), 0, bytes, true);
        if (!st) return st;
        std::memcpy(dst, (*stage_or)->host_ptr(), bytes);
        return Status::ok();
    }

    Status copy_buffer(Stream&, const Buffer& src, std::size_t src_offset,
                       Buffer& dst, std::size_t dst_offset, std::size_t bytes) override {
        if (src_offset + bytes > src.size_bytes() || dst_offset + bytes > dst.size_bytes()) {
            return Status::invalid_argument("vulkan copy_buffer out of range");
        }
        if (bytes == 0) return Status::ok();
        const auto* sv = dynamic_cast<const VulkanBuffer*>(&src);
        const auto* dv = dynamic_cast<const VulkanBuffer*>(&dst);
        if (!sv || !dv) {
            return Status::invalid_argument("Non-Vulkan buffer passed to vulkan copy_buffer");
        }
        return copy_buffer_cmd(*sv, src_offset, *dv, dst_offset, bytes, false);
    }

    Stream& default_stream() noexcept override { return stream_; }

    Status synchronize() override {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (recording_) {
            return flush_batch_locked();
        }
        return Status::ok();
    }

    // -----------------------------------------------------------------------
    // Core compute op dispatches
    // -----------------------------------------------------------------------

    Status op_add(Stream&, const Buffer& a, const Buffer& b, Buffer& y,
                  const AddParams& p) override {
        if (p.count == 0) return Status::ok();
        struct Push { uint32_t count; } pc{p.count};
        const uint32_t gx = (p.count + 255u) / 256u;
        return dispatch_compute(pipe_add_, {&a, &b, &y}, &pc, sizeof(pc), gx, 1, 1, 1u << 2);
    }

    Status op_add_rmsnorm(Stream&, const Buffer& a, const Buffer& b, const Buffer& w,
                          Buffer& h_out, Buffer& y_norm, const RmsNormParams& p) override {
        if (p.rows == 0 || p.cols == 0) return Status::ok();
        struct Push { uint32_t rows; uint32_t cols; float eps; uint32_t add_one; } pc{
            p.rows, p.cols, p.eps, p.add_one ? 1u : 0u};
        return dispatch_compute(pipe_add_rmsnorm_, {&a, &b, &w, &h_out, &y_norm},
                                &pc, sizeof(pc), p.rows, 1, 1, (1u << 3) | (1u << 4));
    }

    StatusOr<int32_t> op_argmax(Stream&, const Buffer& x, uint32_t count) override {
        if (count == 0) return 0;
        if (Status st = ensure_buf(argmax_buf_, 64u, MemDomain::HostPinned); !st) return st;
        struct Push { uint32_t count; } pc{count};
        Status st = dispatch_compute(pipe_argmax_, {&x, argmax_buf_.get()},
                                     &pc, sizeof(pc), 1, 1, 1, 1u << 1);
        if (!st) return st;
        int32_t best = 0;
        st = copy_from_device(&best, *argmax_buf_, 0, sizeof(int32_t));
        if (!st) return st;
        return best;
    }

    StatusOr<std::vector<int32_t>> op_argmax_rows(Stream&, const Buffer& x,
                                                  uint32_t rows, uint32_t cols) override {
        std::vector<int32_t> out(rows, 0);
        if (rows == 0 || cols == 0) return out;
        const std::size_t need = static_cast<std::size_t>(rows) * sizeof(int32_t);
        if (Status st = ensure_buf(argmax_buf_, need, MemDomain::HostPinned, 64u); !st) return st;
        struct Push { uint32_t count; } pc{cols};
        Status st = dispatch_compute(pipe_argmax_, {&x, argmax_buf_.get()},
                                     &pc, sizeof(pc), 1, rows, 1, 1u << 1);
        if (!st) return st;
        st = copy_from_device(out.data(), *argmax_buf_, 0, need);
        if (!st) return st;
        return out;
    }

    Status op_fused_gate_up_silu(Stream& s, const Buffer& x,
                                 const Buffer& w_gate, const Buffer& w_up, Buffer& act,
                                 uint32_t M, uint32_t FF, uint32_t H,
                                 DType gate_dt, DType up_dt, bool gelu) override {
        if (M == 0u || FF == 0u || H == 0u) return Status::ok();
        if (!has_fast_sg_gemv_) {
            const std::size_t up_bytes = static_cast<std::size_t>(M) * FF * sizeof(float);
            auto up_buf = allocate(up_bytes, MemDomain::DeviceLocal);
            if (!up_buf) return up_buf.status();
            Status st = op_gemm(s, x, w_gate, act, {.M = M, .N = FF, .K = H, .trans_b = true, .b_dtype = gate_dt});
            if (!st) return st;
            st = op_gemm(s, x, w_up, **up_buf, {.M = M, .N = FF, .K = H, .trans_b = true, .b_dtype = up_dt});
            if (!st) return st;
            st = op_silu_mul(s, act, **up_buf, act, {.count = M * FF, .gelu = gelu});
            if (!st) return st;
            return synchronize();
        }
        if (M != 1u || gate_dt != up_dt) {
            return Status::unimplemented("vulkan op_fused_gate_up_silu: fallback");
        }
        const uint64_t work = 2ull * static_cast<uint64_t>(FF) * H;
        struct Push { uint32_t N, K, use_gelu; } pc{FF, H, gelu ? 1u : 0u};
        const uint32_t gx = (FF + 3u) / 4u;
        if (gate_dt == DType::Q4_K && (H & 255u) == 0u) {
            return dispatch_compute(pipe_gate_up_silu_q4_k_, {&x, &w_gate, &w_up, &act},
                                    &pc, sizeof(pc), gx, 1, 1, 1u << 3, work);
        }
        if (gate_dt == DType::Q8_0 && (H & 63u) == 0u) {
            return dispatch_compute(pipe_gate_up_silu_q8_0_, {&x, &w_gate, &w_up, &act},
                                    &pc, sizeof(pc), gx, 1, 1, 1u << 3, work);
        }
        if (gate_dt == DType::NVFP4 && (H & 63u) == 0u) {
            return dispatch_compute(pipe_gate_up_silu_nvfp4_, {&x, &w_gate, &w_up, &act},
                                    &pc, sizeof(pc), gx, 1, 1, 1u << 3, work);
        }
        return Status::unimplemented("vulkan op_fused_gate_up_silu: dtype fallback");
    }

    Status op_fused_qkv(Stream& s, const Buffer& x,
                        const Buffer& wq, const Buffer& wk, const Buffer& wv,
                        Buffer& q, Buffer& k, Buffer& v,
                        uint32_t M, uint32_t Q_dim, uint32_t KV_dim, uint32_t H,
                        DType q_dt, DType k_dt, DType v_dt) override {
        if (M == 0u || Q_dim == 0u || KV_dim == 0u || H == 0u) return Status::ok();
        if (!has_fast_sg_gemv_) {
            Status st = op_gemm(s, x, wq, q, {.M = M, .N = Q_dim, .K = H, .trans_b = true, .b_dtype = q_dt});
            if (!st) return st;
            st = op_gemm(s, x, wk, k, {.M = M, .N = KV_dim, .K = H, .trans_b = true, .b_dtype = k_dt});
            if (!st) return st;
            return op_gemm(s, x, wv, v, {.M = M, .N = KV_dim, .K = H, .trans_b = true, .b_dtype = v_dt});
        }
        if (M != 1u || (Q_dim & 7u) != 0u || (KV_dim & 7u) != 0u) {
            return Status::unimplemented("vulkan op_fused_qkv: fallback");
        }
        const uint32_t total_n = Q_dim + 2u * KV_dim;
        const uint64_t work = static_cast<uint64_t>(total_n) * H;
        struct Push { uint32_t Q_dim, KV_dim, K; } pc{Q_dim, KV_dim, H};
        const uint32_t gx = (total_n + 7u) / 8u;
        const uint32_t wmask = (1u << 4) | (1u << 5) | (1u << 6);
        if (q_dt == DType::Q4_K && k_dt == DType::Q4_K &&
            (v_dt == DType::Q4_K || v_dt == DType::Q6_K) && (H & 255u) == 0u) {
            const uint32_t vi = (v_dt == DType::Q6_K) ? 1u : 0u;
            return dispatch_compute(pipe_qkv_q4_k_[vi], {&x, &wq, &wk, &wv, &q, &k, &v},
                                    &pc, sizeof(pc), gx, 1, 1, wmask, work);
        }
        if (q_dt == DType::Q8_0 && k_dt == DType::Q8_0 && v_dt == DType::Q8_0 && (H & 63u) == 0u) {
            return dispatch_compute(pipe_qkv_q8_0_, {&x, &wq, &wk, &wv, &q, &k, &v},
                                    &pc, sizeof(pc), gx, 1, 1, wmask, work);
        }
        if (q_dt == DType::NVFP4 && k_dt == DType::NVFP4 && v_dt == DType::NVFP4 && (H & 63u) == 0u) {
            return dispatch_compute(pipe_qkv_nvfp4_, {&x, &wq, &wk, &wv, &q, &k, &v},
                                    &pc, sizeof(pc), gx, 1, 1, wmask, work);
        }
        return Status::unimplemented("vulkan op_fused_qkv: dtype fallback");
    }

    Status op_silu_mul(Stream&, const Buffer& gate, const Buffer& up, Buffer& y,
                       const SiluMulParams& p) override {
        if (p.count == 0) return Status::ok();
        if ((has_wmma_f16_ || (has_fp16_mrow_ && !has_dp4a_q8_)) && pipe_silu_mul_f16_.pipeline != VK_NULL_HANDLE &&
            p.count >= 8192u && (p.count & 3u) == 0u) {
            const std::size_t f16_bytes = static_cast<std::size_t>(p.count) * sizeof(uint16_t);
            if ((!a_f16_buf_ || a_f16_buf_->size_bytes() < f16_bytes) &&
                ensure_buf(a_f16_buf_, f16_bytes).is_ok()) {
                cached_a_f16_src_ = VK_NULL_HANDLE;
                cached_a_f16_elems_ = 0;
            }
            if (a_f16_buf_ && a_f16_buf_->size_bytes() >= f16_bytes) {
                struct Push4 { uint32_t count4; uint32_t use_gelu; } pc{p.count >> 2u, p.gelu ? 1u : 0u};
                const uint32_t gx = (pc.count4 + 255u) / 256u;
                Status st = dispatch_compute(pipe_silu_mul_f16_, {&gate, &up, &y, a_f16_buf_.get()},
                                             &pc, sizeof(pc), gx, 1, 1, (1u << 2) | (1u << 3));
                if (!st) return st;
                const auto* yv = dynamic_cast<const VulkanBuffer*>(&y);
                if (yv) {
                    std::lock_guard<std::mutex> lock(queue_mutex_);
                    cached_a_f16_src_ = yv->vk_buffer();
                    cached_a_f16_elems_ = p.count;
                }
                return Status::ok();
            }
        }
        struct Push { uint32_t count; uint32_t use_gelu; } pc{p.count, p.gelu ? 1u : 0u};
        const uint32_t gx = (p.count + 255u) / 256u;
        return dispatch_compute(pipe_silu_mul_, {&gate, &up, &y}, &pc, sizeof(pc), gx, 1, 1, 1u << 2);
    }

    Status op_rmsnorm(Stream&, const Buffer& x, const Buffer& w, Buffer& y,
                      const RmsNormParams& p) override {
        if (p.rows == 0 || p.cols == 0) return Status::ok();
        struct Push { uint32_t rows; uint32_t cols; float eps; uint32_t add_one; } pc{
            p.rows, p.cols, p.eps, p.add_one ? 1u : 0u};
        return dispatch_compute(pipe_rmsnorm_, {&x, &w, &y}, &pc, sizeof(pc), p.rows, 1, 1, 1u << 2);
    }

    Status op_softmax(Stream&, const Buffer& x, Buffer& y,
                      const SoftmaxParams& p) override {
        if (p.rows == 0 || p.cols == 0) return Status::ok();
        struct Push { uint32_t rows; uint32_t cols; } pc{p.rows, p.cols};
        return dispatch_compute(pipe_softmax_, {&x, &y}, &pc, sizeof(pc), p.rows, 1, 1, 1u << 1);
    }

    Status op_rope(Stream&, const Buffer& x, Buffer& y, const RopeParams& p) override {
        if (p.tokens == 0 || p.n_heads == 0 || p.head_dim == 0) return Status::ok();
        const uint32_t flags = (p.neox_style ? 1u : 0u) | (p.rope_proportional ? 2u : 0u);
        struct Push {
            uint32_t tokens;
            uint32_t n_heads;
            uint32_t head_dim;
            uint32_t pos_offset;
            float theta;
            uint32_t flags;
            uint32_t rope_dim;
        } pc{p.tokens, p.n_heads, p.head_dim, p.pos_offset, p.theta, flags, p.rope_dim};
        const uint32_t total_pairs = p.tokens * p.n_heads * (p.head_dim / 2u);
        const uint32_t gx = (total_pairs + 255u) / 256u;
        return dispatch_compute(pipe_rope_, {&x, &y}, &pc, sizeof(pc), gx, 1, 1, 1u << 1);
    }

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
                   const GemmParams& p) override {
        if (p.dtype != DType::F32) {
            return Status::unimplemented("vulkan op_gemm requires F32 activations");
        }
        if (p.M == 0 || p.N == 0 || p.K == 0) return Status::ok();
        const uint64_t work = static_cast<uint64_t>(p.M) * p.N * p.K;
        const uint32_t dt_code = shader_dtype_code(p.b_dtype);
        if (dt_code == 0xFFFFFFFFu) {
            return Status::unimplemented(std::string("vulkan op_gemm unsupported b_dtype: ") + dtype_name(p.b_dtype));
        }

        // 1. Cached FP16 A16 path:
        //    - M = 2..8 (Q4_K/Q8_0/Q6_K): packed-FP16 Wave32 coalesced multi-row GEMV (~80 GB/s DDR5, 16 waves/SIMD!)
        //    - M = 4..16 (other dtypes) & M = 9..16: RDNA3 WMMA 16x64x64
        //    - M > 16: Software-pipelined double-buffered RDNA3 WMMA 64x128x32
        const bool mrow_dt_ok =
            (p.b_dtype == DType::Q4_K && (p.K & 255u) == 0u) ||
            (p.b_dtype == DType::Q5_K && (p.K & 255u) == 0u) ||
            (p.b_dtype == DType::Q8_0 && (p.K & 63u) == 0u) ||
            (p.b_dtype == DType::Q6_K && (p.K & 255u) == 0u) ||
            (p.b_dtype == DType::NVFP4 && (p.K & 63u) == 0u);
        // Non-WMMA FP16 Wave32 GPUs (e.g. Intel UHD 770 Xe-LP) use tiled SPEC_M=8 mrow for ALL M >= 4 prefill!
        // Hardware DP4A Q8_0 prefill GEMM (M >= 4): zero weight unpack, 2x smaller int8 activation cache,
        // SPEC_M up to 12 (1 weight pass for M=9..12!), and full top-down scheduling on Intel Xe / RDNA / Vega-20.
        const bool dp4a_q8_ok = has_dp4a_q8_ && p.b_dtype == DType::Q8_0 && p.trans_b &&
                                p.ldc == 0u && p.c_col_offset == 0u &&
                                (p.K & 63u) == 0u && p.K >= 256u &&
                                (p.M <= 12u || !has_wmma_f16_);
        const bool dp4a_k_ok  = has_dp4a_q8_ && p.trans_b &&
                                p.ldc == 0u && p.c_col_offset == 0u &&
                                (p.K & 255u) == 0u && p.K >= 256u &&
                                (p.M <= 12u || !has_wmma_f16_) &&
                                (p.b_dtype == DType::Q5_K ||
                                 (p.b_dtype == DType::Q6_K && (p.M >= 4u || p.N >= 32u)) ||
                                 (p.b_dtype == DType::Q4_K && p.M >= 4u));
        if (dp4a_q8_ok || dp4a_k_ok) {
            if (Status qst = ensure_a_q8_1(a, static_cast<std::size_t>(p.M) * p.K); !qst) return qst;
            return dispatch_gemm_dp4a_prequant(b, c, p, dt_code, work);
        }

        const bool mrow_ok = has_fp16_mrow_ && p.trans_b && p.ldc == 0u &&
                             p.c_col_offset == 0u && p.M >= 4u && p.K >= 256u && mrow_dt_ok &&
                             (p.M <= 8u || !has_wmma_f16_);
        const uint32_t wmma_dt = (dt_code <= 9u) ? dt_code : ((dt_code == 17u) ? 10u : ((dt_code == 18u) ? 11u : 0xFFFFFFFFu));
        if (p.c_col_offset == 0u &&
            (mrow_ok || (has_wmma_f16_ && p.trans_b && p.M >= 4u && p.K >= 256u && !(has_fast_sg_gemv_ && (p.N <= 2u || (p.M <= 8u && p.N <= 8u)) && (dt_code <= 2u || dt_code == 7u)))) &&
            (p.K & 31u) == 0u && wmma_dt <= 11u) {
            const bool k_aligned = (dt_code == 5u || dt_code == 6u || dt_code == 9u)
                                       ? ((p.K & 255u) == 0u)
                                       : ((dt_code == 17u) ? ((p.K & 63u) == 0u) : true);
            if (k_aligned) {
                const std::size_t elems = static_cast<std::size_t>(p.M) * p.K;
                const std::size_t f16_bytes = elems * sizeof(uint16_t);
                if (!a_f16_buf_ || a_f16_buf_->size_bytes() < f16_bytes) {
                    if (Status st = ensure_buf(a_f16_buf_, f16_bytes); !st) return st;
                    cached_a_f16_src_ = VK_NULL_HANDLE;
                    cached_a_f16_elems_ = 0;
                }
                const auto* av = dynamic_cast<const VulkanBuffer*>(&a);
                const VkBuffer vk_a = av ? av->vk_buffer() : VK_NULL_HANDLE;
                bool need_conv = true;
                {
                    std::lock_guard<std::mutex> lock(queue_mutex_);
                    if (vk_a != VK_NULL_HANDLE && cached_a_f16_src_ == vk_a && cached_a_f16_elems_ == elems) {
                        need_conv = false;
                    }
                }
                if (need_conv) {
                    struct ConvPush { uint32_t count4; } cpc{static_cast<uint32_t>(elems >> 2u)};
                    const uint32_t cgx = (cpc.count4 + 255u) / 256u;
                    Status cst = dispatch_compute(pipe_f32_to_f16_, {&a, a_f16_buf_.get()},
                                                  &cpc, sizeof(cpc), cgx, 1, 1, 1u << 1);
                    if (!cst) return cst;
                    std::lock_guard<std::mutex> lock(queue_mutex_);
                    cached_a_f16_src_ = vk_a;
                    cached_a_f16_elems_ = elems;
                }
                struct Push {
                    uint32_t M, N, K, b_dtype;
                    float alpha, beta;
                } pc{p.M, p.N, p.K, dt_code, p.alpha, p.beta};
                if (mrow_ok) {
                    const uint32_t gx8 = (p.N + 7u) / 8u;
                    const uint32_t mi  = (p.M <= 8u) ? (p.M - 4u) : 4u;
                    const uint32_t gy  = (p.M <= 8u) ? 1u : ((p.M + 7u) / 8u);
                    const PipelineBundle& mpipe =
                        (p.b_dtype == DType::Q4_K) ? pipe_gemm_quant_q4_k_mrow_[mi] :
                        (p.b_dtype == DType::Q5_K) ? pipe_gemm_quant_q5_k_mrow_[mi] :
                        (p.b_dtype == DType::Q8_0) ? pipe_gemm_quant_q8_0_mrow_[mi] :
                        (p.b_dtype == DType::NVFP4) ? pipe_gemm_quant_nvfp4_mrow_[mi] :
                        pipe_gemm_quant_q6_k_mrow_[mi];
                    return dispatch_compute(mpipe, {a_f16_buf_.get(), &b, &c},
                                            &pc, sizeof(pc), gx8, gy, 1, 1u << 2, work);
                }
                struct WmmaPush {
                    uint32_t M, N, K, b_dtype;
                    float alpha, beta;
                    uint32_t ldc;
                } wpc{p.M, p.N, p.K, wmma_dt, p.alpha, p.beta, p.ldc};
                if (p.M <= 16u && (p.K & 63u) == 0u) {
                    const uint32_t gx16 = (p.N + 63u) / 64u;
                    return dispatch_compute(pipe_gemm_quant_wmma_m16_[wmma_dt], {a_f16_buf_.get(), &b, &c},
                                            &wpc, sizeof(wpc), gx16, 1, 1, 1u << 2, work);
                }
                const uint32_t gx = (p.N + 127u) / 128u;
                const uint32_t gy = (p.M + 63u) / 64u;
                return dispatch_compute(pipe_gemm_quant_wmma_[wmma_dt], {a_f16_buf_.get(), &b, &c},
                                        &wpc, sizeof(wpc), gx, gy, 1, 1u << 2, work);
            }
        }

        const bool has_strided_c = (p.ldc != 0u && p.ldc != p.N) || (p.c_col_offset != 0u);
        const bool is_dense_dt = (p.b_dtype == DType::F32 || p.b_dtype == DType::F16 ||
                                  p.b_dtype == DType::BF16 || p.b_dtype == DType::FP8_E4M3);
        // Multi-row subgroup dense GEMV (SPEC_M=1/4/8): avoids severe EU underutilization when
        // the 64x64 tiled GEMM would launch < 16 workgroups (e.g. moe_router N=256 -> 4 WGs, gdn ba N=64 -> 1 WG).
        const uint32_t tiled_wgs = ((p.N + 63u) / 64u) * ((p.M + 63u) / 64u);
        const bool dense_sg_prefill_ok = has_fast_sg_gemv_ && p.trans_b && !has_strided_c &&
            is_dense_dt && (p.K & 3u) == 0u &&
            (p.M <= 8u || p.N <= 2u || (p.M <= 128u && tiled_wgs < 16u && (p.b_dtype == DType::F32 || !has_wmma_f16_)));
        if (dense_sg_prefill_ok) {
            struct Push {
                uint32_t M, N, K, b_dtype;
                float alpha, beta;
            } pc{p.M, p.N, p.K, dt_code, p.alpha, p.beta};
            const uint32_t gd = (p.b_dtype == DType::F32) ? 0u :
                                (p.b_dtype == DType::F16) ? 1u :
                                (p.b_dtype == DType::BF16) ? 2u : 3u;
            const uint32_t wg_y = moe_quant_wg_y();
            const bool small_n_mpar = (p.N <= 2u && p.M > 1u);
            const uint32_t rows_wg = wg_y * 2u;
            const uint32_t gx = small_n_mpar ? 1u : (p.N + rows_wg - 1u) / rows_wg;
            const uint32_t mi = (small_n_mpar || p.M < 4u) ? 0u : ((p.M == 4u) ? 1u : 2u);
            const uint32_t gy = small_n_mpar ? ((p.M + wg_y - 1u) / wg_y)
                              : ((mi == 0u) ? p.M : ((mi == 1u) ? 1u : ((p.M + 7u) / 8u)));
            return dispatch_compute(pipe_gemm_dense_gemv_[gd][mi], {&a, &b, &c},
                                    &pc, sizeof(pc), gx, gy, 1, 1u << 2, work);
        }
        const bool tiled_f32_ok = (p.b_dtype == DType::F32) && (!p.trans_b || p.M >= 4u);
        const bool tiled_dense_ok = p.trans_b && (p.M >= 8u) &&
            (p.b_dtype == DType::F16 || p.b_dtype == DType::BF16 || p.b_dtype == DType::FP8_E4M3);
        if (!has_strided_c && (tiled_f32_ok || tiled_dense_ok)) {
            struct Push {
                uint32_t M;
                uint32_t N;
                uint32_t K;
                uint32_t trans_b;
                float alpha;
                float beta;
            } pc{p.M, p.N, p.K, p.trans_b ? 1u : 0u, p.alpha, p.beta};
            const uint32_t gd = (p.b_dtype == DType::F32) ? 0u :
                                (p.b_dtype == DType::F16) ? 1u :
                                (p.b_dtype == DType::BF16) ? 2u : 3u;
            const uint32_t gx = (p.N + 63u) / 64u;
            const uint32_t gy = (p.M + 63u) / 64u;
            return dispatch_compute(pipe_gemm_[gd], {&a, &b, &c}, &pc, sizeof(pc), gx, gy, 1, 1u << 2, work);
        }
        if (p.b_dtype == DType::F32 && !p.trans_b) {
            return Status::unimplemented("vulkan op_gemm strided output requires trans_b=true");
        }
        if (!p.trans_b) {
            return Status::invalid_argument("vulkan quantized op_gemm requires trans_b=true");
        }

        struct Push {
            uint32_t M;
            uint32_t N;
            uint32_t K;
            uint32_t b_dtype;
            float alpha;
            float beta;
        } pc{p.M, p.N, p.K, dt_code, p.alpha, p.beta};

        // 2. Specialized zero-divergence subgroup decode GEMV kernels (SIMD8/16/32/64, 2 cols/subgroup, 8 cols/WG).
        if (has_fast_sg_gemv_ && p.M <= 8u && !has_strided_c) {
            const PipelineBundle* decode_pipe = nullptr;
            bool needs_iq_lut = false;
            switch (p.b_dtype) {
                case DType::Q8_0:
                    if ((p.K & 63u) == 0u) decode_pipe = ((p.K >> 6u) < gemv_sg_) ? &pipe_gemm_quant_q8_0_shortk_ : &pipe_gemm_quant_q8_0_;
                    break;
                case DType::Q4_K:    if ((p.K & 255u) == 0u) decode_pipe = &pipe_gemm_quant_q4_k_; break;
                case DType::Q5_K:    if ((p.K & 255u) == 0u) decode_pipe = &pipe_gemm_quant_q5_k_; break;
                case DType::Q6_K:    if ((p.K & 255u) == 0u) decode_pipe = &pipe_gemm_quant_q6_k_; break;
                case DType::NVFP4:   if ((p.K & 63u)  == 0u) decode_pipe = &pipe_gemm_quant_nvfp4_; break;
                case DType::IQ3_XXS: if ((p.K & 255u) == 0u) { decode_pipe = &pipe_gemm_quant_iq3_xxs_; needs_iq_lut = true; } break;
                case DType::IQ4_XS:  if ((p.K & 255u) == 0u) decode_pipe = &pipe_gemm_quant_iq4_xs_; break;
                default: break;
            }
            if (decode_pipe) {
                const uint32_t gx = (p.N + 7u) / 8u;
                if (needs_iq_lut) {
                    return dispatch_compute(*decode_pipe, {&a, &b, &c, iq_lut_buf_.get()},
                                            &pc, sizeof(pc), gx, p.M, 1, 1u << 2, work);
                }
                return dispatch_compute(*decode_pipe, {&a, &b, &c},
                                        &pc, sizeof(pc), gx, p.M, 1, 1u << 2, work);
            }
        }

        struct QuantPush {
            uint32_t M;
            uint32_t N;
            uint32_t K;
            uint32_t b_dtype;
            float alpha;
            float beta;
            uint32_t ldc;
            uint32_t c_col_offset;
        } qpc{p.M, p.N, p.K, dt_code, p.alpha, p.beta, p.ldc, p.c_col_offset};
        const uint32_t gx = (p.N + 3u) / 4u;
        const uint32_t gy = (p.M + 3u) / 4u;
        return dispatch_compute(pipe_gemm_quant_, {&a, &b, &c, iq_lut_buf_.get()}, &qpc, sizeof(qpc), gx, gy, 1, 1u << 2, work);
    }

    Status op_embedding(Stream&, const Buffer& table, const Buffer& token_ids,
                        Buffer& out, const EmbeddingParams& p) override {
        if (p.tokens == 0 || p.hidden_dim == 0) return Status::ok();
        const uint32_t dt_code = shader_dtype_code(p.weight_dtype);
        if (dt_code == 0xFFFFFFFFu) {
            return Status::unimplemented(std::string("vulkan op_embedding unsupported dtype: ") + dtype_name(p.weight_dtype));
        }
        struct Push {
            uint32_t tokens;
            uint32_t hidden_dim;
            uint32_t vocab_size;
            uint32_t weight_dtype;
            float scale;
        } pc{p.tokens, p.hidden_dim, p.vocab_size, dt_code, p.scale};
        const uint32_t total = p.tokens * p.hidden_dim;
        const uint32_t gx = (total + 255u) / 256u;
        return dispatch_compute(pipe_embedding_, {&table, &token_ids, &out, iq_lut_buf_.get()}, &pc, sizeof(pc), gx, 1, 1, 1u << 2);
    }

    Status op_scale_add(Stream&, const Buffer& x, Buffer& y,
                        const ScaleAddParams& p) override {
        if (p.count == 0) return Status::ok();
        struct Push { uint32_t count; uint32_t cols; float scale; uint32_t mode; } pc{p.count, 0u, p.scale, 0u};
        const uint32_t gx = (p.count + 255u) / 256u;
        return dispatch_compute(pipe_scale_bias_add_, {&x, &y}, &pc, sizeof(pc), gx, 1, 1, 1u << 1);
    }

    Status op_bias_add(Stream&, const Buffer& bias, Buffer& y,
                       const BiasAddParams& p) override {
        const uint32_t total = p.rows * p.cols;
        if (total == 0) return Status::ok();
        struct Push { uint32_t count; uint32_t cols; float scale; uint32_t mode; } pc{total, p.cols, 1.0f, 1u};
        const uint32_t gx = (total + 255u) / 256u;
        return dispatch_compute(pipe_scale_bias_add_, {&bias, &y}, &pc, sizeof(pc), gx, 1, 1, 1u << 1);
    }

    Status op_qk_norm_rope(Stream&, Buffer& q, Buffer& k,
                           const Buffer* q_norm_w, const Buffer* k_norm_w,
                           const QkNormRopeParams& p) override {
        if (p.tokens == 0 || p.head_dim == 0 || (p.n_q_heads + p.n_kv_heads) == 0) return Status::ok();
        if (p.head_dim > 512) {
            return Status::invalid_argument("vulkan op_qk_norm_rope supports head_dim <= 512");
        }
        uint32_t flags = (p.neox_style ? 1u : 0u) | (p.add_one ? 2u : 0u) |
                         (q_norm_w ? 4u : 0u) | (k_norm_w ? 8u : 0u) |
                         (p.weightless_qk_norm ? 16u : 0u) | (p.skip_rope ? 32u : 0u) |
                         (p.rope_proportional ? 128u : 0u);
        struct Push {
            uint32_t tokens;
            uint32_t n_q_heads;
            uint32_t n_kv_heads;
            uint32_t head_dim;
            uint32_t pos_offset;
            float theta;
            float eps;
            uint32_t flags;
            uint32_t rope_dim;
        } pc{p.tokens, p.n_q_heads, p.n_kv_heads, p.head_dim, p.pos_offset, p.theta, p.eps, flags, p.rope_dim};
        const Buffer* qw_bind = q_norm_w ? q_norm_w : &q;
        const Buffer* kw_bind = k_norm_w ? k_norm_w : &k;
        return dispatch_compute(pipe_qk_norm_rope_, {&q, &k, qw_bind, kw_bind}, &pc, sizeof(pc),
                                p.tokens, p.n_q_heads + p.n_kv_heads, 1, (1u << 0) | (1u << 1));
    }

    Status op_qk_norm_rope_kv_store(Stream&, Buffer& q,
                                    const Buffer& k_src, const Buffer& v_src,
                                    const Buffer* q_norm_w, const Buffer* k_norm_w,
                                    Buffer& k_dst, Buffer& v_dst,
                                    const QkNormRopeParams& p, KVDType kv_dtype) override {
        const uint32_t kv_dt = static_cast<uint32_t>(kv_dtype);
        if (pipe_qk_norm_rope_kv_store_.pipeline == VK_NULL_HANDLE ||
            kv_dt == 3u || kv_dt == 4u || p.head_dim > 512u) {
            return Status::unimplemented("vulkan op_qk_norm_rope_kv_store: fallback");
        }
        if (p.tokens == 0u || p.head_dim == 0u || (p.n_q_heads + p.n_kv_heads) == 0u) return Status::ok();
        const uint32_t flags = (p.neox_style ? 1u : 0u) | (p.add_one ? 2u : 0u) |
                               (q_norm_w ? 4u : 0u) | (k_norm_w ? 8u : 0u) |
                               (p.weightless_qk_norm ? 16u : 0u) | (p.skip_rope ? 32u : 0u) |
                               (p.v_norm ? 64u : 0u) | (p.rope_proportional ? 128u : 0u);
        struct Push {
            uint32_t tokens, n_q_heads, n_kv_heads, head_dim, pos_offset;
            float theta, eps;
            uint32_t flags, rope_dim, kv_dtype;
        } pc{p.tokens, p.n_q_heads, p.n_kv_heads, p.head_dim, p.pos_offset,
             p.theta, p.eps, flags, p.rope_dim, kv_dt};
        const Buffer* qw_bind = q_norm_w ? q_norm_w : &q;
        const Buffer* kw_bind = k_norm_w ? k_norm_w : &k_src;
        return dispatch_compute(pipe_qk_norm_rope_kv_store_,
                                {&q, &k_src, &v_src, qw_bind, kw_bind, &k_dst, &v_dst},
                                &pc, sizeof(pc), p.tokens, p.n_q_heads + 2u * p.n_kv_heads, 1,
                                (1u << 0) | (1u << 5) | (1u << 6));
    }

    Status op_kv_store(Stream&, const Buffer& k_src, const Buffer& v_src,
                       Buffer& k_dst, Buffer& v_dst, const KvStoreParams& p) override {
        if (p.seq_q == 0 || p.n_kv_heads == 0 || p.head_dim == 0) return Status::ok();
        if (p.head_dim > 512) {
            return Status::invalid_argument("vulkan op_kv_store supports head_dim <= 512");
        }
        struct Push {
            uint32_t seq_q;
            uint32_t n_kv_heads;
            uint32_t head_dim;
            uint32_t dst_pos_offset;
            uint32_t kv_dtype;
        } pc{p.seq_q, p.n_kv_heads, p.head_dim, p.dst_pos_offset, static_cast<uint32_t>(p.kv_dtype)};
        return dispatch_compute(pipe_kv_store_, {&k_src, &v_src, &k_dst, &v_dst},
                                &pc, sizeof(pc), p.seq_q * p.n_kv_heads, 2, 1, (1u << 2) | (1u << 3));
    }

    Status op_attention(Stream&, const Buffer& q, const Buffer& k, const Buffer& v,
                        Buffer& out, const AttentionParams& p) override {
        if (p.seq_q == 0 || p.seq_kv == 0 || p.n_heads == 0 || p.n_kv_heads == 0 || p.head_dim == 0) {
            return Status::ok();
        }
        if (p.head_dim > 512) {
            return Status::invalid_argument("vulkan op_attention supports head_dim <= 512");
        }
        const float scale = (p.scale > 0.0f) ? p.scale : (1.0f / std::sqrt(static_cast<float>(p.head_dim)));
        const uint32_t kv_dt = static_cast<uint32_t>(p.kv_dtype);

        // Split-K FlashDecoding fast path for long-context decode (seq_q == 1 && span >= 256).
        if (p.seq_q == 1) {
            const uint32_t max_kv = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + 1u) : p.seq_kv;
            const uint32_t min_kv = (p.sliding_window > 0u && max_kv > p.sliding_window)
                                        ? (max_kv - p.sliding_window) : 0u;
            const uint32_t span = (max_kv > min_kv) ? (max_kv - min_kv) : 0u;
            if (span >= 64u) {
                const uint32_t num_splits = std::min<uint32_t>(16u, (span + 31u) / 32u);
                const std::size_t po_bytes = static_cast<std::size_t>(p.n_heads) * num_splits * p.head_dim * sizeof(float);
                const std::size_t ml_bytes = static_cast<std::size_t>(p.n_heads) * num_splits * 2u * sizeof(float);
                if (Status st = ensure_buf(attn_po_buf_, po_bytes); !st) return st;
                if (Status st = ensure_buf(attn_ml_buf_, ml_bytes); !st) return st;

                struct SplitPush {
                    uint32_t min_kv, max_kv, n_heads, n_kv_heads, head_dim, num_splits;
                    float scale, logit_softcap;
                    uint32_t kv_dtype;
                } spc{min_kv, max_kv, p.n_heads, p.n_kv_heads, p.head_dim, num_splits, scale, p.logit_softcap, kv_dt};
                const uint32_t gqa_ratio = (p.n_kv_heads > 0u && (p.n_heads % p.n_kv_heads) == 0u)
                                               ? (p.n_heads / p.n_kv_heads) : 1u;
                Status st;
                const PipelineBundle* gqa_pipe = nullptr;
                uint32_t gqa_sub = 1u;
                if (has_splitk_gqa_ && kv_dt != 3u && kv_dt != 4u && gqa_ratio >= 2u) {
                    if (p.head_dim <= 128u) {
                        if ((gqa_ratio % 8u) == 0u)      { gqa_pipe = &pipe_attention_splitk_gqa_[2]; gqa_sub = 8u; }
                        else if ((gqa_ratio % 4u) == 0u) { gqa_pipe = &pipe_attention_splitk_gqa_[1]; gqa_sub = 4u; }
                        else if ((gqa_ratio % 2u) == 0u) { gqa_pipe = &pipe_attention_splitk_gqa_[0]; gqa_sub = 2u; }
                    } else if (p.head_dim <= 256u && has_splitk_gqa_256_ && (gqa_ratio % 2u) == 0u) {
                        gqa_pipe = &pipe_attention_splitk_gqa_256_g2_; gqa_sub = 2u;
                    } else if (p.head_dim <= 512u && has_splitk_gqa_512_) {
                        if ((gqa_ratio % 4u) == 0u)      { gqa_pipe = &pipe_attention_splitk_gqa_512_g4_; gqa_sub = 4u; }
                        else if ((gqa_ratio % 2u) == 0u) { gqa_pipe = &pipe_attention_splitk_gqa_512_g2_; gqa_sub = 2u; }
                    }
                }
                if (gqa_pipe) {
                    st = dispatch_compute(*gqa_pipe, {&q, &k, &v, attn_po_buf_.get(), attn_ml_buf_.get()},
                                          &spc, sizeof(spc), p.n_heads / gqa_sub, num_splits, 1, (1u << 3) | (1u << 4));
                } else {
                    const auto& sp_pipe = (p.head_dim <= 256u) ? pipe_attention_splitk_ : pipe_attention_splitk_512_;
                    st = dispatch_compute(sp_pipe, {&q, &k, &v, attn_po_buf_.get(), attn_ml_buf_.get()},
                                          &spc, sizeof(spc), p.n_heads, num_splits, 1, (1u << 3) | (1u << 4));
                }
                if (!st) return st;

                struct ReducePush {
                    uint32_t n_heads, head_dim, num_splits, kv_dtype;
                } rpc{p.n_heads, p.head_dim, num_splits, kv_dt};
                return dispatch_compute(pipe_attention_reduce_, {attn_po_buf_.get(), attn_ml_buf_.get(), &out},
                                        &rpc, sizeof(rpc), p.n_heads, 1, 1, 1u << 2);
            }
        }

        struct Push {
            uint32_t seq_q;
            uint32_t seq_kv;
            uint32_t n_heads;
            uint32_t n_kv_heads;
            uint32_t head_dim;
            uint32_t pos_offset;
            float scale;
            uint32_t causal;
            uint32_t sliding_window;
            float logit_softcap;
            uint32_t kv_dtype;
        } pc{p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads, p.head_dim, p.pos_offset, scale,
             p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt};
        // Hardware RDNA3 WMMA FlashAttention-2 prefill (Br=64 x Bc=32) for F32/F16/I8 KV!
        if (has_attn_wmma_512_ && p.seq_q >= 4u && p.head_dim == 512u &&
            (kv_dt <= 2u || kv_dt == 5u)) {
            const uint32_t gx = (p.seq_q + 15u) / 16u;
            return dispatch_compute(pipe_attention_prefill_wmma_512_, {&q, &k, &v, &out},
                                    &pc, sizeof(pc), gx, p.n_heads, 1, 1u << 3);
        }
        if (has_attn_wmma_ && p.seq_q >= 16u &&
            (p.head_dim == 64u || p.head_dim == 128u || (p.head_dim == 256u && has_attn_wmma_256_)) &&
            (kv_dt <= 2u || kv_dt == 5u) && p.logit_softcap == 0.0f) {
            const uint32_t gx = (p.seq_q + 63u) / 64u;
            const uint32_t pi = (p.head_dim == 64u) ? 0u : ((p.head_dim == 128u) ? 1u : 2u);
            return dispatch_compute(pipe_attention_prefill_wmma_[pi], {&q, &k, &v, &out},
                                    &pc, sizeof(pc), gx, p.n_heads, 1, 1u << 3);
        }
        // FlashAttention-2 tiled prefill (Br=8xBc=4 F32 fast path / Br=4xBc=4 general) for multi-token prefill.
        if (has_attn_prefill_ && p.seq_q >= 8u && p.head_dim <= 256u) {
            if (kv_dt == 0u && pipe_attention_prefill_f32_.pipeline != VK_NULL_HANDLE) {
                const uint32_t gx = (p.seq_q + attn_prefill_f32_br_ - 1u) / attn_prefill_f32_br_;
                return dispatch_compute(pipe_attention_prefill_f32_, {&q, &k, &v, &out}, &pc, sizeof(pc), gx, p.n_heads, 1, 1u << 3);
            }
            const uint32_t gx = (p.seq_q + 3u) / 4u;
            return dispatch_compute(pipe_attention_prefill_, {&q, &k, &v, &out}, &pc, sizeof(pc), gx, p.n_heads, 1, 1u << 3);
        }
        const uint32_t gx = p.seq_q * p.n_heads;
        return dispatch_compute(p.head_dim <= 256u ? pipe_attention_ : pipe_attention_512_, {&q, &k, &v, &out}, &pc, sizeof(pc), gx, 1, 1, 1u << 3);
    }

    Status op_hc_enter(Stream&, const Buffer& x, Buffer& h, const HcParams& p) override {
        if (p.tokens == 0u || p.hidden_dim == 0u || p.hc_count == 0u) return Status::ok();
        struct Push { uint32_t mode, p0, p1, p2, p3, flags; float eps; } pc{0u, p.tokens, p.hidden_dim, p.hc_count, 0u, 0u, 0.0f};
        const uint32_t total = p.tokens * p.hc_count * p.hidden_dim;
        return dispatch_compute(pipe_hc_ops_, {&x, &x, &h, &h, &x}, &pc, sizeof(pc), (total + 255u) / 256u, 1u, 1u, 1u << 2);
    }

    Status op_hc_norm(Stream&, const Buffer& h, const Buffer& w, Buffer& n_out, const HcParams& p) override {
        if (p.tokens == 0u || p.hidden_dim == 0u || p.hc_count == 0u) return Status::ok();
        struct Push { uint32_t mode, p0, p1, p2, p3, flags; float eps; } pc{1u, p.tokens, p.hidden_dim, p.hc_count, p.add_one ? 1u : 0u, 0u, p.eps};
        return dispatch_compute(pipe_hc_ops_, {&h, &w, &n_out, &n_out, &h}, &pc, sizeof(pc), p.tokens * p.hc_count, 1u, 1u, 1u << 2);
    }

    Status op_hc_split_gate(Stream&, const Buffer& lo_inj, Buffer& lo, Buffer* inj, const HcParams& p) override {
        if (p.tokens == 0u || p.hc_count == 0u) return Status::ok();
        const uint32_t in_stride = inj ? (p.low_rank + p.hc_count) : p.low_rank;
        if (in_stride == 0u) return Status::ok();
        struct Push { uint32_t mode, p0, p1, p2, p3, flags; float eps; } pc{2u, p.tokens, p.hidden_dim, p.hc_count, p.low_rank, inj ? 1u : 0u, 0.0f};
        const uint32_t total = p.tokens * in_stride;
        const uint32_t wmask = inj ? ((1u << 2) | (1u << 3)) : (1u << 2);
        return dispatch_compute(pipe_hc_ops_, {&lo_inj, &lo_inj, &lo, inj ? inj : &lo, &lo_inj}, &pc, sizeof(pc), (total + 255u) / 256u, 1u, 1u, wmask);
    }

    Status op_hc_mix(Stream&, const Buffer& n_in, const Buffer& gate, Buffer& x_out, const HcParams& p) override {
        if (p.tokens == 0u || p.hidden_dim == 0u || p.hc_count == 0u) return Status::ok();
        struct Push { uint32_t mode, p0, p1, p2, p3, flags; float eps; } pc{3u, p.tokens, p.hidden_dim, p.hc_count, 0u, 0u, 0.0f};
        const uint32_t total = p.tokens * p.hidden_dim;
        return dispatch_compute(pipe_hc_ops_, {&n_in, &gate, &x_out, &x_out, &n_in}, &pc, sizeof(pc), (total + 255u) / 256u, 1u, 1u, 1u << 2);
    }

    Status op_hc_write(Stream&, const Buffer& y, const Buffer& inj, Buffer& h, const HcParams& p) override {
        if (p.tokens == 0u || p.hidden_dim == 0u || p.hc_count == 0u) return Status::ok();
        struct Push { uint32_t mode, p0, p1, p2, p3, flags; float eps; } pc{4u, p.tokens, p.hidden_dim, p.hc_count, 0u, 0u, 0.0f};
        const uint32_t total = p.tokens * p.hc_count * p.hidden_dim;
        return dispatch_compute(pipe_hc_ops_, {&y, &inj, &h, &h, &y}, &pc, sizeof(pc), (total + 255u) / 256u, 1u, 1u, 1u << 2);
    }

    Status op_hc_read_fused(Stream& s, Buffer& h,
                            const Buffer* prev_y, const Buffer* prev_inj,
                            const Buffer& w_norm, const Buffer& w_down_inj, const Buffer& w_up,
                            Buffer& x_out, Buffer& inj_out, const HcParams& p) override {
        if (p.tokens == 0u || p.hidden_dim == 0u || p.hc_count == 0u) return Status::ok();
        const uint32_t HN = p.hc_count * p.hidden_dim;
        const bool dp4a_hc_ready = has_dp4a_q8_ && pipe_hc_down_inj_split_q8_0_dp4a_.pipeline != VK_NULL_HANDLE;
        const bool dp4a_prefill_ok = dp4a_hc_ready && p.tokens >= 4u && p.low_rank <= 512u &&
                                     HN >= 256u && (!has_wmma_f16_ || p.tokens <= 12u);
        const uint32_t max_fused_m = has_fp16_mrow_ ? 3u : 8u;
        if (!has_fast_sg_gemv_ || (!dp4a_prefill_ok && p.tokens > max_fused_m) ||
            p.down_inj_dtype != DType::Q8_0 || p.up_dtype != DType::Q8_0 ||
            (HN & 63u) != 0u || (p.low_rank & 63u) != 0u || p.low_rank == 0u) {
            return Status::unimplemented("vulkan op_hc_read_fused unsupported shape/dtype");
        }
        const std::size_t n_b  = static_cast<std::size_t>(p.tokens) * HN * sizeof(float);
        const std::size_t lo_b = static_cast<std::size_t>(p.tokens) * p.low_rank * sizeof(float);
        if (Status st = ensure_buf(hc_n_, n_b); !st) return st;
        if (Status st = ensure_buf(hc_lo_, lo_b); !st) return st;

        const bool has_prev = (prev_y != nullptr && prev_inj != nullptr);
        const bool dp4a_decode_ok = !dp4a_prefill_ok && dp4a_hc_ready && p.low_rank <= 2048u;
        const bool fused_norm_q8 = (dp4a_prefill_ok || dp4a_decode_ok) &&
                                   pipe_hc_norm_q8_.pipeline != VK_NULL_HANDLE &&
                                   (p.hidden_dim & 31u) == 0u;
        Status st = Status::ok();
        if (fused_norm_q8) {
            const std::size_t elems = static_cast<std::size_t>(p.tokens) * HN;
            const std::size_t slabs = elems >> 5u;
            if (!(st = ensure_buf(a_q8_buf_, elems))) return st;
            if (!(st = ensure_buf(a_q8_d_buf_, slabs * 2u * sizeof(float)))) return st;
            {
                std::lock_guard<std::mutex> lock(queue_mutex_);
                cached_a_q8_src_ = VK_NULL_HANDLE;
                cached_a_q8_elems_ = 0;
            }
            struct HcNormQ8Push { uint32_t tokens, H, hc, add_one, has_prev; float eps; } npc{
                p.tokens, p.hidden_dim, p.hc_count, p.add_one ? 1u : 0u, has_prev ? 1u : 0u, p.eps
            };
            const uint32_t wmask0 = (has_prev ? (1u << 2) : 0u) | (1u << 3) | (1u << 5) | (1u << 6);
            st = dispatch_compute(pipe_hc_norm_q8_,
                                  {has_prev ? prev_y : &w_norm, &w_norm, &h, hc_n_.get(),
                                   has_prev ? prev_inj : &w_norm, a_q8_buf_.get(), a_q8_d_buf_.get()},
                                  &npc, sizeof(npc), p.tokens * p.hc_count, 1u, 1u, wmask0);
            if (!st) return st;
        } else {
            struct HcOpsPush { uint32_t mode, p0, p1, p2, p3, flags; float eps; } opc{
                7u, p.tokens, p.hidden_dim, p.hc_count, p.add_one ? 1u : 0u, has_prev ? 1u : 0u, p.eps
            };
            const uint32_t wmask0 = has_prev ? ((1u << 2) | (1u << 3)) : (1u << 3);
            st = dispatch_compute(pipe_hc_ops_,
                                  {has_prev ? prev_y : &w_norm, &w_norm, &h, hc_n_.get(), has_prev ? prev_inj : &w_norm},
                                  &opc, sizeof(opc), p.tokens * p.hc_count, 1u, 1u, wmask0);
            if (!st) return st;
        }

        struct HcFusedPush { uint32_t M, H, hc, lr; } fpc{ p.tokens, p.hidden_dim, p.hc_count, p.low_rank };
        const uint32_t n_down = p.low_rank + p.hc_count;
        if (dp4a_prefill_ok) {
            // Prefill (M >= 4): reuse SPEC_M=16 DP4A Q8_0 GEMM for W_down_inj (skipping f32_to_q8_1 when fused_norm_q8),
            // then fused paired-c multi-row DP4A up_mix (SPEC_M=4/8) with SLM Lo quant.
            const std::size_t li_b = static_cast<std::size_t>(p.tokens) * n_down * sizeof(float);
            if (!(st = ensure_buf(hc_lo_inj_, li_b))) return st;
            const GemmParams gp{.M = p.tokens, .N = n_down, .K = HN, .trans_b = true, .b_dtype = DType::Q8_0};
            if (fused_norm_q8) {
                const uint64_t work = static_cast<uint64_t>(gp.M) * gp.N * gp.K;
                if (!(st = dispatch_gemm_dp4a_prequant(w_down_inj, *hc_lo_inj_, gp, 3u, work))) return st;
            } else {
                if (!(st = op_gemm(s, *hc_n_, w_down_inj, *hc_lo_inj_, gp))) return st;
            }
            if (!(st = op_hc_split_gate(s, *hc_lo_inj_, *hc_lo_, &inj_out, p))) return st;
            const uint32_t wg_y = moe_quant_wg_y();
            const uint32_t mi = (p.tokens > 4u && p.low_rank <= 256u) ? 2u : 1u;
            const uint32_t spec_m = (mi == 2u) ? 8u : 4u;
            return dispatch_compute(pipe_hc_up_mix_q8_0_dp4a_[mi],
                                    {hc_lo_.get(), hc_lo_.get(), &w_up, hc_n_.get(), &x_out},
                                    &fpc, sizeof(fpc), (p.tokens + spec_m - 1u) / spec_m,
                                    (p.hidden_dim + wg_y - 1u) / wg_y, 1u, 1u << 4);
        }
        if (dp4a_decode_ok) {
            if (!fused_norm_q8) {
                if (Status qst = ensure_a_q8_1(*hc_n_, static_cast<std::size_t>(p.tokens) * HN); !qst) return qst;
            }
            const uint32_t wg_y = moe_quant_wg_y();
            const uint32_t rows_wg = wg_y * 2u;
            st = dispatch_compute(pipe_hc_down_inj_split_q8_0_dp4a_,
                                  {a_q8_buf_.get(), a_q8_d_buf_.get(), &w_down_inj, hc_lo_.get(), &inj_out},
                                  &fpc, sizeof(fpc), (n_down + rows_wg - 1u) / rows_wg, p.tokens, 1u, (1u << 3) | (1u << 4));
            if (!st) return st;
            return dispatch_compute(pipe_hc_up_mix_q8_0_dp4a_[0],
                                    {hc_lo_.get(), hc_lo_.get(), &w_up, hc_n_.get(), &x_out},
                                    &fpc, sizeof(fpc), p.tokens, (p.hidden_dim + wg_y - 1u) / wg_y, 1u, 1u << 4);
        }
        st = dispatch_compute(pipe_hc_down_inj_split_q8_0_,
                              {hc_n_.get(), &w_down_inj, hc_lo_.get(), &inj_out},
                              &fpc, sizeof(fpc), (n_down + 7u) / 8u, p.tokens, 1u, (1u << 2) | (1u << 3));
        if (!st) return st;

        return dispatch_compute(pipe_hc_up_mix_q8_0_,
                                {hc_lo_.get(), &w_up, hc_n_.get(), &x_out},
                                &fpc, sizeof(fpc), (p.hidden_dim + 3u) / 4u, p.tokens, 1u, 1u << 3);
    }

    Status op_gdn_step(Stream&,
                       const Buffer& qkvz, const Buffer* z_sep,
                       const Buffer& ba, const Buffer* alpha_sep,
                       const Buffer& conv_w, const Buffer* a_log,
                       const Buffer* dt_bias, const Buffer* norm_w,
                       Buffer& conv_state, Buffer& ssm_state,
                       Buffer& out, const GdnGpuParams& p,
                       Buffer* snap_conv = nullptr, Buffer* snap_ssm = nullptr) override {
        if (!has_gdn_ || p.seq_len == 0u || p.conv_dim == 0u || p.n_v_heads == 0u ||
            p.head_k_dim == 0u || p.head_v_dim == 0u || p.head_k_dim > 256u ||
            p.head_v_dim > 256u || p.conv_kernel == 0u || p.conv_kernel > 4u) {
            return Status::unimplemented("vulkan op_gdn_step unsupported shape");
        }
        const std::size_t conv_out_bytes = static_cast<std::size_t>(p.seq_len) * p.conv_dim * sizeof(float);
        if (Status st = ensure_buf(gdn_conv_out_, conv_out_bytes); !st) return st;

        const uint32_t R = (p.householder_count > 0u) ? p.householder_count : 1u;
        const uint32_t hist_len = (p.conv_kernel > 1u) ? (p.conv_kernel - 1u) : 1u;
        uint32_t flags = 0u;
        if (z_sep)              flags |= (1u << 0u);
        if (alpha_sep)          flags |= (1u << 1u);
        if (a_log)              flags |= (1u << 2u);
        if (dt_bias)            flags |= (1u << 3u);
        if (norm_w)             flags |= (1u << 4u);
        if (p.a_is_neg_exp)     flags |= (1u << 5u);
        if (p.sigmoid_gate)     flags |= (1u << 6u);
        if (p.tiled_v_heads)    flags |= (1u << 7u);
        if (p.gate_before_norm) flags |= (1u << 8u);
        if (snap_conv)          flags |= (1u << 9u);
        if (snap_ssm)           flags |= (1u << 10u);
        if (p.ba_stride > 0u)   flags |= (1u << 11u);

        struct GdnPush {
            uint32_t seq_len, conv_dim, conv_kernel, n_k_heads, n_v_heads;
            uint32_t head_k_dim, head_v_dim, qkvz_stride, ba_stride, householder_count, flags;
            float    norm_eps, decay_min;
            uint32_t snap_conv_stride, snap_ssm_stride, pad0;
        } pc{
            p.seq_len, p.conv_dim, p.conv_kernel, p.n_k_heads, p.n_v_heads,
            p.head_k_dim, p.head_v_dim, p.qkvz_stride, p.ba_stride, R, flags,
            p.norm_eps, p.decay_min,
            p.conv_dim * hist_len,
            p.n_v_heads * p.head_v_dim * p.head_k_dim,
            0u
        };

        // Pass 0: Causal depthwise conv1d + SiLU + optional SnapConv.
        const uint32_t wmask0 = (1u << 2u) | (1u << 3u) | (snap_conv ? (1u << 4u) : 0u);
        Status st = dispatch_compute(
            pipe_gdn_step_[0],
            {&qkvz, &conv_w, &conv_state, gdn_conv_out_.get(), snap_conv ? snap_conv : &out, &out, &out, &out},
            &pc, sizeof(pc), (p.conv_dim + 63u) / 64u, 1u, 1u, wmask0);
        if (!st) return st;

        // Pass 1: In-place L2-norm of Q and K[0..R-1] in ConvOut (4 heads/WG when has_gdn_shuf16_).
        const uint32_t n_qk_heads = (1u + R) * p.n_k_heads;
        const uint32_t p1_gy = has_gdn_shuf16_ ? ((n_qk_heads + 3u) / 4u) : n_qk_heads;
        st = dispatch_compute(
            pipe_gdn_step_[1],
            {&out, &out, &out, gdn_conv_out_.get(), &out, &out, &out, &out},
            &pc, sizeof(pc), p.seq_len, p1_gy, 1u, 1u << 3u);
        if (!st) return st;

        // Pass 2: V-tiled register-resident GDN/GDP recurrence + optional SnapSsm.
        const uint32_t wmask2 = (1u << 5u) | (1u << 6u) | (snap_ssm ? (1u << 7u) : 0u);
        const bool use_fast128 = has_gdn_shuf16_ && (R == 1u) && (p.head_k_dim == 128u);
        st = dispatch_compute(
            pipe_gdn_step_[use_fast128 ? 4 : 2],
            {&ba, alpha_sep ? alpha_sep : &out, a_log ? a_log : &out, gdn_conv_out_.get(),
             dt_bias ? dt_bias : &out, &ssm_state, &out, snap_ssm ? snap_ssm : &out},
            &pc, sizeof(pc), p.n_v_heads, (p.head_v_dim + 7u) / 8u, 1u, wmask2);
        if (!st) return st;

        // Pass 3: Per-head RMSNorm + SiLU/Sigmoid gate in-place on Out (4 heads/WG when has_gdn_shuf16_).
        const uint32_t p3_gy = has_gdn_shuf16_ ? ((p.n_v_heads + 3u) / 4u) : p.n_v_heads;
        return dispatch_compute(
            pipe_gdn_step_[3],
            {&qkvz, z_sep ? z_sep : &out, norm_w ? norm_w : &out, &out, &out, &out, &out, &out},
            &pc, sizeof(pc), p.seq_len, p3_gy, 1u, 1u << 6u);
    }

    Status op_q_gate_split(Stream&, const Buffer& qg, Buffer& q, Buffer& gate, const QGateSplitParams& p) override {
        if (p.tokens == 0u || p.n_heads == 0u || p.head_dim == 0u) return Status::ok();
        struct Push { uint32_t mode, p0, p1, p2, p3, flags; float eps; } pc{5u, p.tokens, p.n_heads, p.head_dim, 0u, 0u, 0.0f};
        const uint32_t total = p.tokens * p.n_heads * p.head_dim;
        return dispatch_compute(pipe_hc_ops_, {&qg, &qg, &q, &gate, &qg}, &pc, sizeof(pc), (total + 255u) / 256u, 1u, 1u, (1u << 2) | (1u << 3));
    }

    Status op_sigmoid_mul(Stream&, const Buffer& gate, Buffer& y, const SigmoidMulParams& p) override {
        if (p.rows == 0u || p.cols == 0u || p.emit_f16_preq) {
            return p.emit_f16_preq ? Status::unimplemented("vulkan op_sigmoid_mul emit_f16_preq unsupported") : Status::ok();
        }
        struct Push { uint32_t mode, p0, p1, p2, p3, flags; float eps; } pc{6u, p.rows, p.cols, p.scalar_gate ? 1u : 0u, 0u, 0u, 0.0f};
        const uint32_t total = p.rows * p.cols;
        return dispatch_compute(pipe_hc_ops_, {&gate, &gate, &y, &y, &gate}, &pc, sizeof(pc), (total + 255u) / 256u, 1u, 1u, 1u << 2);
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
        (void)host_up_exps; (void)host_down_exps; (void)host_gate_exps;
        (void)cputail_slot_dev; (void)cputail_dseq; (void)cputail_hits;
        if (p.M == 0u || p.H == 0u || p.FF == 0u || p.num_experts == 0u || p.top_k == 0u) return Status::ok();
        auto moe_quant_dt_ok = [](DType dt, uint32_t k_dim) noexcept -> bool {
            if (dt == DType::Q8_0) return (k_dim & 31u) == 0u;
            if (dt == DType::Q4_K || dt == DType::Q5_K || dt == DType::Q6_K ||
                dt == DType::IQ4_XS || dt == DType::IQ3_XXS) {
                return (k_dim & 255u) == 0u;
            }
            return false;
        };
        const bool has_shexp = (shexp_gate != nullptr);
        const uint32_t max_sh_m = has_fp16_mrow_ ? 3u : 8u;
        const bool shexp_ok = !has_shexp || (
            p.M <= max_sh_m &&
            shexp_up != nullptr && shexp_down != nullptr && p.shexp_ff > 0u &&
            has_moe_quant_ &&
            moe_quant_dt_ok(p.shexp_dtype, p.H) &&
            moe_quant_dt_ok(p.shexp_dtype, p.shexp_ff) &&
            shexp_gate->size_bytes() < 0xFFFFFF00ULL &&
            shexp_up->size_bytes() < 0xFFFFFF00ULL &&
            shexp_down->size_bytes() < 0xFFFFFF00ULL);
        const bool common_ok = !p.non_gated && !p.sigmoid_gating && p.weights_scale == 1.0f &&
            (p.post_topk_expert_scale || p.preselected_topk || router_bias == nullptr) &&
            shexp_ok && expert_slot_map == nullptr &&
            p.num_experts <= 512u && p.top_k <= 16u;
        const bool nvfp4_moe_ok = common_ok && has_moe_nvfp4_ && !p.accumulate_out && !has_shexp &&
            p.gate_dtype == DType::NVFP4 && p.up_dtype == DType::NVFP4 && p.down_dtype == DType::NVFP4 &&
            (p.H & 63u) == 0u && (p.FF & 63u) == 0u;
        const bool quant_moe_ok = common_ok && has_moe_quant_ && !nvfp4_moe_ok &&
            moe_quant_dt_ok(p.gate_dtype, p.H) &&
            moe_quant_dt_ok(p.up_dtype, p.H) &&
            moe_quant_dt_ok(p.down_dtype, p.FF) &&
            gate_exps.size_bytes() < 0xFFFFFF00ULL &&
            up_exps.size_bytes() < 0xFFFFFF00ULL &&
            down_exps.size_bytes() < 0xFFFFFF00ULL;
        if (!nvfp4_moe_ok && !quant_moe_ok) {
            return Status::unimplemented("vulkan op_moe_fused_ffn supports NVFP4/GGUF quantized gated MoE (E<=512, K<=16)");
        }
        if (p.preselected_topk && router_bias == nullptr) {
            return Status::invalid_argument("vulkan op_moe_fused_ffn preselected_topk requires top_weights in router_bias");
        }
        if (p.preselected_topk && p.ep_count > 0u) {
            return Status::unimplemented("vulkan op_moe_fused_ffn preselected_topk with ep_count requires pre-remapped IDs");
        }

        const Buffer* top_ids_buf = &router_logits;
        const Buffer* top_w_buf   = router_bias;
        if (!p.preselected_topk) {
            const std::size_t ids_b = static_cast<std::size_t>(p.M) * p.top_k * sizeof(int32_t);
            const std::size_t w_b   = static_cast<std::size_t>(p.M) * p.top_k * sizeof(float);
            if (Status st = ensure_buf(moe_top_ids_, ids_b); !st) return st;
            if (Status st = ensure_buf(moe_top_w_, w_b); !st) return st;
            struct TopKPush { uint32_t M, E, top_k, norm_topk, post_scale, ep_start, ep_count; } tpc{
                p.M, p.num_experts, p.top_k, p.norm_topk_prob ? 1u : 0u,
                (p.post_topk_expert_scale && router_bias != nullptr) ? 1u : 0u,
                p.ep_start, p.ep_count
            };
            const Buffer* ps_buf = (p.post_topk_expert_scale && router_bias != nullptr) ? router_bias : &router_logits;
            Status st = dispatch_compute(pipe_moe_topk_softmax_,
                                         {&router_logits, ps_buf, moe_top_ids_.get(), moe_top_w_.get()},
                                         &tpc, sizeof(tpc), p.M, 1u, 1u, (1u << 2) | (1u << 3));
            if (!st) return st;
            top_ids_buf = moe_top_ids_.get();
            top_w_buf   = moe_top_w_.get();
        }

        const std::size_t act_b = static_cast<std::size_t>(p.M) * p.top_k * p.FF * sizeof(float);
        if (Status st = ensure_buf(moe_act_, act_b); !st) return st;

        if (nvfp4_moe_ok) {
            struct GuPush { uint32_t M, H, FF, top_k, use_gelu; } gpc{
                p.M, p.H, p.FF, p.top_k, p.gelu ? 1u : 0u
            };
            Status st = dispatch_compute(pipe_moe_gate_up_act_nvfp4_,
                                         {&x, top_ids_buf, &gate_exps, &up_exps, moe_act_.get()},
                                         &gpc, sizeof(gpc), (p.FF + 7u) / 8u, p.top_k, p.M, 1u << 4);
            if (!st) return st;

            struct DnPush { uint32_t M, H, FF, top_k; } dpc{ p.M, p.H, p.FF, p.top_k };
            return dispatch_compute(pipe_moe_down_reduce_nvfp4_,
                                    {moe_act_.get(), top_ids_buf, top_w_buf, &down_exps, &out},
                                    &dpc, sizeof(dpc), (p.H + 7u) / 8u, p.M, 1u, 1u << 4);
        }

        const uint32_t g_dt = shader_dtype_code(p.gate_dtype);
        const uint32_t u_dt = shader_dtype_code(p.up_dtype);
        const uint32_t d_dt = shader_dtype_code(p.down_dtype);
        const bool use_dp4a_gu = has_dp4a_q8_ && is_dp4a_moe_dt(p.gate_dtype) && is_dp4a_moe_dt(p.up_dtype);
        const bool use_dp4a_dn = has_dp4a_q8_ && is_dp4a_moe_dt(p.down_dtype);
        const bool use_dp4a_sh = has_shexp && has_dp4a_q8_ && is_dp4a_moe_dt(p.shexp_dtype);

        const uint32_t moe_wg_y = moe_quant_wg_y();
        const uint32_t moe_rows_wg = moe_wg_y * 2u;
        static const bool disable_moe_group = []() {
            const char* v = std::getenv("SI_VK_DISABLE_MOE_GROUP");
            return v && v[0] == '1';
        }();
        const bool use_grouped_dp4a = !disable_moe_group && has_moe_grouped_ && use_dp4a_gu && use_dp4a_dn && (p.M >= 4u);
        struct QGuPush { uint32_t M, H, FF, top_k, gate_dt, up_dt, use_gelu; } qgpc{
            p.M, p.H, p.FF, p.top_k, g_dt, u_dt, p.gelu ? 1u : 0u
        };
        Status st = Status::ok();
        if (use_dp4a_gu || use_dp4a_sh) {
            st = ensure_a_q8_1(x, static_cast<std::size_t>(p.M) * p.H);
            if (!st) return st;
        }
        if (use_grouped_dp4a) {
            const std::size_t total_slots = static_cast<std::size_t>(p.M) * p.top_k;
            if (Status est = ensure_buf(moe_slot_list_, total_slots * sizeof(uint32_t)); !est) return est;
            if (Status est = ensure_buf(moe_task_buf_, total_slots * 6u * sizeof(uint32_t)); !est) return est;
            if (Status est = ensure_buf(moe_indirect_buf_, 6u * sizeof(uint32_t)); !est) return est;
            const uint32_t gx_gu = (p.FF + moe_rows_wg - 1u) / moe_rows_wg;
            const uint32_t gx_dn = (p.H + moe_rows_wg - 1u) / moe_rows_wg;
            struct GrpPush { uint32_t M, E, top_k, gx_gu, gx_dn; } grp_pc{
                p.M, p.num_experts, p.top_k, gx_gu, gx_dn
            };
            st = dispatch_compute(pipe_moe_group_experts_,
                                  {top_ids_buf, moe_slot_list_.get(), moe_task_buf_.get(), moe_indirect_buf_.get()},
                                  &grp_pc, sizeof(grp_pc), 1u, 1u, 1u, (1u << 1) | (1u << 2) | (1u << 3));
            if (!st) return st;

            auto gu_pipe_or = get_or_create_moe_gu_grp_dp4a_pipe(g_dt, u_dt);
            if (!gu_pipe_or) return gu_pipe_or.status();
            struct GrpGuPush { uint32_t H, FF, top_k, gate_dt, up_dt, use_gelu; } ggpc{
                p.H, p.FF, p.top_k, g_dt, u_dt, p.gelu ? 1u : 0u
            };
            st = dispatch_compute(**gu_pipe_or,
                                  {a_q8_buf_.get(), a_q8_d_buf_.get(), moe_task_buf_.get(), &gate_exps, &up_exps,
                                   moe_act_.get(), iq_lut_buf_.get()},
                                  &ggpc, sizeof(ggpc), 0u, 0u, 0u, 1u << 5, 0u, moe_indirect_buf_.get(), 0u);
        } else if (use_dp4a_gu) {
            auto gu_pipe_or = get_or_create_moe_gu_dp4a_pipe(g_dt, u_dt);
            if (!gu_pipe_or) return gu_pipe_or.status();
            st = dispatch_compute(**gu_pipe_or,
                                  {a_q8_buf_.get(), a_q8_d_buf_.get(), top_ids_buf, &gate_exps, &up_exps,
                                   moe_act_.get(), iq_lut_buf_.get()},
                                  &qgpc, sizeof(qgpc), (p.FF + moe_rows_wg - 1u) / moe_rows_wg, p.top_k, p.M, 1u << 5);
        } else {
            auto gu_pipe_or = get_or_create_moe_gu_pipe(g_dt, u_dt);
            if (!gu_pipe_or) return gu_pipe_or.status();
            st = dispatch_compute(**gu_pipe_or,
                                  {&x, top_ids_buf, &gate_exps, &up_exps, moe_act_.get(), iq_lut_buf_.get()},
                                  &qgpc, sizeof(qgpc), (p.FF + moe_rows_wg - 1u) / moe_rows_wg, p.top_k, p.M, 1u << 4);
        }
        if (!st) return st;

        const uint32_t sh_dt = has_shexp ? shader_dtype_code(p.shexp_dtype) : 0u;
        if (has_shexp) {
            const std::size_t sh_meta_b = static_cast<std::size_t>(p.M) * sizeof(float);
            const std::size_t sh_act_b  = static_cast<std::size_t>(p.M) * p.shexp_ff * sizeof(float);
            if (Status est = ensure_buf(shexp_top_ids_, sh_meta_b); !est) return est;
            if (Status est = ensure_buf(shexp_top_w_, sh_meta_b); !est) return est;
            if (Status est = ensure_buf(shexp_act_, sh_act_b); !est) return est;

            // Overlap shared-expert gate-scalar + gate/up/act with routed MoE gate/up (zero hazard on x!).
            struct ShGatePush { uint32_t mode, p0, p1, p2, p3, flags; float eps; } sgpc{
                8u, p.M, p.H, 0u, 0u, shexp_gate_inp ? 1u : 0u, 0.0f
            };
            st = dispatch_compute(pipe_hc_ops_,
                                  {&x, shexp_gate_inp ? shexp_gate_inp : &x, shexp_top_w_.get(), shexp_top_ids_.get(), &x},
                                  &sgpc, sizeof(sgpc), p.M, 1u, 1u, (1u << 2) | (1u << 3));
            if (!st) return st;

            if (use_dp4a_sh) {
                auto sh_gu_or = get_or_create_moe_gu_dp4a_pipe(sh_dt, sh_dt);
                if (!sh_gu_or) return sh_gu_or.status();
                QGuPush sh_qgpc{p.M, p.H, p.shexp_ff, 1u, sh_dt, sh_dt, p.gelu ? 1u : 0u};
                st = dispatch_compute(**sh_gu_or,
                                      {a_q8_buf_.get(), a_q8_d_buf_.get(), shexp_top_ids_.get(), shexp_gate, shexp_up,
                                       shexp_act_.get(), iq_lut_buf_.get()},
                                      &sh_qgpc, sizeof(sh_qgpc), (p.shexp_ff + moe_rows_wg - 1u) / moe_rows_wg, 1u, p.M, 1u << 5);
            } else if (p.M == 1u && p.shexp_dtype == DType::Q8_0 && (p.H & 63u) == 0u) {
                struct Push { uint32_t N, K, use_gelu; } fgu{p.shexp_ff, p.H, p.gelu ? 1u : 0u};
                st = dispatch_compute(pipe_gate_up_silu_q8_0_, {&x, shexp_gate, shexp_up, shexp_act_.get()},
                                      &fgu, sizeof(fgu), (p.shexp_ff + 3u) / 4u, 1u, 1u, 1u << 3);
            } else if (p.M == 1u && p.shexp_dtype == DType::Q4_K && (p.H & 255u) == 0u) {
                struct Push { uint32_t N, K, use_gelu; } fgu{p.shexp_ff, p.H, p.gelu ? 1u : 0u};
                st = dispatch_compute(pipe_gate_up_silu_q4_k_, {&x, shexp_gate, shexp_up, shexp_act_.get()},
                                      &fgu, sizeof(fgu), (p.shexp_ff + 3u) / 4u, 1u, 1u, 1u << 3);
            } else {
                auto sh_gu_or = get_or_create_moe_gu_pipe(sh_dt, sh_dt);
                if (!sh_gu_or) return sh_gu_or.status();
                QGuPush sh_qgpc{p.M, p.H, p.shexp_ff, 1u, sh_dt, sh_dt, p.gelu ? 1u : 0u};
                st = dispatch_compute(**sh_gu_or,
                                      {&x, shexp_top_ids_.get(), shexp_gate, shexp_up, shexp_act_.get(), iq_lut_buf_.get()},
                                      &sh_qgpc, sizeof(sh_qgpc), (p.shexp_ff + moe_rows_wg - 1u) / moe_rows_wg, 1u, p.M, 1u << 4);
            }
            if (!st) return st;
        }

        struct QDnPush { uint32_t M, H, FF, top_k, down_dt, accumulate; } qdpc{
            p.M, p.H, p.FF, p.top_k, d_dt, p.accumulate_out ? 1u : 0u
        };
        if (use_grouped_dp4a) {
            const std::size_t act_elems = static_cast<std::size_t>(p.M) * p.top_k * p.FF;
            const std::size_t tmp_bytes = static_cast<std::size_t>(p.M) * p.top_k * p.H * sizeof(float);
            if (Status qst = quantize_buf_q8_1(*moe_act_, act_elems, moe_act_q8_, moe_act_d_); !qst) return qst;
            if (Status est = ensure_buf(moe_tmp_out_, tmp_bytes); !est) return est;
            auto dn_pipe_or = get_or_create_moe_dn_grp_dp4a_pipe(d_dt);
            if (!dn_pipe_or) return dn_pipe_or.status();
            struct GrpDnPush { uint32_t H, FF, down_dt; } gdpc{ p.H, p.FF, d_dt };
            st = dispatch_compute(**dn_pipe_or,
                                  {moe_act_q8_.get(), moe_act_d_.get(), moe_task_buf_.get(), top_w_buf, &down_exps,
                                   moe_tmp_out_.get(), iq_lut_buf_.get()},
                                  &gdpc, sizeof(gdpc), 0u, 0u, 0u, 1u << 5, 0u,
                                  moe_indirect_buf_.get(), 3u * sizeof(uint32_t));
            if (!st) return st;
            const uint32_t H4 = p.H >> 2u;
            struct RedPush { uint32_t M, H4, top_k, accumulate; } rpc{
                p.M, H4, p.top_k, p.accumulate_out ? 1u : 0u
            };
            st = dispatch_compute(pipe_moe_reduce_slots_,
                                  {top_ids_buf, moe_tmp_out_.get(), &out},
                                  &rpc, sizeof(rpc), (p.M * H4 + 255u) / 256u, 1u, 1u, 1u << 2);
        } else if (use_dp4a_dn) {
            const std::size_t act_elems = static_cast<std::size_t>(p.M) * p.top_k * p.FF;
            if (Status qst = quantize_buf_q8_1(*moe_act_, act_elems, moe_act_q8_, moe_act_d_); !qst) return qst;
            auto dn_pipe_or = get_or_create_moe_dn_dp4a_pipe(d_dt);
            if (!dn_pipe_or) return dn_pipe_or.status();
            st = dispatch_compute(**dn_pipe_or,
                                  {moe_act_q8_.get(), moe_act_d_.get(), top_ids_buf, top_w_buf, &down_exps,
                                   &out, iq_lut_buf_.get()},
                                  &qdpc, sizeof(qdpc), (p.H + moe_rows_wg - 1u) / moe_rows_wg, p.M, 1u, 1u << 5);
        } else {
            auto dn_pipe_or = get_or_create_moe_dn_pipe(d_dt);
            if (!dn_pipe_or) return dn_pipe_or.status();
            st = dispatch_compute(**dn_pipe_or,
                                  {moe_act_.get(), top_ids_buf, top_w_buf, &down_exps, &out, iq_lut_buf_.get()},
                                  &qdpc, sizeof(qdpc), (p.H + moe_rows_wg - 1u) / moe_rows_wg, p.M, 1u, 1u << 4);
        }
        if (!st || !has_shexp) return st;

        QDnPush sh_qdpc{p.M, p.H, p.shexp_ff, 1u, sh_dt, 1u};
        if (use_dp4a_sh) {
            const std::size_t sh_elems = static_cast<std::size_t>(p.M) * p.shexp_ff;
            if (Status qst = quantize_buf_q8_1(*shexp_act_, sh_elems, moe_act_q8_, moe_act_d_); !qst) return qst;
            auto sh_dn_or = get_or_create_moe_dn_dp4a_pipe(sh_dt);
            if (!sh_dn_or) return sh_dn_or.status();
            return dispatch_compute(**sh_dn_or,
                                    {moe_act_q8_.get(), moe_act_d_.get(), shexp_top_ids_.get(), shexp_top_w_.get(),
                                     shexp_down, &out, iq_lut_buf_.get()},
                                    &sh_qdpc, sizeof(sh_qdpc), (p.H + moe_rows_wg - 1u) / moe_rows_wg, p.M, 1u, 1u << 5);
        }
        auto sh_dn_or = get_or_create_moe_dn_pipe(sh_dt);
        if (!sh_dn_or) return sh_dn_or.status();
        return dispatch_compute(**sh_dn_or,
                                {shexp_act_.get(), shexp_top_ids_.get(), shexp_top_w_.get(), shexp_down, &out, iq_lut_buf_.get()},
                                &sh_qdpc, sizeof(sh_qdpc), (p.H + moe_rows_wg - 1u) / moe_rows_wg, p.M, 1u, 1u << 4);
    }

private:
    uint32_t find_memory_type(uint32_t type_filter, VkMemoryPropertyFlags required) const noexcept {
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
            if ((type_filter & (1u << i)) &&
                (mem_props_.memoryTypes[i].propertyFlags & required) == required) {
                return i;
            }
        }
        return UINT32_MAX;
    }

    Status create_pipeline(const uint32_t* code, std::size_t words,
                           uint32_t num_bindings, uint32_t push_size,
                           PipelineBundle& out, uint32_t req_subgroup_size = 0,
                           std::initializer_list<std::pair<uint32_t, uint32_t>> spec_consts = {}) {
        out.num_bindings = num_bindings;
        out.push_size = push_size;

        std::vector<VkDescriptorSetLayoutBinding> bindings(num_bindings);
        for (uint32_t i = 0; i < num_bindings; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }

        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.flags = has_push_desc_ ? static_cast<VkDescriptorSetLayoutCreateFlags>(VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR) : 0u;
        dslci.bindingCount = num_bindings;
        dslci.pBindings = bindings.data();
        VkResult r = vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &out.dsl);
        if (r != VK_SUCCESS) {
            return Status::device_error("vkCreateDescriptorSetLayout failed: " + vk_result_str(r));
        }

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = push_size;

        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &out.dsl;
        plci.pushConstantRangeCount = push_size > 0 ? 1u : 0u;
        plci.pPushConstantRanges = push_size > 0 ? &pcr : nullptr;
        r = vkCreatePipelineLayout(device_, &plci, nullptr, &out.layout);
        if (r != VK_SUCCESS) {
            return Status::device_error("vkCreatePipelineLayout failed: " + vk_result_str(r));
        }

        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = words * sizeof(uint32_t);
        smci.pCode = code;
        VkShaderModule mod = VK_NULL_HANDLE;
        r = vkCreateShaderModule(device_, &smci, nullptr, &mod);
        if (r != VK_SUCCESS) {
            return Status::device_error("vkCreateShaderModule failed: " + vk_result_str(r));
        }

        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg_info{};
        sg_info.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        sg_info.requiredSubgroupSize = req_subgroup_size;

        uint32_t spec_vals[8]{};
        VkSpecializationMapEntry spec_entries[8]{};
        uint32_t spec_cnt = 0u;
        for (const auto& [cid, cval] : spec_consts) {
            if (spec_cnt >= 8u) break;
            spec_vals[spec_cnt] = cval;
            spec_entries[spec_cnt] = {cid, spec_cnt * static_cast<uint32_t>(sizeof(uint32_t)), sizeof(uint32_t)};
            ++spec_cnt;
        }
        VkSpecializationInfo spec_info{};
        spec_info.mapEntryCount = spec_cnt;
        spec_info.pMapEntries = spec_entries;
        spec_info.dataSize = spec_cnt * sizeof(uint32_t);
        spec_info.pData = spec_vals;

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = "main";
        if (spec_cnt > 0u) {
            cpci.stage.pSpecializationInfo = &spec_info;
        }
        if (req_subgroup_size > 0u) {
            cpci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
            cpci.stage.pNext = &sg_info;
        }
        cpci.layout = out.layout;

        r = vkCreateComputePipelines(device_, pipe_cache_, 1, &cpci, nullptr, &out.pipeline);
        vkDestroyShaderModule(device_, mod, nullptr);
        if (r != VK_SUCCESS) {
            return Status::device_error("vkCreateComputePipelines failed: " + vk_result_str(r));
        }
        return Status::ok();
    }

    void destroy_pipeline(PipelineBundle& p) {
        if (p.pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device_, p.pipeline, nullptr);
        if (p.layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device_, p.layout, nullptr);
        if (p.dsl != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device_, p.dsl, nullptr);
        p = {};
    }

    static uint64_t pool_key(std::size_t alloc_size, MemDomain dom) noexcept {
        return (static_cast<uint64_t>(alloc_size) << 4) | static_cast<uint64_t>(dom);
    }

    void destroy_handle_locked(const VkAllocHandle& h) noexcept {
        if (h.mapped) vkUnmapMemory(device_, h.mem);
        if (h.buf != VK_NULL_HANDLE) vkDestroyBuffer(device_, h.buf, nullptr);
        if (h.mem != VK_NULL_HANDLE) vkFreeMemory(device_, h.mem, nullptr);
    }

    void recycle_or_destroy_locked(const VkAllocHandle& h) noexcept {
        if (h.poolable && free_pool_bytes_ + h.alloc_size <= kMaxFreePoolBytes) {
            free_pool_[pool_key(h.alloc_size, h.domain)].push_back(h);
            free_pool_bytes_ += h.alloc_size;
        } else {
            destroy_handle_locked(h);
        }
    }

    void destroy_pooled_buffers_locked() noexcept {
        for (const auto& h : pending_retire_) destroy_handle_locked(h);
        pending_retire_.clear();
        pending_retire_bytes_ = 0;
        for (auto& [_, vec] : free_pool_) {
            for (const auto& h : vec) destroy_handle_locked(h);
        }
        free_pool_.clear();
        free_pool_bytes_ = 0;
    }

    Status begin_batch_locked() {
        if (recording_) return Status::ok();
        vkResetCommandBuffer(cmd_buf_, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VkResult r = vkBeginCommandBuffer(cmd_buf_, &bi);
        if (r != VK_SUCCESS) {
            return Status::device_error("vkBeginCommandBuffer failed: " + vk_result_str(r));
        }
        recording_ = true;
        recorded_ops_ = 0;
        batch_work_units_ = 0;
        last_bound_pipeline_ = VK_NULL_HANDLE;
        dirty_write_bufs_.clear();
        pending_read_bufs_.clear();
        return Status::ok();
    }

    Status flush_batch_locked() {
        if (!recording_) return Status::ok();

        // Final barrier ensuring all shader/transfer writes are visible to host reads.
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd_buf_,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);

        VkResult r = vkEndCommandBuffer(cmd_buf_);
        recording_ = false;
        recorded_ops_ = 0;
        batch_work_units_ = 0;
        dirty_write_bufs_.clear();
        pending_read_bufs_.clear();
        invalidate_a_caches_locked();
        if (r != VK_SUCCESS) {
            if (!has_push_desc_) vkResetDescriptorPool(device_, desc_pool_, 0);
            for (const auto& h : pending_retire_) recycle_or_destroy_locked(h);
            pending_retire_.clear();
            pending_retire_bytes_ = 0;
            return Status::device_error("vkEndCommandBuffer failed: " + vk_result_str(r));
        }

        vkResetFences(device_, 1, &fence_);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd_buf_;
        r = vkQueueSubmit(queue_, 1, &si, fence_);
        if (r == VK_SUCCESS) {
            r = vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX);
        }

        // Bulk-reset all transient descriptor sets in O(1) (skipped when using push descriptors!)
        if (!has_push_desc_) vkResetDescriptorPool(device_, desc_pool_, 0);
        for (const auto& h : pending_retire_) {
            recycle_or_destroy_locked(h);
        }
        pending_retire_.clear();
        pending_retire_bytes_ = 0;

        return r == VK_SUCCESS ? Status::ok()
                               : Status::device_error("Vulkan batch submit/wait failed: " + vk_result_str(r));
    }

    Status copy_buffer_cmd(const VulkanBuffer& src, std::size_t src_off,
                           const VulkanBuffer& dst, std::size_t dst_off, std::size_t bytes,
                           bool sync_immediately) {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        Status st = begin_batch_locked();
        if (!st) return st;

        // Barrier before transfer if any prior compute writes could alias src/dst.
        if (!dirty_write_bufs_.empty() || !pending_read_bufs_.empty()) {
            VkMemoryBarrier pre_mb{};
            pre_mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            pre_mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            pre_mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd_buf_,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 1, &pre_mb, 0, nullptr, 0, nullptr);
            dirty_write_bufs_.clear();
            pending_read_bufs_.clear();
        }

        invalidate_a_caches_locked(dst.vk_buffer());
        VkBufferCopy region{};
        region.srcOffset = src_off;
        region.dstOffset = dst_off;
        region.size = bytes;
        vkCmdCopyBuffer(cmd_buf_, src.vk_buffer(), dst.vk_buffer(), 1, &region);

        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                           VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd_buf_,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);

        if (sync_immediately) {
            return flush_batch_locked();
        }
        return Status::ok();
    }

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
                            VkDeviceSize indirect_offset = 0) {
        if (buffers.size() != pipe.num_bindings) {
            return Status::invalid_argument("Vulkan dispatch binding count mismatch");
        }

        std::lock_guard<std::mutex> lock(queue_mutex_);

        if (recording_ && (recorded_ops_ >= kMaxBatchedOps ||
                           pending_retire_bytes_ >= kMaxPendingRetireBytes ||
                           (batch_work_units_ > 0 && batch_work_units_ + work_units > kMaxBatchWorkUnits))) {
            Status st = flush_batch_locked();
            if (!st) return st;
        }
        Status st = begin_batch_locked();
        if (!st) return st;

        VkDescriptorSet dset = VK_NULL_HANDLE;
        if (!has_push_desc_) {
            VkDescriptorSetAllocateInfo dsai{};
            dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            dsai.descriptorPool = desc_pool_;
            dsai.descriptorSetCount = 1;
            dsai.pSetLayouts = &pipe.dsl;
            VkResult r = vkAllocateDescriptorSets(device_, &dsai, &dset);
            if (r != VK_SUCCESS) {
                return Status::device_error("vkAllocateDescriptorSets failed: " + vk_result_str(r));
            }
        }

        VkDescriptorBufferInfo buf_infos[8];
        VkWriteDescriptorSet writes[8];
        bool need_barrier = false;
        for (std::size_t i = 0; i < buffers.size(); ++i) {
            const auto* vb = dynamic_cast<const VulkanBuffer*>(buffers[i]);
            if (!vb) {
                return Status::invalid_argument("Non-Vulkan buffer passed to VulkanDevice");
            }
            const VkBuffer vk_b = vb->vk_buffer();
            const bool is_write = ((write_mask >> i) & 1u) != 0u;
            // RAW/WAW hazard if vk_b was written since last barrier; WAR hazard if writing a pending-read buffer.
            if (contains_buf(dirty_write_bufs_, vk_b) || (is_write && contains_buf(pending_read_bufs_, vk_b))) {
                need_barrier = true;
            }
            buf_infos[i] = {};
            buf_infos[i].buffer = vk_b;
            buf_infos[i].offset = 0;
            buf_infos[i].range = VK_WHOLE_SIZE;

            writes[i] = {};
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = dset;
            writes[i].dstBinding = static_cast<uint32_t>(i);
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &buf_infos[i];
        }
        if (!has_push_desc_) {
            vkUpdateDescriptorSets(device_, static_cast<uint32_t>(buffers.size()), writes, 0, nullptr);
        }

        VkBuffer vk_ind = VK_NULL_HANDLE;
        if (indirect_buf != nullptr) {
            const auto* ivb = dynamic_cast<const VulkanBuffer*>(indirect_buf);
            if (!ivb) return Status::invalid_argument("Non-Vulkan indirect buffer passed to VulkanDevice");
            vk_ind = ivb->vk_buffer();
            if (contains_buf(dirty_write_bufs_, vk_ind)) need_barrier = true;
        }

        // Emit compute barrier ONLY on actual RAW/WAW/WAR buffer hazards so independent Q/K/V and gate/up GEMMs overlap!
        if (need_barrier) {
            VkMemoryBarrier mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                               (vk_ind != VK_NULL_HANDLE ? VkAccessFlags(VK_ACCESS_INDIRECT_COMMAND_READ_BIT) : VkAccessFlags(0u));
            const VkPipelineStageFlags dst_stage =
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                (vk_ind != VK_NULL_HANDLE ? VkPipelineStageFlags(VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT) : VkPipelineStageFlags(0u));
            vkCmdPipelineBarrier(cmd_buf_,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 dst_stage,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
            dirty_write_bufs_.clear();
            pending_read_bufs_.clear();
        }

        if (pipe.pipeline != last_bound_pipeline_) {
            vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
            last_bound_pipeline_ = pipe.pipeline;
        }
        if (has_push_desc_) {
            push_desc_fn_(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0,
                          static_cast<uint32_t>(buffers.size()), writes);
        } else {
            vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout,
                                    0, 1, &dset, 0, nullptr);
        }
        if (push_data && push_size > 0) {
            vkCmdPushConstants(cmd_buf_, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT,
                               0, push_size, push_data);
        }
        if (vk_ind != VK_NULL_HANDLE) {
            vkCmdDispatchIndirect(cmd_buf_, vk_ind, indirect_offset);
            if (!contains_buf(pending_read_bufs_, vk_ind)) pending_read_bufs_.push_back(vk_ind);
        } else {
            vkCmdDispatch(cmd_buf_, gx, gy, gz);
        }

        for (std::size_t i = 0; i < buffers.size(); ++i) {
            const VkBuffer vk_b = buf_infos[i].buffer;
            if (((write_mask >> i) & 1u) != 0u) {
                invalidate_a_caches_locked(vk_b);
                if (!contains_buf(dirty_write_bufs_, vk_b)) dirty_write_bufs_.push_back(vk_b);
            } else {
                if (!contains_buf(pending_read_bufs_, vk_b)) pending_read_bufs_.push_back(vk_b);
            }
        }

        ++recorded_ops_;
        batch_work_units_ += work_units;
        return Status::ok();
    }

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
    uint32_t gemv_sg_ = 32u;
    uint32_t mrow_sg_ = 32u;
    bool has_attn_wmma_ = false;
    bool has_attn_wmma_256_ = false;
    bool has_attn_wmma_512_ = false;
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
    BufferPtr attn_po_buf_;
    BufferPtr attn_ml_buf_;
    void invalidate_a_caches_locked(VkBuffer buf = VK_NULL_HANDLE) noexcept {
        if (buf == VK_NULL_HANDLE || buf == cached_a_f16_src_) {
            cached_a_f16_src_ = VK_NULL_HANDLE;
            cached_a_f16_elems_ = 0;
        }
        if (buf == VK_NULL_HANDLE || buf == cached_a_q8_src_) {
            cached_a_q8_src_ = VK_NULL_HANDLE;
            cached_a_q8_elems_ = 0;
        }
    }

    BufferPtr a_q8_buf_;
    BufferPtr a_q8_d_buf_;
    VkBuffer cached_a_f16_src_ = VK_NULL_HANDLE;
    std::size_t cached_a_f16_elems_ = 0;
    VkBuffer cached_a_q8_src_ = VK_NULL_HANDLE;
    std::size_t cached_a_q8_elems_ = 0;

    PipelineBundle pipe_add_{};
    PipelineBundle pipe_add_rmsnorm_{};
    PipelineBundle pipe_argmax_{};
    PipelineBundle pipe_f32_to_f16_{};
    PipelineBundle pipe_f32_to_q8_1_{};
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
    PipelineBundle pipe_gemm_quant_iq3_xxs_{};
    PipelineBundle pipe_gemm_quant_iq4_xs_{};
    PipelineBundle pipe_gemm_quant_q8_0_mrow_[5]{};
    PipelineBundle pipe_gemm_quant_q8_0_dp4a_[8]{};
    PipelineBundle pipe_gemm_quant_q4_k_dp4a_[7]{};
    PipelineBundle pipe_gemm_quant_q5_k_dp4a_[7]{};
    PipelineBundle pipe_gemm_quant_q6_k_dp4a_[7]{};
    PipelineBundle pipe_gemm_quant_q4_k_mrow_[5]{};
    PipelineBundle pipe_gemm_quant_q5_k_mrow_[5]{};
    PipelineBundle pipe_gemm_quant_q6_k_mrow_[5]{};
    PipelineBundle pipe_gemm_quant_nvfp4_mrow_[5]{};
    PipelineBundle pipe_qkv_q4_k_[2]{};
    PipelineBundle pipe_qkv_q8_0_{};
    PipelineBundle pipe_qkv_nvfp4_{};
    PipelineBundle pipe_gate_up_silu_q4_k_{};
    PipelineBundle pipe_gate_up_silu_q8_0_{};
    PipelineBundle pipe_gate_up_silu_nvfp4_{};
    PipelineBundle pipe_gemm_quant_wmma_[12]{};
    PipelineBundle pipe_gemm_quant_wmma_m16_[12]{};
    PipelineBundle pipe_attention_512_{};
    PipelineBundle pipe_attention_{};
    PipelineBundle pipe_attention_prefill_{};
    PipelineBundle pipe_attention_prefill_f32_{};
    uint32_t attn_prefill_f32_br_ = 4u;
    PipelineBundle pipe_attention_prefill_wmma_[3]{};
    PipelineBundle pipe_attention_prefill_wmma_512_{};
    PipelineBundle pipe_attention_splitk_{};
    PipelineBundle pipe_attention_splitk_512_{};
    PipelineBundle pipe_attention_splitk_gqa_[3]{};
    PipelineBundle pipe_attention_splitk_gqa_256_g2_{};
    PipelineBundle pipe_attention_splitk_gqa_512_g2_{};
    PipelineBundle pipe_attention_splitk_gqa_512_g4_{};
    PipelineBundle pipe_attention_reduce_{};
    PipelineBundle pipe_kv_store_{};
    PipelineBundle pipe_qk_norm_rope_{};
    PipelineBundle pipe_qk_norm_rope_kv_store_{};
    PipelineBundle pipe_embedding_{};
    PipelineBundle pipe_scale_bias_add_{};
    PipelineBundle pipe_hc_ops_{};
    PipelineBundle pipe_hc_norm_q8_{};
    PipelineBundle pipe_gdn_step_[5]{};
    bool has_gdn_ = false;
    bool has_gdn_shuf16_ = false;
    PipelineBundle pipe_hc_down_inj_split_q8_0_{};
    PipelineBundle pipe_hc_up_mix_q8_0_{};
    PipelineBundle pipe_hc_down_inj_split_q8_0_dp4a_{};
    PipelineBundle pipe_hc_up_mix_q8_0_dp4a_[3]{};
    PipelineBundle pipe_moe_topk_softmax_{};
    PipelineBundle pipe_moe_group_experts_{};
    PipelineBundle pipe_moe_reduce_slots_{};
    PipelineBundle pipe_moe_gate_up_act_nvfp4_{};
    PipelineBundle pipe_moe_down_reduce_nvfp4_{};
    std::unordered_map<uint64_t, PipelineBundle> moe_gu_quant_pipes_;
    std::unordered_map<uint32_t, PipelineBundle> moe_dn_quant_pipes_;
    std::unordered_map<uint64_t, PipelineBundle> moe_gu_dp4a_pipes_;
    std::unordered_map<uint32_t, PipelineBundle> moe_dn_dp4a_pipes_;
    std::unordered_map<uint64_t, PipelineBundle> moe_gu_grp_dp4a_pipes_;
    std::unordered_map<uint32_t, PipelineBundle> moe_dn_grp_dp4a_pipes_;

    uint32_t moe_quant_wg_y() const noexcept {
        // 8 subgroups/WG on SIMD8/16 Intel Xe hits 100% subslice thread occupancy (56/8=7 WGs) and halves SLM LUT reloads.
        return (gemv_sg_ <= 16u) ? 8u : 4u;
    }

    Status create_vk_buffer(std::size_t size, bool want_dmabuf, VkBuffer& out_buf, const char* err_ctx) const {
        VkExternalMemoryBufferCreateInfo ext_buf_info{};
        ext_buf_info.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
        ext_buf_info.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.pNext = want_dmabuf ? &ext_buf_info : nullptr;
        bci.size = size;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                    VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        const VkResult r = vkCreateBuffer(device_, &bci, nullptr, &out_buf);
        if (r != VK_SUCCESS) {
            if (err_ctx) {
                return Status::device_error(std::string("vkCreateBuffer (") + err_ctx + ") failed: " + vk_result_str(r));
            }
            return Status::out_of_memory("vkCreateBuffer failed: " + vk_result_str(r));
        }
        return Status::ok();
    }

    static bool is_dp4a_moe_dt(DType dt) noexcept {
        return dt == DType::IQ3_XXS || dt == DType::IQ4_XS || dt == DType::Q8_0;
    }

    Status quantize_buf_q8_1(const Buffer& src, std::size_t elems, BufferPtr& q8_buf, BufferPtr& d_buf) {
        const std::size_t slabs = elems >> 5u;
        if (Status st = ensure_buf(q8_buf, elems); !st) return st;
        if (Status st = ensure_buf(d_buf, slabs * 2u * sizeof(float)); !st) return st;
        struct QPush { uint32_t num_slabs; } qpc{static_cast<uint32_t>(slabs)};
        const uint32_t qgx = (qpc.num_slabs + 7u) / 8u;
        return dispatch_compute(pipe_f32_to_q8_1_, {&src, q8_buf.get(), d_buf.get()},
                                &qpc, sizeof(qpc), qgx, 1, 1, (1u << 1) | (1u << 2));
    }

    Status dispatch_gemm_dp4a_prequant(const Buffer& b, Buffer& c, const GemmParams& p,
                                       uint32_t dt_code, uint64_t work) {
        struct Push {
            uint32_t M, N, K, b_dtype;
            float alpha, beta;
        } pc{p.M, p.N, p.K, dt_code, p.alpha, p.beta};
        const uint32_t rows_wg = moe_quant_wg_y() * 2u;
        const uint32_t gx = (p.N + rows_wg - 1u) / rows_wg;
        // Index into kDp4aM[8] = {1, 4, 5, 6, 7, 8, 12, 16}; Q8_0 coalesced uses 0-spill SPEC_M=16 for M > 12:
        const bool use_m16 = (p.b_dtype == DType::Q8_0 && p.M > 12u);
        const uint32_t di = (p.M < 4u) ? 0u : ((p.M <= 8u) ? (p.M - 3u) : (use_m16 ? 7u : 6u));
        const uint32_t gy = (p.M < 4u) ? p.M : (use_m16 ? ((p.M + 15u) / 16u) : ((p.M <= 12u) ? 1u : ((p.M + 11u) / 12u)));
        const PipelineBundle* family =
            (p.b_dtype == DType::Q8_0) ? pipe_gemm_quant_q8_0_dp4a_ :
            (p.b_dtype == DType::Q4_K) ? pipe_gemm_quant_q4_k_dp4a_ :
            (p.b_dtype == DType::Q5_K) ? pipe_gemm_quant_q5_k_dp4a_ : pipe_gemm_quant_q6_k_dp4a_;
        return dispatch_compute(family[di], {a_q8_buf_.get(), a_q8_d_buf_.get(), &b, &c},
                                &pc, sizeof(pc), gy, gx, 1, 1u << 3, work);
    }

    Status ensure_a_q8_1(const Buffer& a, std::size_t elems) {
        const std::size_t slabs = elems >> 5u;
        const std::size_t d_bytes = slabs * 2u * sizeof(float);
        if (!a_q8_buf_ || a_q8_buf_->size_bytes() < elems ||
            !a_q8_d_buf_ || a_q8_d_buf_->size_bytes() < d_bytes) {
            if (Status st = ensure_buf(a_q8_buf_, elems); !st) return st;
            if (Status st = ensure_buf(a_q8_d_buf_, d_bytes); !st) return st;
            std::lock_guard<std::mutex> lock(queue_mutex_);
            cached_a_q8_src_ = VK_NULL_HANDLE;
            cached_a_q8_elems_ = 0;
        }
        const auto* av = dynamic_cast<const VulkanBuffer*>(&a);
        const VkBuffer vk_a = av ? av->vk_buffer() : VK_NULL_HANDLE;
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            if (vk_a != VK_NULL_HANDLE && cached_a_q8_src_ == vk_a && cached_a_q8_elems_ == elems) {
                return Status::ok();
            }
        }
        if (Status qst = quantize_buf_q8_1(a, elems, a_q8_buf_, a_q8_d_buf_); !qst) return qst;
        std::lock_guard<std::mutex> lock(queue_mutex_);
        cached_a_q8_src_ = vk_a;
        cached_a_q8_elems_ = elems;
        return Status::ok();
    }

    template <typename Map, typename Key>
    StatusOr<const PipelineBundle*> get_or_create_cached_pipe(
        Map& cache, Key key, const uint32_t* spv, std::size_t spv_words,
        uint32_t num_bindings, uint32_t push_size,
        std::initializer_list<std::pair<uint32_t, uint32_t>> spec_consts) {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (auto it = cache.find(key); it != cache.end()) return &it->second;
        PipelineBundle pb{};
        Status st = create_pipeline(spv, spv_words, num_bindings, push_size, pb, gemv_sg_, spec_consts);
        if (!st) return st;
        auto [it, _] = cache.emplace(key, pb);
        return &it->second;
    }

    StatusOr<const PipelineBundle*> get_or_create_moe_gu_pipe(uint32_t g_dt, uint32_t u_dt) {
        const uint64_t key = (static_cast<uint64_t>(g_dt) << 32u) | u_dt;
        return get_or_create_cached_pipe(
            moe_gu_quant_pipes_, key, spirv::moe_gate_up_act_quant_spv, spirv::moe_gate_up_act_quant_spv_words,
            6, 28, {{1u, gemv_sg_}, {2u, g_dt}, {3u, u_dt}, {4u, moe_quant_wg_y()}});
    }

    StatusOr<const PipelineBundle*> get_or_create_moe_dn_pipe(uint32_t d_dt) {
        return get_or_create_cached_pipe(
            moe_dn_quant_pipes_, d_dt, spirv::moe_down_reduce_quant_spv, spirv::moe_down_reduce_quant_spv_words,
            6, 24, {{1u, gemv_sg_}, {2u, d_dt}, {4u, moe_quant_wg_y()}});
    }

    StatusOr<const PipelineBundle*> get_or_create_moe_gu_dp4a_pipe(uint32_t g_dt, uint32_t u_dt) {
        const uint64_t key = (static_cast<uint64_t>(g_dt) << 32u) | u_dt;
        return get_or_create_cached_pipe(
            moe_gu_dp4a_pipes_, key, spirv::moe_gate_up_act_dp4a_spv, spirv::moe_gate_up_act_dp4a_spv_words,
            7, 28, {{1u, gemv_sg_}, {2u, g_dt}, {3u, u_dt}, {4u, moe_quant_wg_y()}});
    }

    StatusOr<const PipelineBundle*> get_or_create_moe_dn_dp4a_pipe(uint32_t d_dt) {
        return get_or_create_cached_pipe(
            moe_dn_dp4a_pipes_, d_dt, spirv::moe_down_reduce_dp4a_spv, spirv::moe_down_reduce_dp4a_spv_words,
            7, 24, {{1u, gemv_sg_}, {2u, d_dt}, {4u, moe_quant_wg_y()}});
    }

    StatusOr<const PipelineBundle*> get_or_create_moe_gu_grp_dp4a_pipe(uint32_t g_dt, uint32_t u_dt) {
        const uint64_t key = (static_cast<uint64_t>(g_dt) << 32u) | u_dt;
        return get_or_create_cached_pipe(
            moe_gu_grp_dp4a_pipes_, key, spirv::moe_gate_up_grouped_dp4a_spv, spirv::moe_gate_up_grouped_dp4a_spv_words,
            7, 24, {{1u, gemv_sg_}, {2u, g_dt}, {3u, u_dt}, {4u, moe_quant_wg_y()}});
    }

    StatusOr<const PipelineBundle*> get_or_create_moe_dn_grp_dp4a_pipe(uint32_t d_dt) {
        return get_or_create_cached_pipe(
            moe_dn_grp_dp4a_pipes_, d_dt, spirv::moe_down_grouped_dp4a_spv, spirv::moe_down_grouped_dp4a_spv_words,
            7, 12, {{1u, gemv_sg_}, {2u, d_dt}, {4u, moe_quant_wg_y()}});
    }
    bool has_moe_nvfp4_ = false;
    bool has_moe_quant_ = false;
    bool has_moe_grouped_ = false;
    BufferPtr moe_top_ids_;
    BufferPtr moe_top_w_;
    BufferPtr moe_act_;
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

VulkanBuffer::~VulkanBuffer() {
    if (buf_ != VK_NULL_HANDLE || mem_ != VK_NULL_HANDLE) {
        dev_.release_buffer(VkAllocHandle{
            .buf = buf_,
            .mem = mem_,
            .alloc_size = alloc_size_,
            .domain = domain_,
            .mapped = mapped_,
            .poolable = poolable_,
        });
        buf_ = VK_NULL_HANDLE;
        mem_ = VK_NULL_HANDLE;
        mapped_ = nullptr;
    }
}

Device& VulkanBuffer::device() const noexcept { return dev_; }
Device& VulkanStream::device() const noexcept { return dev_; }
Status VulkanStream::synchronize() { return dev_.synchronize(); }

class VulkanBackend final : public Backend {
public:
    ~VulkanBackend() override {
        devices_.clear();
        if (instance_ != VK_NULL_HANDLE) {
            vkDestroyInstance(instance_, nullptr);
        }
    }

    std::string name() const override { return "vulkan"; }
    std::string version() const override { return SI_VERSION_STRING; }

    Status initialize() override {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "Smoothinfer";
        app.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
        app.pEngineName = "Smoothinfer";
        app.engineVersion = VK_MAKE_VERSION(0, 1, 0);
        uint32_t inst_ver = VK_API_VERSION_1_2;
        if (auto enum_ver = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
                vkGetInstanceProcAddr(nullptr, "vkEnumerateInstanceVersion"))) {
            uint32_t v = 0;
            if (enum_ver(&v) == VK_SUCCESS && v >= VK_API_VERSION_1_3) {
                inst_ver = VK_API_VERSION_1_3;
            }
        }
        app.apiVersion = inst_ver;

        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;

        VkResult r = vkCreateInstance(&ici, nullptr, &instance_);
        if (r != VK_SUCCESS) {
            return Status::device_error("vkCreateInstance failed: " + vk_result_str(r));
        }

        uint32_t count = 0;
        r = vkEnumeratePhysicalDevices(instance_, &count, nullptr);
        if (r != VK_SUCCESS || count == 0) {
            return Status::not_found("No Vulkan physical devices found");
        }

        std::vector<VkPhysicalDevice> phys_devs(count);
        vkEnumeratePhysicalDevices(instance_, &count, phys_devs.data());

        const char* allow_cpu_env = std::getenv("SMOOTHINFER_VK_ALLOW_CPU");
        const bool allow_cpu = allow_cpu_env && std::strcmp(allow_cpu_env, "1") == 0;

        uint32_t dev_idx = 0;
        for (VkPhysicalDevice phys : phys_devs) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(phys, &props);
            if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU && !allow_cpu) {
                continue;
            }
            auto dev = std::make_unique<VulkanDevice>(instance_, phys, dev_idx);
            if (dev->init()) {
                devices_.push_back(std::move(dev));
                ++dev_idx;
            }
        }

        if (devices_.empty()) {
            return Status::not_found("No usable Vulkan GPU devices found");
        }
        return Status::ok();
    }

    std::vector<Device*> devices() override {
        std::vector<Device*> out;
        out.reserve(devices_.size());
        for (auto& d : devices_) out.push_back(d.get());
        return out;
    }

private:
    VkInstance instance_ = VK_NULL_HANDLE;
    std::vector<std::unique_ptr<VulkanDevice>> devices_;
};

} // namespace

} // namespace si::vk

extern "C" {

si::Backend* si_create_backend(uint32_t* out_abi_version) {
    if (out_abi_version) *out_abi_version = SI_HAL_ABI_VERSION;
    return new si::vk::VulkanBackend();
}

void si_destroy_backend(si::Backend* backend) {
    delete backend;
}

} // extern "C"
