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
#include "vulkan_device.h"

// Embedded SPIR-V shaders generated at build time by glslc + EmbedSpirv.cmake.
#include "add_rmsnorm_spv.hpp"
#include "add_spv.hpp"
#include "argmax_spv.hpp"
#include "attention_prefill_spv.hpp"
#include "attention_prefill_qs_spv.hpp"
#include "attention_prefill_wmma_spv.hpp"
#include "attention_prefill_wmma_hd512_spv.hpp"
#include "attention_prefill_wmma_i8_spv.hpp"
#include "attention_prefill_wmma_i8_hi_spv.hpp"
#include "attention_reduce_spv.hpp"
#include "attention_splitk_gqa_spv.hpp"
#include "attention_splitk_gqa_dp4a_spv.hpp"
#include "attention_splitk_spv.hpp"
#include "attention_spv.hpp"
#include "embedding_spv.hpp"
#include "f32_to_f16_spv.hpp"
#include "f32_to_q8_1_spv.hpp"
#include "f32_to_w8a8_i8_spv.hpp"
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
#include "gemm_w8a8_dp4a_spv.hpp"
#include "gemm_w8a8_wmma_spv.hpp"
#include "gemm_quant_k_dp4a_spv.hpp"
#include "gemm_quant_q8_0_spv.hpp"
#include "gemm_quant_qkv_q4_k_spv.hpp"
#include "gemm_quant_qkv_q8_0_spv.hpp"
#include "gemm_quant_spv.hpp"
#include "gemm_quant_wmma_spv.hpp"
#include "gemm_quant_nvfp4_wmma_spv.hpp"
#include "gemm_dense_gemv_spv.hpp"
#include "gemm_spv.hpp"
#include "attention_kpc_splitk_spv.hpp"
#include "attention_kpc_splitk_dp4a_spv.hpp"
#include "attention_kpc_prefill_spv.hpp"
#include "kv_store_spv.hpp"
#include "kv_store_kpc_k_spv.hpp"
#include "kv_store_kpc_v_spv.hpp"
#include "rht_heads_spv.hpp"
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
#include "moe_gate_up_grouped_nvfp4_wmma_spv.hpp"
#include "moe_down_grouped_nvfp4_wmma_spv.hpp"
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

} // namespace

std::string vk_result_str(VkResult r) {
    return "VkResult(" + std::to_string(static_cast<int>(r)) + ")";
}

struct VulkanDevice::InitCaps {
    std::vector<const char*> enabled_exts;
    VkPhysicalDeviceVulkan11Features vk11_q{};
    VkPhysicalDeviceVulkan12Features vk12_q{};
    bool dev_vk13 = false;
    bool is_intel_gpu = false;
    bool has_sg_shuffle = false;
    bool enable_sg_ctrl = false;
    bool enable_coop = false;
    bool want_push_desc = false;
    uint32_t attn_sg = 0u;
    uint32_t max_smem_bytes = 0u;
};

void VulkanDevice::reset_scratch_buffers() noexcept {
    iq_lut_buf_.reset();
    argmax_buf_.reset();
    a_f16_buf_.reset();
    a_q8_buf_.reset();
    a_q8_d_buf_.reset();
    attn_po_buf_.reset();
    attn_ml_buf_.reset();
    rht_q_buf_.reset();
    moe_top_ids_.reset();
    moe_top_w_.reset();
    moe_act_.reset();
    moe_act_f16_.reset();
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
}

VulkanDevice::~VulkanDevice() {
    if (device_ != VK_NULL_HANDLE) {
        reset_scratch_buffers();
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            (void)flush_batch_locked();
            destroy_pooled_buffers_locked();
        }
        vkDeviceWaitIdle(device_);
        for (PipelineBundle* pb : created_pipelines_) destroy_pipeline(*pb);
        created_pipelines_.clear();
        moe_gu_quant_pipes_.clear();
        moe_dn_quant_pipes_.clear();
        moe_gu_dp4a_pipes_.clear();
        moe_dn_dp4a_pipes_.clear();
        moe_gu_grp_dp4a_pipes_.clear();
        moe_dn_grp_dp4a_pipes_.clear();
        attn_dp4a_pipes_.clear();
        attn_wmma_i8_pipes_.clear();
        if (pipe_cache_ != VK_NULL_HANDLE) vkDestroyPipelineCache(device_, pipe_cache_, nullptr);
        if (fence_ != VK_NULL_HANDLE) vkDestroyFence(device_, fence_, nullptr);
        if (desc_pool_ != VK_NULL_HANDLE) vkDestroyDescriptorPool(device_, desc_pool_, nullptr);
        if (cmd_pool_ != VK_NULL_HANDLE) vkDestroyCommandPool(device_, cmd_pool_, nullptr);
        vkDestroyDevice(device_, nullptr);
    }
}

Status VulkanDevice::select_compute_queue_family() {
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
    return Status::ok();
}

void VulkanDevice::probe_capabilities_and_extensions(const VkPhysicalDeviceProperties& props, InitCaps& caps) {
    // Enumerate extensions for DMA-BUF and Cooperative Matrix (WMMA) support.
    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> exts(ext_count);
    vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ext_count, exts.data());
    std::unordered_set<std::string> avail_exts;
    for (const auto& e : exts) avail_exts.insert(e.extensionName);

    const bool has_ext_mem_fd = avail_exts.count(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) > 0;
    const bool has_dmabuf = avail_exts.count(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME) > 0;
    if (has_ext_mem_fd) caps.enabled_exts.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    if (has_dmabuf) caps.enabled_exts.push_back(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
    supports_dmabuf_ = has_ext_mem_fd && has_dmabuf;

    caps.dev_vk13 = (props.apiVersion >= VK_API_VERSION_1_3);
    const bool has_coop_ext = caps.dev_vk13 && (avail_exts.count(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) > 0);

    // Query Vulkan 1.1 / 1.2 / 1.3 + Cooperative Matrix features, Subgroup Size Control, and DP4A properties.
    VkPhysicalDeviceShaderIntegerDotProductProperties dot_props{};
    dot_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES;
    VkPhysicalDeviceSubgroupSizeControlProperties sg_ctrl_props{};
    sg_ctrl_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
    sg_ctrl_props.pNext = &dot_props;
    VkPhysicalDeviceSubgroupProperties sg_props{};
    sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    sg_props.pNext = caps.dev_vk13 ? static_cast<void*>(&sg_ctrl_props) : nullptr;
    VkPhysicalDeviceProperties2 sg_props2{};
    sg_props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    sg_props2.pNext = &sg_props;
    vkGetPhysicalDeviceProperties2(phys_, &sg_props2);

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop_feat_q{};
    coop_feat_q.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    VkPhysicalDeviceVulkan13Features vk13_q{};
    vk13_q.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    vk13_q.pNext = has_coop_ext ? &coop_feat_q : nullptr;
    caps.vk12_q.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    caps.vk12_q.pNext = caps.dev_vk13 ? static_cast<void*>(&vk13_q) : nullptr;
    caps.vk11_q.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    caps.vk11_q.pNext = &caps.vk12_q;
    VkPhysicalDeviceFeatures2 feat2_q{};
    feat2_q.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    feat2_q.pNext = &caps.vk11_q;
    vkGetPhysicalDeviceFeatures2(phys_, &feat2_q);

    const bool has_sg_ctrl = !env_flag_enabled("SI_VK_DISABLE_FAST_SG") && caps.dev_vk13 &&
                             (vk13_q.subgroupSizeControl == VK_TRUE) &&
                             (vk13_q.computeFullSubgroups == VK_TRUE) &&
                             ((sg_ctrl_props.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u);
    auto sg_supported = [&](uint32_t sg) -> bool {
        return has_sg_ctrl && sg_ctrl_props.minSubgroupSize <= sg && sg_ctrl_props.maxSubgroupSize >= sg;
    };
    has_subgroup_size_32_ = sg_supported(32u);
    caps.is_intel_gpu = (props.vendorID == 0x8086);
    const bool is_intel_dgpu = caps.is_intel_gpu && (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);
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
    } else if (caps.is_intel_gpu) {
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
    caps.attn_sg = picked_attn_sg;
    caps.max_smem_bytes = props.limits.maxComputeSharedMemorySize;
    has_attn_prefill_ = (caps.max_smem_bytes >= 24576u);

    bool enable_coop = false;
    bool enable_coop_s8 = false;
    bool enable_coop_u8 = false;
    if (has_coop_ext && coop_feat_q.cooperativeMatrix == VK_TRUE &&
        caps.vk12_q.shaderFloat16 == VK_TRUE && caps.vk11_q.storageBuffer16BitAccess == VK_TRUE &&
        caps.vk12_q.vulkanMemoryModel == VK_TRUE && has_subgroup_size_32_ && caps.max_smem_bytes >= 32768u) {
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
                            p.scope == VK_SCOPE_SUBGROUP_KHR) {
                            if (p.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                p.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                p.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                p.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR) {
                                enable_coop = true;
                            }
                            if (p.AType == VK_COMPONENT_TYPE_SINT8_KHR &&
                                p.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                                p.CType == VK_COMPONENT_TYPE_SINT32_KHR &&
                                p.ResultType == VK_COMPONENT_TYPE_SINT32_KHR) {
                                enable_coop_s8 = true;
                            }
                            if (p.AType == VK_COMPONENT_TYPE_UINT8_KHR &&
                                p.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                                p.CType == VK_COMPONENT_TYPE_SINT32_KHR &&
                                p.ResultType == VK_COMPONENT_TYPE_SINT32_KHR) {
                                enable_coop_u8 = true;
                            }
                        }
                    }
                }
            }
        }
    }
    if (env_flag_enabled("SI_VK_DISABLE_WMMA")) {
        enable_coop = false;
        enable_coop_s8 = false;
        enable_coop_u8 = false;
    }
    if (enable_coop || (enable_coop_s8 && enable_coop_u8)) {
        caps.enabled_exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    }
    caps.enable_coop = enable_coop || (enable_coop_s8 && enable_coop_u8);
    has_wmma_f16_ = enable_coop;
    has_wmma_i8_  = enable_coop_s8 && enable_coop_u8 && (caps.vk12_q.shaderInt8 == VK_TRUE);
    has_fp16_storage_ = (caps.vk12_q.shaderFloat16 == VK_TRUE) && (caps.vk11_q.storageBuffer16BitAccess == VK_TRUE);
    has_fp16_mrow_ = has_fast_sg_gemv_ && has_fp16_storage_;
    caps.has_sg_shuffle = ((sg_props.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0u);
    has_dp4a_q8_ = !env_flag_enabled("SI_VK_DISABLE_DP4A") && has_fast_sg_gemv_ && caps.dev_vk13 &&
                   (vk13_q.shaderIntegerDotProduct == VK_TRUE) &&
                   (dot_props.integerDotProduct4x8BitPackedSignedAccelerated == VK_TRUE) &&
                   caps.has_sg_shuffle;
    caps.want_push_desc = (avail_exts.count(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) > 0);
    if (caps.want_push_desc) {
        caps.enabled_exts.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    }
    caps.enable_sg_ctrl = has_sg_ctrl && (has_subgroup_size_32_ || has_fast_sg_gemv_ || caps.attn_sg > 0u);
}

Status VulkanDevice::create_logical_device_and_pools(const InitCaps& caps) {
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop_feat_en{};
    coop_feat_en.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    coop_feat_en.cooperativeMatrix = caps.enable_coop ? VK_TRUE : VK_FALSE;

    VkPhysicalDeviceVulkan13Features vk13_en{};
    vk13_en.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    vk13_en.subgroupSizeControl = caps.enable_sg_ctrl ? VK_TRUE : VK_FALSE;
    vk13_en.computeFullSubgroups = caps.enable_sg_ctrl ? VK_TRUE : VK_FALSE;
    vk13_en.shaderIntegerDotProduct = has_dp4a_q8_ ? VK_TRUE : VK_FALSE;
    vk13_en.pNext = caps.enable_coop ? &coop_feat_en : nullptr;

    VkPhysicalDeviceVulkan12Features vk12_en{};
    vk12_en.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    vk12_en.shaderFloat16 = caps.vk12_q.shaderFloat16;
    vk12_en.shaderInt8 = caps.vk12_q.shaderInt8;
    vk12_en.storageBuffer8BitAccess = caps.vk12_q.storageBuffer8BitAccess;
    vk12_en.vulkanMemoryModel = caps.vk12_q.vulkanMemoryModel;
    vk12_en.vulkanMemoryModelDeviceScope = caps.vk12_q.vulkanMemoryModelDeviceScope;
    vk12_en.pNext = caps.dev_vk13 ? static_cast<void*>(&vk13_en) : nullptr;

    VkPhysicalDeviceVulkan11Features vk11_en{};
    vk11_en.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    vk11_en.storageBuffer16BitAccess = caps.vk11_q.storageBuffer16BitAccess;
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
    dci.enabledExtensionCount = static_cast<uint32_t>(caps.enabled_exts.size());
    dci.ppEnabledExtensionNames = caps.enabled_exts.data();

    VkResult r = vkCreateDevice(phys_, &dci, nullptr, &device_);
    if (r != VK_SUCCESS) {
        return Status::device_error("vkCreateDevice failed: " + vk_result_str(r));
    }

    vkGetDeviceQueue(device_, queue_family_, 0, &queue_);

    if (caps.want_push_desc) {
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
    return Status::ok();
}

Status VulkanDevice::init_core_pipelines(uint32_t w32) {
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
    return Status::ok();
}

Status VulkanDevice::upload_iq_lut() {
    // Upload read-only 33.9 KiB GGML IQ1/IQ2/IQ3 grid LUT buffer once for native GPU decoding.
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
    return Status::ok();
}

void VulkanDevice::populate_device_info(const VkPhysicalDeviceProperties& props,
                                        const VkPhysicalDeviceDriverProperties& driver_props,
                                        const InitCaps& caps) {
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
        // Reserve UMA GTT/VRAM headroom for page tables, command buffers, and desktop compositor
        // so large models cleanly spill to CPU instead of hitting kernel amdgpu_gem_va_ioctl ENOMEM.
        const uint64_t reserve = (info_.mem_total_bytes >= (4ULL << 30))
            ? std::max<uint64_t>(1ULL << 30, (info_.mem_total_bytes * 15ULL) / 100ULL)
            : std::min<uint64_t>(info_.mem_total_bytes / 4ULL, 256ULL << 20);
        uma_safe_cap_bytes_ = (info_.mem_total_bytes > reserve) ? (info_.mem_total_bytes - reserve) : info_.mem_total_bytes;
        info_.mem_avail_bytes = uma_safe_cap_bytes_;
    } else {
        info_.mem_total_bytes = dev_local_mem > 0 ? dev_local_mem : max_heap;
        uma_safe_cap_bytes_ = 0;
        info_.mem_avail_bytes = info_.mem_total_bytes;
    }

    info_.unified_memory = (info_.kind == DeviceKind::IntegratedGpu || info_.kind == DeviceKind::Cpu);
    info_.supports_dmabuf = supports_dmabuf_;
    info_.coherent_host_group_id = info_.unified_memory ? 1u : 0u;
    info_.supported_ops = OpBit::CoreM0 | OpBit::MoeRoute;
    info_.supported_quants = QuantBit::F32 | QuantBit::F16 | QuantBit::BF16 |
                             QuantBit::FP8_E4M3 | QuantBit::I8 | QuantBit::MXFP4 | QuantBit::MXFP8 |
                             QuantBit::NVFP4 | QuantBit::NVFP4_SPLIT | QuantBit::AllGgml;
    if (has_dp4a_q8_ && pipe_gemm_w8a8_dp4a_[0].pipeline != VK_NULL_HANDLE) {
        info_.supported_quants |= QuantBit::W8A8_NATIVE;
    }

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
                  gemv_sg_, (caps.attn_sg > 0u) ? caps.attn_sg : 32u, caps.max_smem_bytes / 1024u);
    info_.extra_info = extra;
}

Status VulkanDevice::init() {
    VkPhysicalDeviceDriverProperties driver_props{};
    driver_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &driver_props;
    vkGetPhysicalDeviceProperties2(phys_, &props2);
    const VkPhysicalDeviceProperties& props = props2.properties;

    vkGetPhysicalDeviceMemoryProperties(phys_, &mem_props_);

    Status st;
    if (!(st = select_compute_queue_family())) return st;

    InitCaps caps{};
    probe_capabilities_and_extensions(props, caps);
    if (!(st = create_logical_device_and_pools(caps))) return st;

    // Build compute pipelines (using Wave32 subgroupSizeControl & WMMA where supported).
    const uint32_t w32 = has_subgroup_size_32_ ? 32u : 0u;
    if (!(st = init_core_pipelines(w32))) return st;
    if (!(st = init_gemm_pipelines(w32, caps.is_intel_gpu))) return st;
    if (!(st = init_attention_pipelines(w32, caps.attn_sg, caps.max_smem_bytes, caps.is_intel_gpu))) return st;
    if (!(st = init_hc_gdn_moe_pipelines(w32, caps.attn_sg, caps.has_sg_shuffle, caps.is_intel_gpu))) return st;

    populate_device_info(props, driver_props, caps);
    return upload_iq_lut();
}

uint64_t VulkanDevice::query_free_mem_bytes() const noexcept {
    const uint64_t cap = (info_.kind == DeviceKind::IntegratedGpu && uma_safe_cap_bytes_ > 0u)
        ? uma_safe_cap_bytes_
        : info_.mem_avail_bytes;
    const uint64_t used = allocated_bytes_.load(std::memory_order_relaxed);
    return (cap > used) ? (cap - used) : 0u;
}

StatusOr<BufferPtr> VulkanDevice::allocate(std::size_t bytes, MemDomain domain) {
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

    if (info_.kind == DeviceKind::IntegratedGpu && uma_safe_cap_bytes_ > 0u) {
        const uint64_t used_now = allocated_bytes_.load(std::memory_order_relaxed);
        const uint64_t hard_cap = (info_.mem_total_bytes > (128ULL << 20))
            ? (info_.mem_total_bytes - (128ULL << 20)) : info_.mem_total_bytes;
        if ((vk_alloc_size > (16ULL << 20) && used_now + vk_alloc_size > uma_safe_cap_bytes_) ||
            (used_now + vk_alloc_size > hard_cap)) {
            vkDestroyBuffer(device_, buf, nullptr);
            return Status::out_of_memory(info_.id + " UMA safe GTT/VRAM budget exceeded");
        }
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

    allocated_bytes_.fetch_add(vk_alloc_size, std::memory_order_relaxed);
    return BufferPtr(std::make_shared<VulkanBuffer>(
        *this, device_, buf, mem, bytes, vk_alloc_size, domain, mapped,
        want_dmabuf, poolable, get_memory_fd_fn_));
}

StatusOr<BufferPtr> VulkanDevice::import_dmabuf(int dmabuf_fd, std::size_t bytes) {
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

    allocated_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    return BufferPtr(std::make_shared<VulkanBuffer>(
        *this, device_, buf, mem, bytes, bytes, MemDomain::DmaBuf, mapped,
        false, false, get_memory_fd_fn_));
}

void VulkanDevice::release_buffer(VkAllocHandle h) noexcept {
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

Status VulkanDevice::copy_to_device(Buffer& dst, std::size_t dst_offset,
                      const void* src, std::size_t bytes) {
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

Status VulkanDevice::copy_from_device(void* dst, const Buffer& src, std::size_t src_offset,
                        std::size_t bytes) {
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

Status VulkanDevice::copy_buffer(Stream&, const Buffer& src, std::size_t src_offset,
                   Buffer& dst, std::size_t dst_offset, std::size_t bytes) {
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

Status VulkanDevice::synchronize() {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    if (recording_) {
        return flush_batch_locked();
    }
    return Status::ok();
}

Status VulkanDevice::op_add(Stream&, const Buffer& a, const Buffer& b, Buffer& y,
              const AddParams& p) {
    if (p.count == 0) return Status::ok();
    struct Push { uint32_t count; } pc{p.count};
    const uint32_t gx = (p.count + 255u) / 256u;
    return dispatch_compute(pipe_add_, {&a, &b, &y}, &pc, sizeof(pc), gx, 1, 1, 1u << 2);
}

Status VulkanDevice::op_add_rmsnorm(Stream&, const Buffer& a, const Buffer& b, const Buffer& w,
                      Buffer& h_out, Buffer& y_norm, const RmsNormParams& p) {
    if (p.rows == 0 || p.cols == 0) return Status::ok();
    struct Push { uint32_t rows; uint32_t cols; float eps; uint32_t add_one; } pc{
        p.rows, p.cols, p.eps, p.add_one ? 1u : 0u};
    return dispatch_compute(pipe_add_rmsnorm_, {&a, &b, &w, &h_out, &y_norm},
                            &pc, sizeof(pc), p.rows, 1, 1, (1u << 3) | (1u << 4));
}

StatusOr<int32_t> VulkanDevice::op_argmax(Stream&, const Buffer& x, uint32_t count) {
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

StatusOr<std::vector<int32_t>> VulkanDevice::op_argmax_rows(Stream&, const Buffer& x,
                                              uint32_t rows, uint32_t cols) {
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

Status VulkanDevice::op_silu_mul(Stream&, const Buffer& gate, const Buffer& up, Buffer& y,
                   const SiluMulParams& p) {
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

Status VulkanDevice::op_rmsnorm(Stream&, const Buffer& x, const Buffer& w, Buffer& y,
                  const RmsNormParams& p) {
    if (p.rows == 0 || p.cols == 0) return Status::ok();
    struct Push { uint32_t rows; uint32_t cols; float eps; uint32_t add_one; } pc{
        p.rows, p.cols, p.eps, p.add_one ? 1u : 0u};
    return dispatch_compute(pipe_rmsnorm_, {&x, &w, &y}, &pc, sizeof(pc), p.rows, 1, 1, 1u << 2);
}

Status VulkanDevice::op_softmax(Stream&, const Buffer& x, Buffer& y,
                  const SoftmaxParams& p) {
    if (p.rows == 0 || p.cols == 0) return Status::ok();
    struct Push { uint32_t rows; uint32_t cols; } pc{p.rows, p.cols};
    return dispatch_compute(pipe_softmax_, {&x, &y}, &pc, sizeof(pc), p.rows, 1, 1, 1u << 1);
}

Status VulkanDevice::op_rope(Stream&, const Buffer& x, Buffer& y, const RopeParams& p) {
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

Status VulkanDevice::op_embedding(Stream&, const Buffer& table, const Buffer& token_ids,
                    Buffer& out, const EmbeddingParams& p) {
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

Status VulkanDevice::op_scale_add(Stream&, const Buffer& x, Buffer& y,
                    const ScaleAddParams& p) {
    if (p.count == 0) return Status::ok();
    struct Push { uint32_t count; uint32_t cols; float scale; uint32_t mode; } pc{p.count, 0u, p.scale, 0u};
    const uint32_t gx = (p.count + 255u) / 256u;
    return dispatch_compute(pipe_scale_bias_add_, {&x, &y}, &pc, sizeof(pc), gx, 1, 1, 1u << 1);
}

Status VulkanDevice::op_bias_add(Stream&, const Buffer& bias, Buffer& y,
                   const BiasAddParams& p) {
    const uint32_t total = p.rows * p.cols;
    if (total == 0) return Status::ok();
    struct Push { uint32_t count; uint32_t cols; float scale; uint32_t mode; } pc{total, p.cols, 1.0f, 1u};
    const uint32_t gx = (total + 255u) / 256u;
    return dispatch_compute(pipe_scale_bias_add_, {&bias, &y}, &pc, sizeof(pc), gx, 1, 1, 1u << 1);
}

uint32_t VulkanDevice::find_memory_type(uint32_t type_filter, VkMemoryPropertyFlags required) const noexcept {
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if ((type_filter & (1u << i)) &&
            (mem_props_.memoryTypes[i].propertyFlags & required) == required) {
            return i;
        }
    }
    return UINT32_MAX;
}

Status VulkanDevice::create_pipeline(const uint32_t* code, std::size_t words,
                       uint32_t num_bindings, uint32_t push_size,
                       PipelineBundle& out, uint32_t req_subgroup_size,
                       std::initializer_list<std::pair<uint32_t, uint32_t>> spec_consts) {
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
        destroy_pipeline(out);
        return Status::device_error("vkCreatePipelineLayout failed: " + vk_result_str(r));
    }

    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = words * sizeof(uint32_t);
    smci.pCode = code;
    VkShaderModule mod = VK_NULL_HANDLE;
    r = vkCreateShaderModule(device_, &smci, nullptr, &mod);
    if (r != VK_SUCCESS) {
        destroy_pipeline(out);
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
        destroy_pipeline(out);
        return Status::device_error("vkCreateComputePipelines failed: " + vk_result_str(r));
    }
    created_pipelines_.push_back(&out);
    return Status::ok();
}

void VulkanDevice::destroy_pipeline(PipelineBundle& p) {
    if (p.pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device_, p.pipeline, nullptr);
    if (p.layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device_, p.layout, nullptr);
    if (p.dsl != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device_, p.dsl, nullptr);
    p = {};
}

void VulkanDevice::destroy_handle_locked(const VkAllocHandle& h) noexcept {
    if (h.mapped) vkUnmapMemory(device_, h.mem);
    if (h.buf != VK_NULL_HANDLE) vkDestroyBuffer(device_, h.buf, nullptr);
    if (h.mem != VK_NULL_HANDLE) {
        vkFreeMemory(device_, h.mem, nullptr);
        uint64_t cur = allocated_bytes_.load(std::memory_order_relaxed);
        while (cur > 0u) {
            const uint64_t next = (cur > h.alloc_size) ? (cur - h.alloc_size) : 0u;
            if (allocated_bytes_.compare_exchange_weak(cur, next, std::memory_order_relaxed)) break;
        }
    }
}

void VulkanDevice::recycle_or_destroy_locked(const VkAllocHandle& h) noexcept {
    if (h.poolable && free_pool_bytes_ + h.alloc_size <= kMaxFreePoolBytes) {
        free_pool_[pool_key(h.alloc_size, h.domain)].push_back(h);
        free_pool_bytes_ += h.alloc_size;
    } else {
        destroy_handle_locked(h);
    }
}

void VulkanDevice::destroy_pooled_buffers_locked() noexcept {
    for (const auto& h : pending_retire_) destroy_handle_locked(h);
    pending_retire_.clear();
    pending_retire_bytes_ = 0;
    for (auto& [_, vec] : free_pool_) {
        for (const auto& h : vec) destroy_handle_locked(h);
    }
    free_pool_.clear();
    free_pool_bytes_ = 0;
}

void VulkanDevice::finish_batch_cleanup_locked() noexcept {
    // Bulk-reset all transient descriptor sets in O(1) (skipped when using push descriptors!)
    if (!has_push_desc_) vkResetDescriptorPool(device_, desc_pool_, 0);
    for (const auto& h : pending_retire_) {
        recycle_or_destroy_locked(h);
    }
    pending_retire_.clear();
    pending_retire_bytes_ = 0;
}

Status VulkanDevice::begin_batch_locked() {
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

Status VulkanDevice::flush_batch_locked() {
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
        finish_batch_cleanup_locked();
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

    finish_batch_cleanup_locked();

    return r == VK_SUCCESS ? Status::ok()
                           : Status::device_error("Vulkan batch submit/wait failed: " + vk_result_str(r));
}

Status VulkanDevice::copy_buffer_cmd(const VulkanBuffer& src, std::size_t src_off,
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

Status VulkanDevice::dispatch_compute(const PipelineBundle& pipe,
                        const std::vector<const Buffer*>& buffers,
                        const void* push_data, uint32_t push_size,
                        uint32_t gx, uint32_t gy, uint32_t gz,
                        uint32_t write_mask,
                        uint64_t work_units,
                        const Buffer* indirect_buf,
                        VkDeviceSize indirect_offset) {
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

Status VulkanDevice::create_vk_buffer(std::size_t size, bool want_dmabuf, VkBuffer& out_buf, const char* err_ctx) const {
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

Status VulkanDevice::init_gemm_pipelines(uint32_t w32, bool is_intel_gpu) {
    Status st;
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
        if (!(st = create_pipeline(spirv::gemm_quant_nvfp4_spv, spirv::gemm_quant_nvfp4_spv_words, 3, 24, pipe_gemm_quant_nvfp4_, gemv_sg_, {{1u, gemv_sg_}, {2u, 0u}}))) return st;
        if (!(st = create_pipeline(spirv::gemm_quant_nvfp4_spv, spirv::gemm_quant_nvfp4_spv_words, 3, 24, pipe_gemm_quant_nvfp4_split_, gemv_sg_, {{1u, gemv_sg_}, {2u, 1u}}))) return st;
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

                // Stage 3: Native SmoothQuant W8A8 DP4A pipelines (pure int32 K-loop + F32[N] row scales).
                bool w8a8_ok = create_pipeline(spirv::f32_to_w8a8_i8_spv, spirv::f32_to_w8a8_i8_spv_words,
                                               3, 16, pipe_f32_to_w8a8_i8_).is_ok();
                for (uint32_t di = 0u; di < 8u && w8a8_ok; ++di) {
                    const uint32_t cols_sg = (di == 0u) ? 2u : 4u;
                    w8a8_ok = create_pipeline(spirv::gemm_w8a8_dp4a_spv, spirv::gemm_w8a8_dp4a_spv_words,
                                              5, 28, pipe_gemm_w8a8_dp4a_[di], mrow_sg_,
                                              {{0u, kDp4aM[di]}, {1u, mrow_sg_}, {2u, cols_sg}, {4u, wg_y}}).is_ok();
                }
                if (w8a8_ok && has_wmma_i8_) {
                    const bool ok64 = create_pipeline(spirv::gemm_w8a8_wmma_spv, spirv::gemm_w8a8_wmma_spv_words,
                                                      5, 28, pipe_gemm_w8a8_wmma_[0], 32u, {{0u, 64u}}).is_ok();
                    const bool ok128 = create_pipeline(spirv::gemm_w8a8_wmma_spv, spirv::gemm_w8a8_wmma_spv_words,
                                                       5, 28, pipe_gemm_w8a8_wmma_[1], 32u, {{0u, 128u}}).is_ok();
                    if (!ok64 || !ok128) {
                        destroy_pipeline(pipe_gemm_w8a8_wmma_[0]);
                        destroy_pipeline(pipe_gemm_w8a8_wmma_[1]);
                    }
                }
                if (w8a8_ok) {
                    info_.supported_quants |= QuantBit::W8A8_NATIVE;
                } else {
                    destroy_pipeline(pipe_f32_to_w8a8_i8_);
                    for (auto& pb : pipe_gemm_w8a8_dp4a_) destroy_pipeline(pb);
    for (auto& pb : pipe_gemm_w8a8_wmma_) destroy_pipeline(pb);
                }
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
            for (uint32_t m_spec = 2u; m_spec <= 8u && has_fp16_mrow_; ++m_spec) {
                if (!create_pipeline(spirv::gemm_quant_nvfp4_mrow_spv, spirv::gemm_quant_nvfp4_mrow_spv_words,
                                     3, 24, pipe_gemm_quant_nvfp4_mrow_[m_spec - 2u], mrow_sg_,
                                     {{0u, m_spec}, {1u, mrow_sg_}, {2u, 0u}}) ||
                    !create_pipeline(spirv::gemm_quant_nvfp4_mrow_spv, spirv::gemm_quant_nvfp4_mrow_spv_words,
                                     3, 24, pipe_gemm_quant_nvfp4_split_mrow_[m_spec - 2u], mrow_sg_,
                                     {{0u, m_spec}, {1u, mrow_sg_}, {2u, 1u}})) {
                    has_fp16_mrow_ = false;
                }
            }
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
        if (has_wmma_f16_) {
            for (uint32_t sp = 0u; sp < 2u; ++sp) {
                if (!create_pipeline(spirv::gemm_quant_nvfp4_wmma_spv, spirv::gemm_quant_nvfp4_wmma_spv_words,
                                     3, 28, pipe_gemm_quant_nvfp4_wmma_[sp], 32u, {{0u, sp}})) {
                    pipe_gemm_quant_nvfp4_wmma_[sp] = {};
                }
            }
        }
    }
    return Status::ok();
}

Status VulkanDevice::init_attention_pipelines(uint32_t w32, uint32_t attn_sg, uint32_t max_smem_bytes, bool is_intel_gpu) {
    (void)is_intel_gpu;
    Status st;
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
    max_smem_bytes_ = max_smem_bytes;
    if (has_wmma_i8_) {
        static constexpr uint32_t kMinSmemStd[4] = {20480u, 32768u, 57344u, 57344u};
        static constexpr uint32_t kMinSmemHi[4]  = {24576u, 32768u, 49152u, 65536u};
        for (uint32_t hi = 0u; hi < 4u; ++hi) {
            has_attn_wmma_i8_[hi][0] = (max_smem_bytes >= kMinSmemStd[hi]);
            has_attn_wmma_i8_[hi][1] = (max_smem_bytes >= kMinSmemHi[hi]);
        }
    }
    // Cap MAX_STEPS <= 16 (q_reg[16] + o_acc[16] = 32 floats) by widening local_size_x to >= 32
    // for head_dim <= 512 (and >= 16 for head_dim <= 256): eliminates 200+ Gen12 SIMD16 GRF spills
    // while doubling lane parallelism per head; wg_sum_f32 handles gl_NumSubgroups == 2 cleanly.
    const uint32_t attn_sg_val    = (attn_sg > 0u) ? attn_sg : 32u;
    const uint32_t attn_lx_256    = std::max<uint32_t>(attn_sg_val, 16u);
    const uint32_t attn_lx_512    = std::max<uint32_t>(attn_sg_val, 32u);
    const uint32_t attn_steps_256 = 256u / attn_lx_256;
    const uint32_t attn_steps_512 = 512u / attn_lx_512;
    const uint32_t prefill_steps  = 256u / attn_sg_val;
    if (!(st = create_pipeline(spirv::attention_spv, spirv::attention_spv_words, 4, 44, pipe_attention_, attn_sg, {{0u, attn_steps_256}, {1u, attn_lx_256}}))) return st;
    if (!(st = create_pipeline(spirv::attention_spv, spirv::attention_spv_words, 4, 44, pipe_attention_512_, attn_sg, {{0u, attn_steps_512}, {1u, attn_lx_512}}))) return st;
    if (has_attn_prefill_) {
        const uint32_t exact_sg = (attn_sg > 0u) ? 1u : 0u;
        const uint32_t f32_br   = (attn_sg_val <= 32u) ? 8u : 4u;
        attn_prefill_f32_br_ = f32_br;
        if (!create_pipeline(spirv::attention_prefill_spv, spirv::attention_prefill_spv_words, 4, 44, pipe_attention_prefill_, attn_sg,
                             {{0u, prefill_steps}, {1u, attn_sg_val}, {2u, exact_sg}, {3u, 0u}, {4u, 4u}})) {
            has_attn_prefill_ = false;
        } else {
            (void)create_pipeline(spirv::attention_prefill_spv, spirv::attention_prefill_spv_words, 4, 44, pipe_attention_prefill_f32_, attn_sg,
                                  {{0u, prefill_steps}, {1u, attn_sg_val}, {2u, exact_sg}, {3u, 1u}, {4u, f32_br}});
        }
        if (exact_sg != 0u && attn_sg_val <= 32u && (64u % attn_sg_val) == 0u) {
            attn_prefill_qs_br_ = (attn_sg_val <= 16u) ? 8u : 4u;
            bool ok_qs = true;
            static constexpr uint32_t kQsHds[2] = {64u, 128u};
            for (uint32_t hi = 0u; hi < 2u && ok_qs; ++hi) {
                const uint32_t hd_v = kQsHds[hi];
                const uint32_t steps = hd_v / attn_sg_val;
                for (uint32_t mi = 0u; mi < 5u; ++mi) {
                    if (!create_pipeline(spirv::attention_prefill_qs_spv, spirv::attention_prefill_qs_spv_words,
                                         4, 44, pipe_attention_prefill_qs_[hi][mi], attn_sg,
                                         {{0u, hd_v}, {1u, attn_sg_val}, {2u, steps}, {3u, mi}, {4u, attn_prefill_qs_br_}})) {
                        ok_qs = false;
                        break;
                    }
                }
            }
            has_attn_prefill_qs_ = ok_qs;
        }
    }
    if (!(st = create_pipeline(spirv::attention_splitk_spv, spirv::attention_splitk_spv_words, 5, 36, pipe_attention_splitk_, attn_sg, {{0u, attn_steps_256}, {1u, attn_lx_256}}))) return st;
    if (!(st = create_pipeline(spirv::attention_splitk_spv, spirv::attention_splitk_spv_words, 5, 36, pipe_attention_splitk_512_, attn_sg, {{0u, attn_steps_512}, {1u, attn_lx_512}}))) return st;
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
    if (has_dp4a_q8_ && has_subgroup_size_32_) {
        has_splitk_gqa_dp4a_ = true;
    }
    if (!(st = create_pipeline(spirv::attention_reduce_spv, spirv::attention_reduce_spv_words, 3, 16, pipe_attention_reduce_))) return st;
    if (!(st = create_pipeline(spirv::kv_store_spv, spirv::kv_store_spv_words, 4, 20, pipe_kv_store_, w32))) return st;
    if (!(st = create_pipeline(spirv::kv_store_kpc_k_spv, spirv::kv_store_kpc_k_spv_words, 2, 20, pipe_kv_store_kpc_k_))) return st;
    if (!(st = create_pipeline(spirv::kv_store_kpc_v_spv, spirv::kv_store_kpc_v_spv_words, 2, 20, pipe_kv_store_kpc_v_))) return st;
    if (!(st = create_pipeline(spirv::attention_kpc_splitk_spv, spirv::attention_kpc_splitk_spv_words, 5, 48, pipe_attention_kpc_splitk_))) return st;
    if (has_splitk_gqa_dp4a_) {
        (void)create_pipeline(spirv::attention_kpc_splitk_dp4a_spv, spirv::attention_kpc_splitk_dp4a_spv_words, 5, 48, pipe_attention_kpc_splitk_dp4a_, 32u);
    }
    if (!(st = create_pipeline(spirv::attention_kpc_prefill_spv, spirv::attention_kpc_prefill_spv_words, 4, 44, pipe_attention_kpc_prefill_))) return st;
    if (!(st = create_pipeline(spirv::rht_heads_spv, spirv::rht_heads_spv_words, 2, 16, pipe_rht_heads_))) return st;
    if (!(st = create_pipeline(spirv::qk_norm_rope_spv, spirv::qk_norm_rope_spv_words, 4, 36, pipe_qk_norm_rope_, w32))) return st;
    if (!(st = create_pipeline(spirv::qk_norm_rope_kv_store_spv, spirv::qk_norm_rope_kv_store_spv_words, 7, 40, pipe_qk_norm_rope_kv_store_, w32))) return st;
    return Status::ok();
}

Status VulkanDevice::init_hc_gdn_moe_pipelines(uint32_t w32, uint32_t attn_sg, bool has_sg_shuffle, bool is_intel_gpu) {
    Status st;
    if (!(st = create_pipeline(spirv::embedding_spv, spirv::embedding_spv_words, 4, 20, pipe_embedding_))) return st;
    if (!(st = create_pipeline(spirv::scale_bias_add_spv, spirv::scale_bias_add_spv_words, 2, 16, pipe_scale_bias_add_))) return st;
    if (!(st = create_pipeline(spirv::hc_ops_spv, spirv::hc_ops_spv_words, 5, 28, pipe_hc_ops_))) return st;
    has_gdn_ = !env_flag_enabled("SI_VK_DISABLE_GDN");
    if (has_gdn_) {
        has_gdn_shuf16_ = (attn_sg >= 16u) && has_sg_shuffle;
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
            static constexpr uint32_t kHcUpPreqM[4] = {4u, 8u, 12u, 16u};
            const uint32_t hc_wg_y = moe_quant_wg_y();
            bool hc_ok = create_pipeline(spirv::hc_fused_q8_0_dp4a_spv, spirv::hc_fused_q8_0_dp4a_spv_words,
                                         5, 16, pipe_hc_down_inj_split_q8_0_dp4a_, gemv_sg_,
                                         {{1u, gemv_sg_}, {2u, 0u}, {3u, 1u}, {4u, hc_wg_y}}).is_ok() &&
                         create_pipeline(spirv::hc_fused_q8_0_dp4a_spv, spirv::hc_fused_q8_0_dp4a_spv_words,
                                         5, 16, pipe_hc_up_mix_q8_0_dp4a_m1_, gemv_sg_,
                                         {{1u, gemv_sg_}, {2u, 1u}, {3u, 1u}, {4u, hc_wg_y}}).is_ok();
            for (uint32_t mi = 0u; mi < 4u && hc_ok; ++mi) {
                hc_ok = create_pipeline(spirv::hc_fused_q8_0_dp4a_spv, spirv::hc_fused_q8_0_dp4a_spv_words,
                                        5, 16, pipe_hc_up_mix_q8_0_dp4a_preq_[mi], gemv_sg_,
                                        {{1u, gemv_sg_}, {2u, 2u}, {3u, kHcUpPreqM[mi]}, {4u, hc_wg_y}}).is_ok();
            }
            if (hc_ok) {
                hc_ok = create_pipeline(spirv::hc_fused_q8_0_dp4a_spv, spirv::hc_fused_q8_0_dp4a_spv_words,
                                        5, 16, pipe_hc_up_mix_q8_0_dp4a_tiled_, gemv_sg_,
                                        {{1u, gemv_sg_}, {2u, 3u}, {3u, 8u}, {4u, hc_wg_y}}).is_ok();
            }
            if (hc_ok) {
                if (!create_pipeline(spirv::hc_norm_q8_spv, spirv::hc_norm_q8_spv_words,
                                     7, 24, pipe_hc_norm_q8_, 0u, {{0u, 0u}}).is_ok()) {
                    destroy_pipeline(pipe_hc_norm_q8_);
                }
                if (!create_pipeline(spirv::hc_norm_q8_spv, spirv::hc_norm_q8_spv_words,
                                     7, 24, pipe_hc_split_gate_q8_, 0u, {{0u, 1u}}).is_ok()) {
                    destroy_pipeline(pipe_hc_split_gate_q8_);
                }
            } else {
                destroy_pipeline(pipe_hc_down_inj_split_q8_0_dp4a_);
                destroy_pipeline(pipe_hc_up_mix_q8_0_dp4a_m1_);
                for (auto& p : pipe_hc_up_mix_q8_0_dp4a_preq_) destroy_pipeline(p);
                destroy_pipeline(pipe_hc_up_mix_q8_0_dp4a_tiled_);
            }
        }
    }
    const bool has_moe_topk =
        create_pipeline(spirv::moe_topk_softmax_spv, spirv::moe_topk_softmax_spv_words,
                        4, 28, pipe_moe_topk_softmax_, is_intel_gpu ? 0u : w32).is_ok();
    if (has_moe_topk && has_fp16_storage_) {
        const uint32_t moe_req_sg = has_fast_sg_gemv_ ? gemv_sg_ : 0u;
        const uint32_t moe_wg_x = gemv_sg_;
        has_moe_nvfp4_ =
            create_pipeline(spirv::moe_gate_up_act_nvfp4_spv, spirv::moe_gate_up_act_nvfp4_spv_words,
                            5, 20, pipe_moe_gate_up_act_nvfp4_, moe_req_sg, {{1u, moe_wg_x}}).is_ok() &&
            create_pipeline(spirv::moe_down_reduce_nvfp4_spv, spirv::moe_down_reduce_nvfp4_spv_words,
                            5, 20, pipe_moe_down_reduce_nvfp4_, moe_req_sg, {{1u, moe_wg_x}}).is_ok();
    }
    const bool has_moe_reduce_slots = has_moe_topk &&
        create_pipeline(spirv::moe_reduce_slots_spv, spirv::moe_reduce_slots_spv_words,
                        3, 16, pipe_moe_reduce_slots_).is_ok();
    has_moe_quant_ = has_moe_topk && has_fast_sg_gemv_;
    has_moe_grouped_ = has_moe_quant_ && has_dp4a_q8_ && has_moe_reduce_slots &&
        create_pipeline(spirv::moe_group_experts_spv, spirv::moe_group_experts_spv_words,
                        4, 20, pipe_moe_group_experts_, 0u, {{0u, 8u}}).is_ok();
    has_moe_nvfp4_wmma_ = has_moe_nvfp4_ && has_wmma_f16_ && has_moe_reduce_slots &&
        create_pipeline(spirv::moe_group_experts_spv, spirv::moe_group_experts_spv_words,
                        4, 20, pipe_moe_group_experts_32_, 0u, {{0u, 32u}}).is_ok() &&
        create_pipeline(spirv::moe_gate_up_grouped_nvfp4_wmma_spv, spirv::moe_gate_up_grouped_nvfp4_wmma_spv_words,
                        6, 16, pipe_moe_gu_grp_nvfp4_wmma_, 32u).is_ok() &&
        create_pipeline(spirv::moe_down_grouped_nvfp4_wmma_spv, spirv::moe_down_grouped_nvfp4_wmma_spv_words,
                        6, 16, pipe_moe_dn_grp_nvfp4_wmma_, 32u).is_ok();

    return Status::ok();
}

StatusOr<const PipelineBundle*> VulkanDevice::get_or_create_moe_gu_pipe(uint32_t g_dt, uint32_t u_dt) {
    const uint64_t key = (static_cast<uint64_t>(g_dt) << 32u) | u_dt;
    return get_or_create_cached_pipe(
        moe_gu_quant_pipes_, key, spirv::moe_gate_up_act_quant_spv, spirv::moe_gate_up_act_quant_spv_words,
        6, 28, {{1u, gemv_sg_}, {2u, g_dt}, {3u, u_dt}, {4u, moe_quant_wg_y()}});
}

StatusOr<const PipelineBundle*> VulkanDevice::get_or_create_moe_dn_pipe(uint32_t d_dt) {
    return get_or_create_cached_pipe(
        moe_dn_quant_pipes_, d_dt, spirv::moe_down_reduce_quant_spv, spirv::moe_down_reduce_quant_spv_words,
        6, 24, {{1u, gemv_sg_}, {2u, d_dt}, {4u, moe_quant_wg_y()}});
}

StatusOr<const PipelineBundle*> VulkanDevice::get_or_create_moe_gu_dp4a_pipe(uint32_t g_dt, uint32_t u_dt) {
    const uint64_t key = (static_cast<uint64_t>(g_dt) << 32u) | u_dt;
    return get_or_create_cached_pipe(
        moe_gu_dp4a_pipes_, key, spirv::moe_gate_up_act_dp4a_spv, spirv::moe_gate_up_act_dp4a_spv_words,
        7, 28, {{1u, gemv_sg_}, {2u, g_dt}, {3u, u_dt}, {4u, moe_quant_wg_y()}});
}

StatusOr<const PipelineBundle*> VulkanDevice::get_or_create_moe_dn_dp4a_pipe(uint32_t d_dt) {
    return get_or_create_cached_pipe(
        moe_dn_dp4a_pipes_, d_dt, spirv::moe_down_reduce_dp4a_spv, spirv::moe_down_reduce_dp4a_spv_words,
        7, 24, {{1u, gemv_sg_}, {2u, d_dt}, {4u, moe_quant_wg_y()}});
}

StatusOr<const PipelineBundle*> VulkanDevice::get_or_create_moe_gu_grp_dp4a_pipe(uint32_t g_dt, uint32_t u_dt) {
    const uint64_t key = (static_cast<uint64_t>(g_dt) << 32u) | u_dt;
    return get_or_create_cached_pipe(
        moe_gu_grp_dp4a_pipes_, key, spirv::moe_gate_up_grouped_dp4a_spv, spirv::moe_gate_up_grouped_dp4a_spv_words,
        7, 28, {{1u, gemv_sg_}, {2u, g_dt}, {3u, u_dt}, {4u, moe_quant_wg_y()}});
}

StatusOr<const PipelineBundle*> VulkanDevice::get_or_create_moe_dn_grp_dp4a_pipe(uint32_t d_dt) {
    return get_or_create_cached_pipe(
        moe_dn_grp_dp4a_pipes_, d_dt, spirv::moe_down_grouped_dp4a_spv, spirv::moe_down_grouped_dp4a_spv_words,
        7, 16, {{1u, gemv_sg_}, {2u, d_dt}, {4u, moe_quant_wg_y()}});
}

StatusOr<const PipelineBundle*> VulkanDevice::get_or_create_attn_dp4a_pipe(uint32_t hd, uint32_t kv_dt, bool gt8) {
    const uint64_t key = (static_cast<uint64_t>(hd) << 16u) | (static_cast<uint64_t>(kv_dt) << 1u) | (gt8 ? 1u : 0u);
    std::lock_guard<std::mutex> lock(queue_mutex_);
    if (auto it = attn_dp4a_pipes_.find(key); it != attn_dp4a_pipes_.end()) return &it->second;
    auto [it, _] = attn_dp4a_pipes_.emplace(key, PipelineBundle{});
    Status st = create_pipeline(spirv::attention_splitk_gqa_dp4a_spv, spirv::attention_splitk_gqa_dp4a_spv_words,
                                5, 48, it->second, 32u, {{0u, hd}, {1u, kv_dt}, {2u, gt8 ? 1u : 0u}});
    if (!st) {
        attn_dp4a_pipes_.erase(it);
        return st;
    }
    return &it->second;
}

StatusOr<const PipelineBundle*> VulkanDevice::get_or_create_attn_wmma_i8_pipe(uint32_t hd, uint32_t kv_dt, bool hi_prec, uint32_t g_pack) {
    const uint32_t br   = (hd <= 128u) ? 64u : ((hd == 256u && !hi_prec) ? 64u : 32u);
    const uint32_t wg_y = ((hd == 256u || hd == 512u) && !hi_prec) ? 8u : 4u;
    const uint64_t key  = (static_cast<uint64_t>(hd) << 20u) | (static_cast<uint64_t>(g_pack) << 12u) |
                          (static_cast<uint64_t>(kv_dt) << 1u) | (hi_prec ? 1u : 0u);
    std::lock_guard<std::mutex> lock(queue_mutex_);
    if (auto it = attn_wmma_i8_pipes_.find(key); it != attn_wmma_i8_pipes_.end()) return &it->second;
    auto [it, _] = attn_wmma_i8_pipes_.emplace(key, PipelineBundle{});
    const uint32_t* spv = hi_prec ? spirv::attention_prefill_wmma_i8_hi_spv : spirv::attention_prefill_wmma_i8_spv;
    const std::size_t words = hi_prec ? spirv::attention_prefill_wmma_i8_hi_spv_words : spirv::attention_prefill_wmma_i8_spv_words;
    Status st = create_pipeline(spv, words, 4, 44, it->second, 32u,
                                {{0u, hd}, {1u, br}, {2u, kv_dt}, {3u, wg_y}, {4u, g_pack}});
    if (!st) {
        attn_wmma_i8_pipes_.erase(it);
        return st;
    }
    return &it->second;
}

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

namespace {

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
