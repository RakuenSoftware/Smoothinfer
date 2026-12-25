#include <vulkan/vulkan.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "smoothinfer/hal.h"

// Embedded SPIR-V shaders generated at build time by glslc + EmbedSpirv.cmake.
#include "add_spv.hpp"
#include "attention_prefill_spv.hpp"
#include "attention_reduce_spv.hpp"
#include "attention_splitk_spv.hpp"
#include "attention_spv.hpp"
#include "embedding_spv.hpp"
#include "gemm_quant_spv.hpp"
#include "gemm_quant_wmma_spv.hpp"
#include "gemm_spv.hpp"
#include "kv_store_spv.hpp"
#include "qk_norm_rope_spv.hpp"
#include "rmsnorm_spv.hpp"
#include "rope_spv.hpp"
#include "scale_bias_add_spv.hpp"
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
    if (vendor_id == 0x1002) {
        if (device_id == 0x15bf || (dev_name && std::strstr(dev_name, "PHOENIX"))) return "gfx1103";
        if (device_id == 0x150e || (dev_name && std::strstr(dev_name, "STRIX"))) return "gfx1150";
        if (device_id == 0x744c) return "gfx1100";
        if (device_id == 0x66a1 || device_id == 0x66af) return "gfx906";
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
            {
                std::lock_guard<std::mutex> lock(queue_mutex_);
                (void)flush_batch_locked();
                destroy_pooled_buffers_locked();
            }
            vkDeviceWaitIdle(device_);
            destroy_pipeline(pipe_add_);
            destroy_pipeline(pipe_silu_mul_);
            destroy_pipeline(pipe_rmsnorm_);
            destroy_pipeline(pipe_softmax_);
            destroy_pipeline(pipe_rope_);
            destroy_pipeline(pipe_gemm_);
            destroy_pipeline(pipe_gemm_quant_);
            destroy_pipeline(pipe_gemm_quant_wmma_);
            for (auto& pb : pipe_gemm_quant_m1_) destroy_pipeline(pb);
            for (auto& pb : pipe_gemm_quant_gen_) destroy_pipeline(pb);
            for (auto& pb : pipe_gemm_wmma_64_) destroy_pipeline(pb);
            for (auto& pb : pipe_gemm_wmma_128_) destroy_pipeline(pb);
            destroy_pipeline(pipe_attention_);
            destroy_pipeline(pipe_attention_prefill_);
            destroy_pipeline(pipe_attention_splitk_);
            destroy_pipeline(pipe_attention_reduce_);
            destroy_pipeline(pipe_kv_store_);
            destroy_pipeline(pipe_qk_norm_rope_);
            destroy_pipeline(pipe_embedding_);
            destroy_pipeline(pipe_scale_bias_add_);
            if (fence_ != VK_NULL_HANDLE) vkDestroyFence(device_, fence_, nullptr);
            if (desc_pool_ != VK_NULL_HANDLE) vkDestroyDescriptorPool(device_, desc_pool_, nullptr);
            if (cmd_pool_ != VK_NULL_HANDLE) vkDestroyCommandPool(device_, cmd_pool_, nullptr);
            vkDestroyDevice(device_, nullptr);
        }
    }

    Status init() {
        VkPhysicalDeviceDriverProperties driver_props{};
        driver_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
        VkPhysicalDeviceSubgroupSizeControlProperties sg_props{};
        sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
        driver_props.pNext = &sg_props;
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

        // Enumerate extensions for DMA-BUF support.
        uint32_t ext_count = 0;
        vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ext_count, nullptr);
        std::vector<VkExtensionProperties> exts(ext_count);
        vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ext_count, exts.data());
        std::unordered_set<std::string> avail_exts;
        for (const auto& e : exts) avail_exts.insert(e.extensionName);

        std::vector<const char*> enabled_exts;
        const bool has_ext_mem_fd = avail_exts.count(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) > 0;
        const bool has_dmabuf = avail_exts.count(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME) > 0;
        const bool has_push_desc = avail_exts.count(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) > 0;
        const bool has_coop_ext = avail_exts.count(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) > 0;
        if (has_ext_mem_fd) enabled_exts.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
        if (has_dmabuf) enabled_exts.push_back(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
        if (has_push_desc) enabled_exts.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
        supports_dmabuf_ = has_ext_mem_fd && has_dmabuf;

        // Query Vulkan 1.2/1.3 & cooperative matrix capabilities before enabling them.
        const bool dev_vk13 = (props.apiVersion >= VK_API_VERSION_1_3);
        VkPhysicalDeviceVulkan12Features q_vk12{};
        q_vk12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceVulkan13Features q_vk13{};
        q_vk13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR q_coop{};
        q_coop.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;

        VkPhysicalDeviceFeatures2 q_feats2{};
        q_feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        void** fnext = &q_feats2.pNext;
        *fnext = &q_vk12; fnext = &q_vk12.pNext;
        if (dev_vk13) { *fnext = &q_vk13; fnext = &q_vk13.pNext; }
        if (has_coop_ext) { *fnext = &q_coop; fnext = &q_coop.pNext; }
        vkGetPhysicalDeviceFeatures2(phys_, &q_feats2);

        const bool can_wave32 = dev_vk13 &&
                                q_vk13.subgroupSizeControl == VK_TRUE &&
                                q_vk13.computeFullSubgroups == VK_TRUE &&
                                (sg_props.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
                                sg_props.minSubgroupSize <= 32u &&
                                sg_props.maxSubgroupSize >= 32u;
        supports_wave32_ = can_wave32;

        bool can_coop_f16_f32_16x16x16 = false;
        if (dev_vk13 && has_coop_ext && q_coop.cooperativeMatrix == VK_TRUE &&
            q_vk12.shaderFloat16 == VK_TRUE && q_vk12.vulkanMemoryModel == VK_TRUE &&
            q_vk12.vulkanMemoryModelDeviceScope == VK_TRUE && can_wave32) {
            auto get_coop_props = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
                vkGetInstanceProcAddr(instance_, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
            if (get_coop_props) {
                uint32_t cm_cnt = 0;
                if (get_coop_props(phys_, &cm_cnt, nullptr) == VK_SUCCESS && cm_cnt > 0) {
                    std::vector<VkCooperativeMatrixPropertiesKHR> cm_props(
                        cm_cnt, VkCooperativeMatrixPropertiesKHR{
                                    VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR, nullptr,
                                    0, 0, 0, VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR,
                                    VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR,
                                    VK_FALSE, VK_SCOPE_SUBGROUP_KHR});
                    if (get_coop_props(phys_, &cm_cnt, cm_props.data()) == VK_SUCCESS) {
                        for (const auto& cm : cm_props) {
                            if (cm.MSize == 16u && cm.NSize == 16u && cm.KSize == 16u &&
                                cm.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                cm.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                cm.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                cm.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                cm.scope == VK_SCOPE_SUBGROUP_KHR) {
                                can_coop_f16_f32_16x16x16 = true;
                                break;
                            }
                        }
                    }
                }
            }
        }
        if (const char* no_wmma = std::getenv("SMOOTHINFER_VK_NO_WMMA"); no_wmma && std::strcmp(no_wmma, "1") == 0) {
            can_coop_f16_f32_16x16x16 = false;
        }
        if (can_coop_f16_f32_16x16x16) {
            enabled_exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        }

        VkPhysicalDeviceVulkan12Features en_vk12{};
        en_vk12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        if (q_vk12.shaderFloat16) en_vk12.shaderFloat16 = VK_TRUE;
        if (q_vk12.vulkanMemoryModel) en_vk12.vulkanMemoryModel = VK_TRUE;
        if (q_vk12.vulkanMemoryModelDeviceScope) en_vk12.vulkanMemoryModelDeviceScope = VK_TRUE;

        VkPhysicalDeviceVulkan13Features en_vk13{};
        en_vk13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        if (can_wave32) {
            en_vk13.subgroupSizeControl = VK_TRUE;
            en_vk13.computeFullSubgroups = VK_TRUE;
        }

        VkPhysicalDeviceCooperativeMatrixFeaturesKHR en_coop{};
        en_coop.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        en_coop.cooperativeMatrix = can_coop_f16_f32_16x16x16 ? VK_TRUE : VK_FALSE;

        float priority = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = queue_family_;
        qci.queueCount = 1;
        qci.pQueuePriorities = &priority;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = static_cast<uint32_t>(enabled_exts.size());
        dci.ppEnabledExtensionNames = enabled_exts.data();
        dci.pNext = &en_vk12;
        void** dnext = &en_vk12.pNext;
        if (dev_vk13) { *dnext = &en_vk13; dnext = &en_vk13.pNext; }
        if (can_coop_f16_f32_16x16x16) { *dnext = &en_coop; dnext = &en_coop.pNext; }

        VkResult r = vkCreateDevice(phys_, &dci, nullptr, &device_);
        if (r != VK_SUCCESS) {
            return Status::device_error("vkCreateDevice failed: " + vk_result_str(r));
        }

        vkGetDeviceQueue(device_, queue_family_, 0, &queue_);

        if (has_push_desc) {
            cmd_push_descriptor_set_fn_ = reinterpret_cast<PFN_vkCmdPushDescriptorSetKHR>(
                vkGetDeviceProcAddr(device_, "vkCmdPushDescriptorSetKHR"));
            supports_push_desc_ = (cmd_push_descriptor_set_fn_ != nullptr);
        }
        supports_coop_mat_ = can_coop_f16_f32_16x16x16;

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

        // Build all 7 Milestone 0 compute pipelines.
        Status st;
        if (!(st = create_pipeline(spirv::add_spv, spirv::add_spv_words, 3, 4, pipe_add_))) return st;
        if (!(st = create_pipeline(spirv::silu_mul_spv, spirv::silu_mul_spv_words, 3, 8, pipe_silu_mul_))) return st;
        if (!(st = create_pipeline(spirv::rmsnorm_spv, spirv::rmsnorm_spv_words, 3, 16, pipe_rmsnorm_, supports_wave32_ ? 32u : 0u))) return st;
        if (!(st = create_pipeline(spirv::softmax_spv, spirv::softmax_spv_words, 2, 8, pipe_softmax_))) return st;
        if (!(st = create_pipeline(spirv::rope_spv, spirv::rope_spv_words, 2, 24, pipe_rope_))) return st;
        if (!(st = create_pipeline(spirv::gemm_spv, spirv::gemm_spv_words, 3, 24, pipe_gemm_))) return st;
        if (!(st = create_pipeline(spirv::gemm_quant_spv, spirv::gemm_quant_spv_words, 3, 24, pipe_gemm_quant_,
                                   supports_wave32_ ? 32u : 0u))) return st;
        if (supports_coop_mat_) {
            Status wst = create_pipeline(spirv::gemm_quant_wmma_spv, spirv::gemm_quant_wmma_spv_words,
                                         3, 24, pipe_gemm_quant_wmma_, 32u);
            if (!wst) {
                destroy_pipeline(pipe_gemm_quant_wmma_);
                supports_coop_mat_ = false;
            }
        }
        if (const char* wm_env = std::getenv("SMOOTHINFER_VK_WMMA_MIN_M"); wm_env && wm_env[0]) {
            const int v = std::atoi(wm_env);
            if (v >= 1) wmma_min_m_ = static_cast<uint32_t>(v);
        }
        if (!(st = create_pipeline(spirv::attention_spv, spirv::attention_spv_words, 4, 44, pipe_attention_, supports_wave32_ ? 32u : 0u))) return st;
        if (!(st = create_pipeline(spirv::attention_prefill_spv, spirv::attention_prefill_spv_words, 4, 44, pipe_attention_prefill_, supports_wave32_ ? 32u : 0u))) return st;
        if (!(st = create_pipeline(spirv::attention_splitk_spv, spirv::attention_splitk_spv_words, 5, 36, pipe_attention_splitk_, supports_wave32_ ? 32u : 0u))) return st;
        if (!(st = create_pipeline(spirv::attention_reduce_spv, spirv::attention_reduce_spv_words, 3, 16, pipe_attention_reduce_))) return st;
        if (!(st = create_pipeline(spirv::kv_store_spv, spirv::kv_store_spv_words, 4, 20, pipe_kv_store_))) return st;
        if (!(st = create_pipeline(spirv::qk_norm_rope_spv, spirv::qk_norm_rope_spv_words, 4, 32, pipe_qk_norm_rope_, supports_wave32_ ? 32u : 0u))) return st;
        if (!(st = create_pipeline(spirv::embedding_spv, spirv::embedding_spv_words, 3, 20, pipe_embedding_))) return st;
        if (!(st = create_pipeline(spirv::scale_bias_add_spv, spirv::scale_bias_add_spv_words, 2, 16, pipe_scale_bias_add_))) return st;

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
            uint64_t total_heaps = 0;
            for (uint32_t i = 0; i < mem_props_.memoryHeapCount; ++i) {
                total_heaps += mem_props_.memoryHeaps[i].size;
            }
            info_.mem_total_bytes = std::max({dev_local_mem, max_heap, total_heaps});
        } else {
            info_.mem_total_bytes = dev_local_mem > 0 ? dev_local_mem : max_heap;
        }
        info_.mem_avail_bytes = info_.mem_total_bytes;

        info_.unified_memory = (info_.kind == DeviceKind::IntegratedGpu || info_.kind == DeviceKind::Cpu);
        info_.supports_dmabuf = supports_dmabuf_;
        info_.coherent_host_group_id = info_.unified_memory ? 1u : 0u;
        info_.supported_ops = OpBit::CoreM0 | OpBit::MoeRoute;
        info_.supported_quants = QuantBit::F32 | QuantBit::F16 | QuantBit::BF16 |
                                 QuantBit::FP8_E4M3 | QuantBit::MXFP4 |
                                 QuantBit::Q8_0 | QuantBit::Q4_0 | QuantBit::Q4_1 |
                                 QuantBit::Q5_0 | QuantBit::Q5_1 | QuantBit::Q2_K |
                                 QuantBit::Q3_K | QuantBit::Q4_K | QuantBit::Q5_K |
                                 QuantBit::Q6_K | QuantBit::IQ4_NL | QuantBit::IQ4_XS;

        char extra[640];
        std::snprintf(extra, sizeof(extra), "vk=%u.%u.%u driver=%s (%s) dmabuf=%s wmma=%s wave32=%s push_desc=%s",
                      VK_API_VERSION_MAJOR(props.apiVersion),
                      VK_API_VERSION_MINOR(props.apiVersion),
                      VK_API_VERSION_PATCH(props.apiVersion),
                      driver_props.driverName,
                      driver_props.driverInfo,
                      supports_dmabuf_ ? "yes" : "no",
                      supports_coop_mat_ ? "16x16x16" : "no",
                      supports_wave32_ ? "yes" : "no",
                      supports_push_desc_ ? "yes" : "no");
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

        VkExternalMemoryBufferCreateInfo ext_buf_info{};
        ext_buf_info.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
        ext_buf_info.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.pNext = want_dmabuf ? &ext_buf_info : nullptr;
        bci.size = vk_alloc_size;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VkBuffer buf = VK_NULL_HANDLE;
        VkResult r = vkCreateBuffer(device_, &bci, nullptr, &buf);
        if (r != VK_SUCCESS) {
            return Status::out_of_memory("vkCreateBuffer failed: " + vk_result_str(r));
        }

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, buf, &req);

        uint32_t mem_type = UINT32_MAX;
        bool map_memory = false;

        if (want_dmabuf || domain == MemDomain::UnifiedShared || domain == MemDomain::HostPinned ||
            info_.unified_memory) {
            // Prefer DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT (zero-copy APU / ReBAR).
            mem_type = find_memory_type(
                req.memoryTypeBits,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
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
        r = vkAllocateMemory(device_, &mai, nullptr, &mem);
        if (r != VK_SUCCESS && info_.unified_memory && !want_dmabuf) {
            // On APUs (e.g. Radeon 780M), fall back from carveout VRAM heap to GTT host-coherent heap.
            const uint32_t gtt_mask = req.memoryTypeBits & ~(1u << mem_type);
            const uint32_t fallback_mt = find_memory_type(
                gtt_mask, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            if (fallback_mt != UINT32_MAX) {
                mai.memoryTypeIndex = fallback_mt;
                mem_type = fallback_mt;
                map_memory = true;
                r = vkAllocateMemory(device_, &mai, nullptr, &mem);
            }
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

        VkExternalMemoryBufferCreateInfo ext_buf_info{};
        ext_buf_info.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
        ext_buf_info.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.pNext = &ext_buf_info;
        bci.size = bytes;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VkBuffer buf = VK_NULL_HANDLE;
        r = vkCreateBuffer(device_, &bci, nullptr, &buf);
        if (r != VK_SUCCESS) {
            ::close(dup_fd);
            return Status::device_error("vkCreateBuffer (import_dmabuf) failed: " + vk_result_str(r));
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
        return dispatch_compute(pipe_add_, {&a, &b, &y}, &pc, sizeof(pc), gx, 1, 1);
    }

    Status op_silu_mul(Stream&, const Buffer& gate, const Buffer& up, Buffer& y,
                       const SiluMulParams& p) override {
        if (p.count == 0) return Status::ok();
        struct Push { uint32_t count; uint32_t use_gelu; } pc{p.count, p.gelu ? 1u : 0u};
        const uint32_t gx = (p.count + 255u) / 256u;
        return dispatch_compute(pipe_silu_mul_, {&gate, &up, &y}, &pc, sizeof(pc), gx, 1, 1);
    }

    Status op_rmsnorm(Stream&, const Buffer& x, const Buffer& w, Buffer& y,
                      const RmsNormParams& p) override {
        if (p.rows == 0 || p.cols == 0) return Status::ok();
        struct Push { uint32_t rows; uint32_t cols; float eps; uint32_t add_one; } pc{
            p.rows, p.cols, p.eps, p.add_one ? 1u : 0u};
        return dispatch_compute(pipe_rmsnorm_, {&x, &w, &y}, &pc, sizeof(pc), p.rows, 1, 1);
    }

    Status op_softmax(Stream&, const Buffer& x, Buffer& y,
                      const SoftmaxParams& p) override {
        if (p.rows == 0 || p.cols == 0) return Status::ok();
        struct Push { uint32_t rows; uint32_t cols; } pc{p.rows, p.cols};
        return dispatch_compute(pipe_softmax_, {&x, &y}, &pc, sizeof(pc), p.rows, 1, 1);
    }

    Status op_rope(Stream&, const Buffer& x, Buffer& y, const RopeParams& p) override {
        if (p.tokens == 0 || p.n_heads == 0 || p.head_dim == 0) return Status::ok();
        struct Push {
            uint32_t tokens;
            uint32_t n_heads;
            uint32_t head_dim;
            uint32_t pos_offset;
            float theta;
            uint32_t neox_style;
        } pc{p.tokens, p.n_heads, p.head_dim, p.pos_offset, p.theta, p.neox_style ? 1u : 0u};
        const uint32_t total_pairs = p.tokens * p.n_heads * (p.head_dim / 2u);
        const uint32_t gx = (total_pairs + 255u) / 256u;
        return dispatch_compute(pipe_rope_, {&x, &y}, &pc, sizeof(pc), gx, 1, 1);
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
            default:              return 0xFFFFFFFFu;
        }
    }

    Status op_gemm(Stream&, const Buffer& a, const Buffer& b, Buffer& c,
                   const GemmParams& p) override {
        if (p.dtype != DType::F32) {
            return Status::unimplemented("vulkan op_gemm requires F32 activations");
        }
        if (p.M == 0 || p.N == 0 || p.K == 0) return Status::ok();
        const double flops = 2.0 * static_cast<double>(p.M) * static_cast<double>(p.N) * static_cast<double>(p.K);
        if (p.b_dtype == DType::F32) {
            struct Push {
                uint32_t M;
                uint32_t N;
                uint32_t K;
                uint32_t trans_b;
                float alpha;
                float beta;
            } pc{p.M, p.N, p.K, p.trans_b ? 1u : 0u, p.alpha, p.beta};
            const uint32_t gx = (p.N + 63u) / 64u;
            const uint32_t gy = (p.M + 63u) / 64u;
            return dispatch_compute(pipe_gemm_, {&a, &b, &c}, &pc, sizeof(pc), gx, gy, 1, flops);
        }
        if (!p.trans_b) {
            return Status::invalid_argument("vulkan quantized op_gemm requires trans_b=true");
        }
        const uint32_t dt_code = shader_dtype_code(p.b_dtype);
        if (dt_code == 0xFFFFFFFFu) {
            return Status::unimplemented(std::string("vulkan op_gemm unsupported b_dtype: ") + dtype_name(p.b_dtype));
        }
        struct Push {
            uint32_t M;
            uint32_t N;
            uint32_t K;
            uint32_t b_dtype;
            float alpha;
            float beta;
        } pc{p.M, p.N, p.K, dt_code, p.alpha, p.beta};
        if (supports_coop_mat_ && p.M >= wmma_min_m_) {
            const bool big_m = (p.M >= 96u);
            const uint32_t bm = big_m ? 128u : 64u;
            const PipelineBundle* pipe = get_specialized_wmma_pipeline(dt_code, big_m);
            if (!pipe) {
                pipe = &pipe_gemm_quant_wmma_;
                const uint32_t gx = (p.N + 63u) / 64u;
                const uint32_t gy = (p.M + 63u) / 64u;
                return dispatch_compute(*pipe, {&a, &b, &c}, &pc, sizeof(pc), gx, gy, 1, flops);
            }
            const uint32_t gx = (p.N + 63u) / 64u;
            const uint32_t gy = (p.M + bm - 1u) / bm;
            return dispatch_compute(*pipe, {&a, &b, &c}, &pc, sizeof(pc), gx, gy, 1, flops);
        }
        if (p.M == 1u) {
            const bool fast_2col = (dt_code == 3u || dt_code == 5u || dt_code == 6u);
            const PipelineBundle* pipe = get_specialized_quant_pipeline(dt_code, fast_2col ? 2u : 1u);
            if (pipe) {
                const uint32_t gx = fast_2col ? ((p.N + 7u) / 8u) : ((p.N + 3u) / 4u);
                return dispatch_compute(*pipe, {&a, &b, &c}, &pc, sizeof(pc), gx, 1u, 1u, flops);
            }
        }
        const PipelineBundle* gpipe = get_specialized_quant_pipeline(dt_code, 0u);
        const uint32_t gx = (p.N + 3u) / 4u;
        const uint32_t gy = (p.M + 3u) / 4u;
        // Penalize non-WMMA multi-row quant GEMM in batch budget so slow GPUs also avoid TDR timeouts.
        const double eff_flops = (p.M >= 4u) ? (flops * 4.0) : flops;
        return dispatch_compute(gpipe ? *gpipe : pipe_gemm_quant_, {&a, &b, &c}, &pc, sizeof(pc), gx, gy, 1, eff_flops);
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
        return dispatch_compute(pipe_embedding_, {&table, &token_ids, &out}, &pc, sizeof(pc), gx, 1, 1);
    }

    Status op_scale_add(Stream&, const Buffer& x, Buffer& y,
                        const ScaleAddParams& p) override {
        if (p.count == 0) return Status::ok();
        struct Push { uint32_t count; uint32_t cols; float scale; uint32_t mode; } pc{p.count, 0u, p.scale, 0u};
        const uint32_t gx = (p.count + 255u) / 256u;
        return dispatch_compute(pipe_scale_bias_add_, {&x, &y}, &pc, sizeof(pc), gx, 1, 1);
    }

    Status op_bias_add(Stream&, const Buffer& bias, Buffer& y,
                       const BiasAddParams& p) override {
        const uint32_t total = p.rows * p.cols;
        if (total == 0) return Status::ok();
        struct Push { uint32_t count; uint32_t cols; float scale; uint32_t mode; } pc{total, p.cols, 1.0f, 1u};
        const uint32_t gx = (total + 255u) / 256u;
        return dispatch_compute(pipe_scale_bias_add_, {&bias, &y}, &pc, sizeof(pc), gx, 1, 1);
    }

    Status op_qk_norm_rope(Stream&, Buffer& q, Buffer& k,
                           const Buffer* q_norm_w, const Buffer* k_norm_w,
                           const QkNormRopeParams& p) override {
        if (p.tokens == 0 || p.head_dim == 0 || (p.n_q_heads + p.n_kv_heads) == 0) return Status::ok();
        if (p.head_dim > 512) {
            return Status::invalid_argument("vulkan op_qk_norm_rope supports head_dim <= 512");
        }
        uint32_t flags = (p.neox_style ? 1u : 0u) | (p.add_one ? 2u : 0u) |
                         (q_norm_w ? 4u : 0u) | (k_norm_w ? 8u : 0u);
        struct Push {
            uint32_t tokens;
            uint32_t n_q_heads;
            uint32_t n_kv_heads;
            uint32_t head_dim;
            uint32_t pos_offset;
            float theta;
            float eps;
            uint32_t flags;
        } pc{p.tokens, p.n_q_heads, p.n_kv_heads, p.head_dim, p.pos_offset, p.theta, p.eps, flags};
        const Buffer* qw_bind = q_norm_w ? q_norm_w : &q;
        const Buffer* kw_bind = k_norm_w ? k_norm_w : &k;
        return dispatch_compute(pipe_qk_norm_rope_, {&q, &k, qw_bind, kw_bind}, &pc, sizeof(pc),
                                p.tokens, p.n_q_heads + p.n_kv_heads, 1);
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
                                &pc, sizeof(pc), p.seq_q * p.n_kv_heads, 2, 1);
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
            if (span >= 256u) {
                const uint32_t num_splits = std::min<uint32_t>(16u, (span + 127u) / 128u);
                const std::size_t po_bytes = static_cast<std::size_t>(p.n_heads) * num_splits * p.head_dim * sizeof(float);
                const std::size_t ml_bytes = static_cast<std::size_t>(p.n_heads) * num_splits * 2u * sizeof(float);
                auto po_or = allocate(po_bytes, MemDomain::DeviceLocal);
                if (!po_or) return po_or.status();
                auto ml_or = allocate(ml_bytes, MemDomain::DeviceLocal);
                if (!ml_or) return ml_or.status();

                struct SplitPush {
                    uint32_t min_kv, max_kv, n_heads, n_kv_heads, head_dim, num_splits;
                    float scale, logit_softcap;
                    uint32_t kv_dtype;
                } spc{min_kv, max_kv, p.n_heads, p.n_kv_heads, p.head_dim, num_splits, scale, p.logit_softcap, kv_dt};
                Status st = dispatch_compute(pipe_attention_splitk_, {&q, &k, &v, po_or->get(), ml_or->get()},
                                             &spc, sizeof(spc), p.n_heads, num_splits, 1);
                if (!st) return st;

                struct ReducePush {
                    uint32_t n_heads, head_dim, num_splits, kv_dtype;
                } rpc{p.n_heads, p.head_dim, num_splits, kv_dt};
                return dispatch_compute(pipe_attention_reduce_, {po_or->get(), ml_or->get(), &out},
                                        &rpc, sizeof(rpc), p.n_heads, 1, 1);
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
        // FlashAttention-2 tiled prefill (Wave32 Br=8 x Bc=12 for head_dim<=128, Br=4 x Bc=6 for <=256).
        if (p.seq_q >= 8u && p.head_dim <= 256u) {
            const uint32_t br = (p.head_dim <= 128u) ? 8u : 4u;
            const uint32_t gx = (p.seq_q + br - 1u) / br;
            return dispatch_compute(pipe_attention_prefill_, {&q, &k, &v, &out}, &pc, sizeof(pc), gx, p.n_heads, 1);
        }
        const uint32_t gx = p.seq_q * p.n_heads;
        return dispatch_compute(pipe_attention_, {&q, &k, &v, &out}, &pc, sizeof(pc), gx, 1, 1);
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
                           PipelineBundle& out, uint32_t required_subgroup_size = 0,
                           const uint32_t* spec_vals = nullptr, uint32_t spec_count = 0) {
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
        if (supports_push_desc_) {
            dslci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        }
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

        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg_req{};
        sg_req.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        sg_req.requiredSubgroupSize = required_subgroup_size;

        VkSpecializationMapEntry spec_entries[4]{};
        VkSpecializationInfo spec_info{};
        if (spec_vals && spec_count > 0u && spec_count <= 4u) {
            for (uint32_t i = 0u; i < spec_count; ++i) {
                spec_entries[i].constantID = i;
                spec_entries[i].offset = i * static_cast<uint32_t>(sizeof(uint32_t));
                spec_entries[i].size = sizeof(uint32_t);
            }
            spec_info.mapEntryCount = spec_count;
            spec_info.pMapEntries = spec_entries;
            spec_info.dataSize = spec_count * sizeof(uint32_t);
            spec_info.pData = spec_vals;
        }

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = "main";
        if (spec_vals && spec_count > 0u && spec_count <= 4u) {
            cpci.stage.pSpecializationInfo = &spec_info;
        }
        if (required_subgroup_size > 0u && supports_wave32_) {
            cpci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
            cpci.stage.pNext = &sg_req;
        }
        cpci.layout = out.layout;

        r = vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpci, nullptr, &out.pipeline);
        vkDestroyShaderModule(device_, mod, nullptr);
        if (r != VK_SUCCESS) {
            return Status::device_error("vkCreateComputePipelines failed: " + vk_result_str(r));
        }
        return Status::ok();
    }

    const PipelineBundle* get_specialized_quant_pipeline(uint32_t dt_code, uint32_t spec_m1) {
        if (dt_code == 0u || dt_code >= 17u) return nullptr;
        std::lock_guard<std::mutex> lock(pipe_cache_mutex_);
        PipelineBundle& slot = (spec_m1 > 0u) ? pipe_gemm_quant_m1_[dt_code] : pipe_gemm_quant_gen_[dt_code];
        if (slot.pipeline != VK_NULL_HANDLE) return &slot;
        const uint32_t spec[2] = {dt_code, spec_m1};
        if (!create_pipeline(spirv::gemm_quant_spv, spirv::gemm_quant_spv_words, 3, 24, slot,
                             supports_wave32_ ? 32u : 0u, spec, 2u)) {
            destroy_pipeline(slot);
            return nullptr;
        }
        return &slot;
    }

    const PipelineBundle* get_specialized_wmma_pipeline(uint32_t dt_code, bool big_m) {
        if (!supports_coop_mat_ || dt_code == 0u || dt_code >= 17u) return nullptr;
        std::lock_guard<std::mutex> lock(pipe_cache_mutex_);
        PipelineBundle& slot = big_m ? pipe_gemm_wmma_128_[dt_code] : pipe_gemm_wmma_64_[dt_code];
        if (slot.pipeline != VK_NULL_HANDLE) return &slot;
        const uint32_t spec[2] = {dt_code, big_m ? 128u : 64u};
        if (!create_pipeline(spirv::gemm_quant_wmma_spv, spirv::gemm_quant_wmma_spv_words, 3, 24, slot,
                             32u, spec, 2u)) {
            destroy_pipeline(slot);
            return nullptr;
        }
        return &slot;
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
        recorded_work_flops_ = 0.0;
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
        recorded_work_flops_ = 0.0;
        if (r != VK_SUCCESS) {
            if (!supports_push_desc_) vkResetDescriptorPool(device_, desc_pool_, 0);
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

        // Bulk-reset all transient descriptor sets in O(1) and recycle retired buffers!
        if (!supports_push_desc_) vkResetDescriptorPool(device_, desc_pool_, 0);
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

    Status dispatch_compute(const PipelineBundle& pipe,
                            const std::vector<const Buffer*>& buffers,
                            const void* push_data, uint32_t push_size,
                            uint32_t gx, uint32_t gy, uint32_t gz,
                            double work_flops = 0.0) {
        if (buffers.size() != pipe.num_bindings) {
            return Status::invalid_argument("Vulkan dispatch binding count mismatch");
        }

        std::lock_guard<std::mutex> lock(queue_mutex_);

        if (recording_ &&
            (recorded_ops_ >= kMaxBatchedOps ||
             pending_retire_bytes_ >= kMaxPendingRetireBytes ||
             (recorded_ops_ > 0 && recorded_work_flops_ + work_flops > (supports_coop_mat_ ? kMaxBatchedFlopsWmma : kMaxBatchedFlops)))) {
            Status st = flush_batch_locked();
            if (!st) return st;
        }
        Status st = begin_batch_locked();
        if (!st) return st;

        VkDescriptorBufferInfo buf_infos[8];
        VkWriteDescriptorSet writes[8];
        for (std::size_t i = 0; i < buffers.size(); ++i) {
            const auto* vb = dynamic_cast<const VulkanBuffer*>(buffers[i]);
            if (!vb) {
                return Status::invalid_argument("Non-Vulkan buffer passed to VulkanDevice");
            }
            buf_infos[i] = {};
            buf_infos[i].buffer = vb->vk_buffer();
            buf_infos[i].offset = 0;
            buf_infos[i].range = VK_WHOLE_SIZE;

            writes[i] = {};
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstBinding = static_cast<uint32_t>(i);
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &buf_infos[i];
        }

        vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
        if (supports_push_desc_) {
            cmd_push_descriptor_set_fn_(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0,
                                        static_cast<uint32_t>(buffers.size()), writes);
        } else {
            VkDescriptorSetAllocateInfo dsai{};
            dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            dsai.descriptorPool = desc_pool_;
            dsai.descriptorSetCount = 1;
            dsai.pSetLayouts = &pipe.dsl;
            VkDescriptorSet dset = VK_NULL_HANDLE;
            VkResult r = vkAllocateDescriptorSets(device_, &dsai, &dset);
            if (r != VK_SUCCESS) {
                return Status::device_error("vkAllocateDescriptorSets failed: " + vk_result_str(r));
            }
            for (std::size_t i = 0; i < buffers.size(); ++i) writes[i].dstSet = dset;
            vkUpdateDescriptorSets(device_, static_cast<uint32_t>(buffers.size()), writes, 0, nullptr);
            vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout,
                                    0, 1, &dset, 0, nullptr);
        }

        if (push_data && push_size > 0) {
            vkCmdPushConstants(cmd_buf_, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT,
                               0, push_size, push_data);
        }
        vkCmdDispatch(cmd_buf_, gx, gy, gz);

        // GPU-only execution/memory barrier between dependent compute/transfer ops (zero CPU stall!).
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                           VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd_buf_,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);

        ++recorded_ops_;
        recorded_work_flops_ += work_flops;
        return Status::ok();
    }

    static constexpr uint32_t kMaxBatchedOps = 1536;
    static constexpr double kMaxBatchedFlops = 120.0e9;      // Safe budget for non-WMMA GPUs
    static constexpr double kMaxBatchedFlopsWmma = 600.0e9;  // ~150ms budget for WMMA prefill
    static constexpr std::size_t kMaxPoolableBufBytes = 16ull * 1024ull * 1024ull;
    static constexpr std::size_t kMaxFreePoolBytes = 64ull * 1024ull * 1024ull;
    static constexpr std::size_t kMaxPendingRetireBytes = 64ull * 1024ull * 1024ull;

    bool recording_ = false;
    uint32_t recorded_ops_ = 0;
    double recorded_work_flops_ = 0.0;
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
    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_buf_ = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props_{};

    bool supports_dmabuf_ = false;
    bool supports_push_desc_ = false;
    bool supports_wave32_ = false;
    bool supports_coop_mat_ = false;
    uint32_t wmma_min_m_ = 16u;
    PFN_vkGetMemoryFdKHR get_memory_fd_fn_ = nullptr;
    PFN_vkGetMemoryFdPropertiesKHR get_memory_fd_props_fn_ = nullptr;
    PFN_vkCmdPushDescriptorSetKHR cmd_push_descriptor_set_fn_ = nullptr;

    PipelineBundle pipe_add_{};
    PipelineBundle pipe_silu_mul_{};
    PipelineBundle pipe_rmsnorm_{};
    PipelineBundle pipe_softmax_{};
    PipelineBundle pipe_rope_{};
    PipelineBundle pipe_gemm_{};
    PipelineBundle pipe_gemm_quant_{};
    PipelineBundle pipe_gemm_quant_wmma_{};
    PipelineBundle pipe_gemm_quant_m1_[17]{};
    PipelineBundle pipe_gemm_quant_gen_[17]{};
    PipelineBundle pipe_gemm_wmma_64_[17]{};
    PipelineBundle pipe_gemm_wmma_128_[17]{};
    std::mutex pipe_cache_mutex_;
    PipelineBundle pipe_attention_{};
    PipelineBundle pipe_attention_prefill_{};
    PipelineBundle pipe_attention_splitk_{};
    PipelineBundle pipe_attention_reduce_{};
    PipelineBundle pipe_kv_store_{};
    PipelineBundle pipe_qk_norm_rope_{};
    PipelineBundle pipe_embedding_{};
    PipelineBundle pipe_scale_bias_add_{};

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
        uint32_t loader_ver = VK_API_VERSION_1_2;
        if (vkEnumerateInstanceVersion(&loader_ver) == VK_SUCCESS && loader_ver >= VK_API_VERSION_1_3) {
            app.apiVersion = VK_API_VERSION_1_3;
        } else {
            app.apiVersion = VK_API_VERSION_1_2;
        }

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
