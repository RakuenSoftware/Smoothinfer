#include <unistd.h>

#include <cmath>
#include <iostream>
#include <vector>

#include "comm/transfer.h"
#include "hal/registry.h"

#define SI_CHECK(cond)                                                              \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::cerr << "FAIL at " << __FILE__ << ":" << __LINE__ << ": " #cond    \
                      << "\n";                                                      \
            return 1;                                                               \
        }                                                                           \
    } while (0)

int main() {
    si::DeviceRegistry reg;
    SI_CHECK(reg.discover().is_ok());

    si::Device* xdna = reg.find_device("xdna:0");
    if (!xdna) {
        std::cout << "SKIP test_xdna_dmabuf (no AMD XDNA NPU present)\n";
        return 0;
    }

    std::cout << "Found NPU: " << xdna->info().name << " [" << xdna->info().extra_info << "]\n";
    SI_CHECK(xdna->info().kind == si::DeviceKind::Npu);
    SI_CHECK(xdna->info().unified_memory);
    SI_CHECK(xdna->info().supports_dmabuf);
    SI_CHECK(xdna->info().coherent_host_group_id == 1);

    // 1. Allocate AMDXDNA_BO_SHMEM, write pattern, read back.
    const std::size_t count = 1024;
    const std::size_t bytes = count * sizeof(float);
    auto bo_or = xdna->allocate(bytes, si::MemDomain::DmaBuf);
    SI_CHECK(bo_or.is_ok());
    auto bo = *bo_or;
    SI_CHECK(bo->host_ptr() != nullptr);

    std::vector<float> pattern(count);
    for (std::size_t i = 0; i < count; ++i) pattern[i] = static_cast<float>(i) * 0.25f + 1.0f;
    SI_CHECK(xdna->copy_to_device(*bo, 0, pattern.data(), bytes).is_ok());

    std::vector<float> readback(count, 0.0f);
    SI_CHECK(xdna->copy_from_device(readback.data(), *bo, 0, bytes).is_ok());
    for (std::size_t i = 0; i < count; ++i) {
        SI_CHECK(std::fabs(readback[i] - pattern[i]) < 1e-6f);
    }

    // 2. Export DMA-BUF fd from XDNA BO.
    const int xdna_dmabuf_fd = bo->export_dmabuf_fd();
    SI_CHECK(xdna_dmabuf_fd >= 0);
    std::cout << "  [OK] xdna:0 exported DMA-BUF fd=" << xdna_dmabuf_fd << "\n";
    ::close(xdna_dmabuf_fd);

    // 3. Cross-device zero-copy DMA-BUF bridge with Vulkan (780M iGPU) if available!
    si::Device* vk = reg.find_device("vulkan:0");
    if (vk && vk->info().supports_dmabuf) {
        SI_CHECK(si::TransferEngine::select_path(*xdna, *vk) == si::TransferPath::ZeroCopyDmaBuf);

        // Try XDNA -> Vulkan DMA-BUF import, and if RADV rejects shmem dmabuf, also test
        // Vulkan -> XDNA DMA-BUF import so we verify live zero-copy interop on Phoenix!
        auto vk_imp = si::TransferEngine::share_dmabuf(*bo, *vk);
        if (vk_imp.is_ok()) {
            std::cout << "  [OK] Zero-copy DMA-BUF XDNA -> Vulkan import succeeded!\n";
            // Run a Vulkan compute op reading directly from the XDNA-backed DMA-BUF!
            auto vk_ones = *vk->allocate(bytes);
            auto vk_out = *vk->allocate(bytes);
            std::vector<float> ones(count, 2.0f);
            SI_CHECK(vk->copy_to_device(*vk_ones, 0, ones.data(), bytes).is_ok());
            SI_CHECK(vk->op_add(vk->default_stream(), **vk_imp, *vk_ones, *vk_out,
                                {.count = static_cast<uint32_t>(count)})
                         .is_ok());
            std::vector<float> res(count, 0.0f);
            SI_CHECK(vk->copy_from_device(res.data(), *vk_out, 0, bytes).is_ok());
            for (std::size_t i = 0; i < count; ++i) {
                SI_CHECK(std::fabs(res[i] - (pattern[i] + 2.0f)) < 1e-5f);
            }
            std::cout << "  [OK] Vulkan 780M computed directly on XDNA1 DMA-BUF with zero copies!\n";
        } else {
            std::cout << "  [INFO] XDNA->Vulkan DMA-BUF import returned: "
                      << vk_imp.status().to_string() << "\n";
        }

        // Also test Vulkan-exported DMA-BUF -> XDNA import.
        auto vk_dma_or = vk->allocate(bytes, si::MemDomain::DmaBuf);
        if (vk_dma_or.is_ok()) {
            SI_CHECK(vk->copy_to_device(**vk_dma_or, 0, pattern.data(), bytes).is_ok());
            auto xdna_imp = si::TransferEngine::share_dmabuf(**vk_dma_or, *xdna);
            if (xdna_imp.is_ok()) {
                std::cout << "  [OK] Zero-copy DMA-BUF Vulkan -> XDNA import succeeded!\n";
                if ((*xdna_imp)->host_ptr()) {
                    std::vector<float> chk(count, 0.0f);
                    SI_CHECK(xdna->copy_from_device(chk.data(), **xdna_imp, 0, bytes).is_ok());
                    for (std::size_t i = 0; i < count; ++i) {
                        SI_CHECK(std::fabs(chk[i] - pattern[i]) < 1e-6f);
                    }
                    std::cout << "  [OK] Verified zero-copy Vulkan->XDNA buffer contents!\n";
                }
            } else {
                std::cout << "  [INFO] Vulkan->XDNA DMA-BUF import returned: "
                          << xdna_imp.status().to_string() << "\n";
            }
        }
    }

    std::cout << "PASS test_xdna_dmabuf\n";
    return 0;
}
