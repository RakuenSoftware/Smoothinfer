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

        auto vk_imp = si::TransferEngine::share_dmabuf(*bo, *vk);
        if (vk_imp.is_ok()) {
            std::cout << "  [OK] Zero-copy DMA-BUF XDNA -> Vulkan import succeeded!\n";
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

    // 4. Verify XDNA tiled prefill GEMM (M=20, N=64, K=256) and native 16-core AIE2 HW GEMMs
    //    (exact tile 128x512x512 and edge-padded multi-tile 137x600x1280 with alpha/beta) vs CPU oracle.
    if (si::Device* cpu = reg.find_device("cpu:0")) {
        auto verify_gemm = [&](const char* label, uint32_t M, uint32_t N, uint32_t K,
                               float alpha, float beta, float tol) -> int {
            std::vector<float> a_h(static_cast<std::size_t>(M) * K);
            std::vector<float> b_h(static_cast<std::size_t>(N) * K);
            std::vector<float> c_init(static_cast<std::size_t>(M) * N);
            for (std::size_t i = 0; i < a_h.size(); ++i) a_h[i] = std::sin(static_cast<float>(i) * 0.017f) * 0.25f;
            for (std::size_t i = 0; i < b_h.size(); ++i) b_h[i] = std::cos(static_cast<float>(i) * 0.011f) * 0.25f;
            for (std::size_t i = 0; i < c_init.size(); ++i) c_init[i] = std::sin(static_cast<float>(i) * 0.007f);

            auto xa = *xdna->allocate(a_h.size() * sizeof(float), si::MemDomain::DmaBuf);
            auto xb = *xdna->allocate(b_h.size() * sizeof(float), si::MemDomain::DmaBuf);
            auto xc = *xdna->allocate(c_init.size() * sizeof(float), si::MemDomain::DmaBuf);
            SI_CHECK(xdna->copy_to_device(*xa, 0, a_h.data(), a_h.size() * sizeof(float)).is_ok());
            SI_CHECK(xdna->copy_to_device(*xb, 0, b_h.data(), b_h.size() * sizeof(float)).is_ok());
            SI_CHECK(xdna->copy_to_device(*xc, 0, c_init.data(), c_init.size() * sizeof(float)).is_ok());
            SI_CHECK(xdna->op_gemm(xdna->default_stream(), *xa, *xb, *xc,
                                   {.M = M, .N = N, .K = K, .trans_b = true, .alpha = alpha, .beta = beta, .b_dtype = si::DType::F32}).is_ok());
            std::vector<float> x_out(c_init.size(), 0.0f);
            SI_CHECK(xdna->copy_from_device(x_out.data(), *xc, 0, x_out.size() * sizeof(float)).is_ok());

            auto ca = *cpu->allocate(a_h.size() * sizeof(float));
            auto cb = *cpu->allocate(b_h.size() * sizeof(float));
            auto cc = *cpu->allocate(c_init.size() * sizeof(float));
            SI_CHECK(cpu->copy_to_device(*ca, 0, a_h.data(), a_h.size() * sizeof(float)).is_ok());
            SI_CHECK(cpu->copy_to_device(*cb, 0, b_h.data(), b_h.size() * sizeof(float)).is_ok());
            SI_CHECK(cpu->copy_to_device(*cc, 0, c_init.data(), c_init.size() * sizeof(float)).is_ok());
            SI_CHECK(cpu->op_gemm(cpu->default_stream(), *ca, *cb, *cc,
                                  {.M = M, .N = N, .K = K, .trans_b = true, .alpha = alpha, .beta = beta, .b_dtype = si::DType::F32}).is_ok());
            std::vector<float> c_out(c_init.size(), 0.0f);
            SI_CHECK(cpu->copy_from_device(c_out.data(), *cc, 0, c_out.size() * sizeof(float)).is_ok());

            float max_diff = 0.0f;
            for (std::size_t i = 0; i < x_out.size(); ++i) {
                max_diff = std::max(max_diff, std::fabs(x_out[i] - c_out[i]));
            }
            std::cout << "  [OK] xdna:0 " << label << " (" << M << "x" << N << "x" << K
                      << ") parity vs cpu:0 max_diff=" << max_diff << "\n";
            SI_CHECK(max_diff < tol);
            return 0;
        };

        if (verify_gemm("M=20 tiled prefill", 20, 64, 256, 1.0f, 0.0f, 0.05f) != 0) return 1;
        if (verify_gemm("AIE2-HW exact 128x512x512", 128, 512, 512, 1.0f, 0.0f, 0.08f) != 0) return 1;
        if (verify_gemm("AIE2-HW multi-tile edge-pad+beta", 137, 600, 1280, 0.5f, 0.25f, 0.12f) != 0) return 1;
        if (verify_gemm("AIE2-HW 64x64x64 CU + rem_m tail", 260, 1040, 1024, 1.0f, 0.0f, 0.12f) != 0) return 1;

        // 5. Verify native AIE2-HW quantized Q8_0 GEMM (M=132, N=520, K=1024) parity vs cpu:0.
        {
            const uint32_t M = 132, N = 520, K = 1024;
            const uint32_t nb = K / 32u;
            std::vector<float> a_h(static_cast<std::size_t>(M) * K);
            for (std::size_t i = 0; i < a_h.size(); ++i) a_h[i] = std::sin(static_cast<float>(i) * 0.013f) * 0.25f;
            std::vector<uint8_t> b_q8(static_cast<std::size_t>(N) * nb * 34u, 0);
            for (uint32_t r = 0; r < N; ++r) {
                for (uint32_t b = 0; b < nb; ++b) {
                    uint8_t* blk = b_q8.data() + (static_cast<std::size_t>(r) * nb + b) * 34u;
                    // f16 0x2900 ~= 0.0390625
                    blk[0] = 0x00; blk[1] = 0x29;
                    for (uint32_t j = 0; j < 32u; ++j) {
                        const int v = static_cast<int>(((r * 7u + b * 13u + j * 5u) % 19u)) - 9;
                        blk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(v));
                    }
                }
            }
            auto xa = *xdna->allocate(a_h.size() * sizeof(float), si::MemDomain::DmaBuf);
            auto xb = *xdna->allocate(b_q8.size(), si::MemDomain::DmaBuf);
            auto xc = *xdna->allocate(static_cast<std::size_t>(M) * N * sizeof(float), si::MemDomain::DmaBuf);
            SI_CHECK(xdna->copy_to_device(*xa, 0, a_h.data(), a_h.size() * sizeof(float)).is_ok());
            SI_CHECK(xdna->copy_to_device(*xb, 0, b_q8.data(), b_q8.size()).is_ok());
            SI_CHECK(xdna->op_gemm(xdna->default_stream(), *xa, *xb, *xc,
                                   {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok());
            std::vector<float> x_out(static_cast<std::size_t>(M) * N, 0.0f);
            SI_CHECK(xdna->copy_from_device(x_out.data(), *xc, 0, x_out.size() * sizeof(float)).is_ok());

            auto ca = *cpu->allocate(a_h.size() * sizeof(float));
            auto cb = *cpu->allocate(b_q8.size());
            auto cc = *cpu->allocate(static_cast<std::size_t>(M) * N * sizeof(float));
            SI_CHECK(cpu->copy_to_device(*ca, 0, a_h.data(), a_h.size() * sizeof(float)).is_ok());
            SI_CHECK(cpu->copy_to_device(*cb, 0, b_q8.data(), b_q8.size()).is_ok());
            SI_CHECK(cpu->op_gemm(cpu->default_stream(), *ca, *cb, *cc,
                                  {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok());
            std::vector<float> c_out(static_cast<std::size_t>(M) * N, 0.0f);
            SI_CHECK(cpu->copy_from_device(c_out.data(), *cc, 0, c_out.size() * sizeof(float)).is_ok());

            float max_diff = 0.0f;
            for (std::size_t i = 0; i < x_out.size(); ++i) {
                max_diff = std::max(max_diff, std::fabs(x_out[i] - c_out[i]));
            }
            std::cout << "  [OK] xdna:0 AIE2-HW quantized Q8_0 (132x520x1024) parity vs cpu:0 max_diff=" << max_diff << "\n";
            SI_CHECK(max_diff < 0.15f);
        }

        // Also verify quantized Q8_0 weights through AIE2 HW bulk (512 rows) + AVX-512 tail (1 row).
        {
            const uint32_t M = 513, N = 512, K = 512;
            const uint32_t nb = K / 32u;
            std::vector<float> a_h(static_cast<std::size_t>(M) * K);
            for (std::size_t i = 0; i < a_h.size(); ++i) a_h[i] = std::sin(static_cast<float>(i) * 0.013f) * 0.25f;
            std::vector<uint8_t> b_q8(static_cast<std::size_t>(N) * nb * 34u, 0);
            const uint16_t d_half = 0x2948u; // ~0.00825 in FP16
            for (uint32_t n = 0; n < N; ++n) {
                for (uint32_t blk = 0; blk < nb; ++blk) {
                    uint8_t* dst = b_q8.data() + (static_cast<std::size_t>(n) * nb + blk) * 34u;
                    dst[0] = static_cast<uint8_t>(d_half & 0xFFu);
                    dst[1] = static_cast<uint8_t>(d_half >> 8);
                    for (uint32_t j = 0; j < 32u; ++j) {
                        const int v = static_cast<int>(((n * 17u + blk * 31u + j * 7u) % 121u)) - 60;
                        dst[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(v));
                    }
                }
            }
            auto xa = *xdna->allocate(a_h.size() * sizeof(float), si::MemDomain::DmaBuf);
            auto xb = *xdna->allocate(b_q8.size(), si::MemDomain::DmaBuf);
            auto xc = *xdna->allocate(static_cast<std::size_t>(M) * N * sizeof(float), si::MemDomain::DmaBuf);
            SI_CHECK(xdna->copy_to_device(*xa, 0, a_h.data(), a_h.size() * sizeof(float)).is_ok());
            SI_CHECK(xdna->copy_to_device(*xb, 0, b_q8.data(), b_q8.size()).is_ok());
            SI_CHECK(xdna->op_gemm(xdna->default_stream(), *xa, *xb, *xc,
                                   {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok());
            std::vector<float> x_out(static_cast<std::size_t>(M) * N, 0.0f);
            SI_CHECK(xdna->copy_from_device(x_out.data(), *xc, 0, x_out.size() * sizeof(float)).is_ok());

            auto ca = *cpu->allocate(a_h.size() * sizeof(float));
            auto cb = *cpu->allocate(b_q8.size());
            auto cc = *cpu->allocate(static_cast<std::size_t>(M) * N * sizeof(float));
            SI_CHECK(cpu->copy_to_device(*ca, 0, a_h.data(), a_h.size() * sizeof(float)).is_ok());
            SI_CHECK(cpu->copy_to_device(*cb, 0, b_q8.data(), b_q8.size()).is_ok());
            SI_CHECK(cpu->op_gemm(cpu->default_stream(), *ca, *cb, *cc,
                                  {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok());
            std::vector<float> c_out(static_cast<std::size_t>(M) * N, 0.0f);
            SI_CHECK(cpu->copy_from_device(c_out.data(), *cc, 0, c_out.size() * sizeof(float)).is_ok());

            float max_diff = 0.0f;
            for (std::size_t i = 0; i < x_out.size(); ++i) {
                max_diff = std::max(max_diff, std::fabs(x_out[i] - c_out[i]));
            }
            std::cout << "  [OK] xdna:0 AIE2-HW Q8_0 M=513 (512+1 tail) parity vs cpu:0 max_diff=" << max_diff << "\n";
            SI_CHECK(max_diff < 0.08f);
        }
    }

    std::cout << "PASS test_xdna_dmabuf\n";
    return 0;
}
