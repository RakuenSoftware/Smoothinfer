#include <unistd.h>

#include <cmath>
#include <iostream>
#include <cstring>
#include <thread>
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

    // 7. True 3-way concurrent N-split (vulkan:0 + xdna:0 + cpu:0) into ONE shared WB-cached buffer (ldc/c_col_offset/max_threads)
    if (si::Device* cpu = reg.find_device("cpu:0"); vk && cpu) {
        constexpr uint32_t M = 136, N = 1536, K = 512;
        constexpr uint32_t n_gpu = 512, n_npu = 512, n_cpu = 512;
        const std::size_t rb = si::dtype_nbytes(si::DType::Q8_0, K);
        auto a_npu = *xdna->allocate(static_cast<std::size_t>(M) * K * sizeof(float), si::MemDomain::DmaBuf);
        auto b_npu = *xdna->allocate(static_cast<std::size_t>(N) * rb, si::MemDomain::DmaBuf);
        auto c_npu = *xdna->allocate(static_cast<std::size_t>(M) * N * sizeof(float), si::MemDomain::DmaBuf);
        auto a_vk  = *si::TransferEngine::share_dmabuf(*a_npu, *vk);
        auto b_vk  = *si::TransferEngine::share_dmabuf(*b_npu, *vk);
        auto c_vk  = *si::TransferEngine::share_dmabuf(*c_npu, *vk);

        auto* af = static_cast<float*>(a_npu->host_ptr());
        for (std::size_t i = 0; i < static_cast<std::size_t>(M) * K; ++i)
            af[i] = static_cast<float>(static_cast<int>((i * 19 + 5) % 23) - 11) * 0.03f;
        std::vector<uint8_t> bq(static_cast<std::size_t>(N) * rb);
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t blk = 0; blk < K / 32u; ++blk) {
                uint8_t* pblk = bq.data() + static_cast<std::size_t>(r) * rb + blk * 34u;
                pblk[0] = 0x00; pblk[1] = 0x30; // FP16 scale = 0.125
                for (uint32_t j = 0; j < 32u; ++j)
                    pblk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(((r * 7 + blk * 13 + j * 3) % 19) - 9));
            }
        }
        std::memcpy(b_npu->host_ptr(), bq.data(), bq.size());
        std::memset(c_npu->host_ptr(), 0, static_cast<std::size_t>(M) * N * sizeof(float));

        // Lightweight HostView for disjoint B slices
        struct LocalView final : public si::Buffer {
            si::Device& d; void* ptr; std::size_t sz;
            LocalView(si::Device& dev, void* p, std::size_t n) : d(dev), ptr(p), sz(n) {}
            si::Device& device() const noexcept override { return d; }
            std::size_t size_bytes() const noexcept override { return sz; }
            si::MemDomain domain() const noexcept override { return si::MemDomain::UnifiedShared; }
            void* host_ptr() const noexcept override { return ptr; }
            void* native_handle() const noexcept override { return ptr; }
        };

        si::Status gst = si::Status::ok(), nst = si::Status::ok();
        std::thread tg([&] {
            gst = vk->op_gemm(vk->default_stream(), *a_vk, *b_vk, *c_vk,
                              {.M = M, .N = n_gpu, .K = K, .trans_b = true, .b_dtype = si::DType::Q8_0, .ldc = N});
            if (gst) gst = vk->synchronize();
        });
        std::thread tn([&] {
            LocalView bv(*xdna, static_cast<uint8_t*>(b_npu->host_ptr()) + static_cast<std::size_t>(n_gpu) * rb,
                         static_cast<std::size_t>(n_npu) * rb);
            nst = xdna->op_gemm(xdna->default_stream(), *a_npu, bv, *c_npu,
                                {.M = M, .N = n_npu, .K = K, .trans_b = true, .b_dtype = si::DType::Q8_0,
                                 .ldc = N, .c_col_offset = n_gpu, .max_threads = 2u});
        });
        LocalView av_c(*cpu, a_npu->host_ptr(), a_npu->size_bytes());
        LocalView bv_c(*cpu, static_cast<uint8_t*>(b_npu->host_ptr()) + static_cast<std::size_t>(n_gpu + n_npu) * rb,
                       static_cast<std::size_t>(n_cpu) * rb);
        LocalView cv_c(*cpu, c_npu->host_ptr(), c_npu->size_bytes());
        si::Status cst = cpu->op_gemm(cpu->default_stream(), av_c, bv_c, cv_c,
                                      {.M = M, .N = n_cpu, .K = K, .trans_b = true, .b_dtype = si::DType::Q8_0,
                                       .ldc = N, .c_col_offset = n_gpu + n_npu, .max_threads = 3u});
        tn.join();
        tg.join();
        SI_CHECK(gst.is_ok());
        SI_CHECK(nst.is_ok());
        SI_CHECK(cst.is_ok());

        // Reference full GEMM on cpu:0
        auto ref_c = *cpu->allocate(static_cast<std::size_t>(M) * N * sizeof(float));
        LocalView bfull_c(*cpu, b_npu->host_ptr(), b_npu->size_bytes());
        SI_CHECK(cpu->op_gemm(cpu->default_stream(), av_c, bfull_c, *ref_c,
                              {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = si::DType::Q8_0}).is_ok());
        const auto* got = static_cast<const float*>(c_npu->host_ptr());
        const auto* ref = static_cast<const float*>(ref_c->host_ptr());
        float max_diff = 0.0f;
        for (std::size_t i = 0; i < static_cast<std::size_t>(M) * N; ++i) {
            max_diff = std::max(max_diff, std::fabs(got[i] - ref[i]));
        }
        std::cout << "  [OK] 3-way concurrent N-split (vulkan:0+xdna:0+cpu:0, 136x1536x512 Q8_0) max_diff=" << max_diff << "\n";
        SI_CHECK(max_diff < 0.08f);
    }

    // 8. True 3-way concurrent N-split (hip:0 + xdna:0 + cpu:0) using DeviceLocal GPU weights +
    //    UnifiedShared WB-cached A/C + compact co_tail_host B tail (exact production ffn_up contract!)
    if (si::Device* hip = reg.find_device("hip:0"); hip && reg.find_device("cpu:0")) {
        si::Device* cpu = reg.find_device("cpu:0");
        struct LocalView final : public si::Buffer {
            si::Device& d; void* ptr; std::size_t sz;
            LocalView(si::Device& dev, void* p, std::size_t n) : d(dev), ptr(p), sz(n) {}
            si::Device& device() const noexcept override { return d; }
            std::size_t size_bytes() const noexcept override { return sz; }
            si::MemDomain domain() const noexcept override { return si::MemDomain::UnifiedShared; }
            void* host_ptr() const noexcept override { return ptr; }
            void* native_handle() const noexcept override { return ptr; }
        };

        for (si::DType dt : {si::DType::Q8_0, si::DType::Q4_K, si::DType::Q5_K, si::DType::NVFP4}) {
            constexpr uint32_t M = 136, N = 1536, K = 512;
            constexpr uint32_t n_gpu = 512, n_npu = 512, n_cpu = 512;
            const std::size_t rb = si::dtype_nbytes(dt, K);

            auto a_sh = *hip->allocate(static_cast<std::size_t>(M) * K * sizeof(float), si::MemDomain::UnifiedShared);
            auto c_sh = *hip->allocate(static_cast<std::size_t>(M) * N * sizeof(float), si::MemDomain::UnifiedShared);
            auto g_dl = *hip->allocate(static_cast<std::size_t>(M) * N * sizeof(float), si::MemDomain::DeviceLocal);
            auto b_dl = *hip->allocate(static_cast<std::size_t>(N) * rb, si::MemDomain::DeviceLocal);
            SI_CHECK(a_sh->host_ptr() != nullptr && c_sh->host_ptr() != nullptr);

            auto* af = static_cast<float*>(a_sh->host_ptr());
            for (std::size_t i = 0; i < static_cast<std::size_t>(M) * K; ++i)
                af[i] = static_cast<float>(static_cast<int>((i * 19 + 5) % 23) - 11) * 0.03f;

            std::vector<uint8_t> bq(static_cast<std::size_t>(N) * rb);
            for (uint32_t r = 0; r < N; ++r) {
                if (dt == si::DType::Q8_0) {
                    for (uint32_t blk = 0; blk < K / 32u; ++blk) {
                        uint8_t* pblk = bq.data() + static_cast<std::size_t>(r) * rb + blk * 34u;
                        pblk[0] = 0x00; pblk[1] = 0x30; // 0.125
                        for (uint32_t j = 0; j < 32u; ++j)
                            pblk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(((r * 7 + blk * 13 + j * 3) % 19) - 9));
                    }
                } else if (dt == si::DType::NVFP4) {
                    for (uint32_t blk = 0; blk < K / 64u; ++blk) {
                        uint8_t* pblk = bq.data() + static_cast<std::size_t>(r) * rb + blk * 40u;
                        const float d = 0.25f;
                        std::memcpy(pblk, &d, 4);
                        pblk[4] = 0x38; pblk[5] = 0x3A; pblk[6] = 0x3C; pblk[7] = 0x38; // valid FP8 E4M3 scales
                        for (uint32_t j = 0; j < 32u; ++j)
                            pblk[8 + j] = static_cast<uint8_t>((((r + blk + j) & 0x0Fu) << 4u) | ((r * 3 + j) & 0x0Fu));
                    }
                } else if (dt == si::DType::Q5_K) {
                    for (uint32_t blk = 0; blk < K / 256u; ++blk) {
                        uint8_t* pblk = bq.data() + static_cast<std::size_t>(r) * rb + blk * 176u;
                        pblk[0] = 0x00; pblk[1] = 0x2C; // d = 0.0625
                        pblk[2] = 0x00; pblk[3] = 0x28; // dmin = 0.03125
                        for (uint32_t j = 0; j < 12u; ++j) pblk[4 + j] = static_cast<uint8_t>(1u + ((r + blk + j) & 7u));
                        for (uint32_t j = 0; j < 32u; ++j) pblk[16 + j] = static_cast<uint8_t>((r * 5 + j * 11) & 0xFFu);
                        for (uint32_t j = 0; j < 128u; ++j) pblk[48 + j] = static_cast<uint8_t>((((r + j) & 0xFu) << 4u) | ((r * 3 + j) & 0xFu));
                    }
                } else {
                    for (uint32_t blk = 0; blk < K / 256u; ++blk) {
                        uint8_t* pblk = bq.data() + static_cast<std::size_t>(r) * rb + blk * 144u;
                        pblk[0] = 0x00; pblk[1] = 0x30; pblk[2] = 0x00; pblk[3] = 0x2C;
                        for (uint32_t s_i = 0; s_i < 12u; ++s_i) pblk[4 + s_i] = static_cast<uint8_t>((r + blk + s_i * 5) & 0x3Fu);
                        for (uint32_t q_i = 0; q_i < 128u; ++q_i) pblk[16 + q_i] = static_cast<uint8_t>((r * 3 + q_i * 7) & 0xFFu);
                    }
                }
            }
            SI_CHECK(hip->copy_to_device(*b_dl, 0, bq.data(), bq.size()).is_ok());
            std::memset(c_sh->host_ptr(), 0, static_cast<std::size_t>(M) * N * sizeof(float));
            SI_CHECK(hip->synchronize().is_ok());

            // Compact host tail copy covering rows [n_gpu .. N)
            std::vector<uint8_t> co_tail(bq.begin() + static_cast<std::ptrdiff_t>(n_gpu * rb), bq.end());

            si::Status gst = si::Status::ok(), nst = si::Status::ok();
            std::thread tg([&] {
                // Mirror production: full gate GEMM + strided up[0..n_gpu) reusing cached A16!
                gst = hip->op_gemm(hip->default_stream(), *a_sh, *b_dl, *g_dl,
                                   {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = dt});
                if (gst) {
                    gst = hip->op_gemm(hip->default_stream(), *a_sh, *b_dl, *c_sh,
                                       {.M = M, .N = n_gpu, .K = K, .trans_b = true,
                                        .b_dtype = dt, .reuse_a_preq = true, .ldc = N});
                }
                if (gst) gst = hip->synchronize();
            });
            std::thread tn([&] {
                LocalView av(*xdna, a_sh->host_ptr(), a_sh->size_bytes());
                LocalView bv(*xdna, co_tail.data(), static_cast<std::size_t>(n_npu) * rb);
                LocalView cv(*xdna, c_sh->host_ptr(), c_sh->size_bytes());
                nst = xdna->op_gemm(xdna->default_stream(), av, bv, cv,
                                    {.M = M, .N = n_npu, .K = K, .trans_b = true, .b_dtype = dt,
                                     .ldc = N, .c_col_offset = n_gpu, .max_threads = 1u});
            });
            LocalView av_c(*cpu, a_sh->host_ptr(), a_sh->size_bytes());
            LocalView bv_c(*cpu, co_tail.data() + static_cast<std::size_t>(n_npu) * rb, static_cast<std::size_t>(n_cpu) * rb);
            LocalView cv_c(*cpu, c_sh->host_ptr(), c_sh->size_bytes());
            si::Status cst = cpu->op_gemm(cpu->default_stream(), av_c, bv_c, cv_c,
                                          {.M = M, .N = n_cpu, .K = K, .trans_b = true, .b_dtype = dt,
                                           .ldc = N, .c_col_offset = n_gpu + n_npu, .max_threads = 3u});
            tn.join();
            tg.join();
            SI_CHECK(gst.is_ok());
            SI_CHECK(nst.is_ok());
            SI_CHECK(cst.is_ok());

            auto ref_c = *cpu->allocate(static_cast<std::size_t>(M) * N * sizeof(float));
            LocalView bfull_c(*cpu, bq.data(), bq.size());
            SI_CHECK(cpu->op_gemm(cpu->default_stream(), av_c, bfull_c, *ref_c,
                                  {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = dt}).is_ok());
            const auto* got = static_cast<const float*>(c_sh->host_ptr());
            const auto* ref = static_cast<const float*>(ref_c->host_ptr());
            float max_diff = 0.0f, max_ref = 1e-6f;
            for (std::size_t i = 0; i < static_cast<std::size_t>(M) * N; ++i) {
                max_diff = std::max(max_diff, std::fabs(got[i] - ref[i]));
                max_ref = std::max(max_ref, std::fabs(ref[i]));
            }
            const float rel = max_diff / max_ref;
            std::cout << "  [OK] 3-way concurrent N-split (hip:0+xdna:0+cpu:0, 136x1536x512 "
                      << si::dtype_name(dt) << ") max_diff=" << max_diff << " rel=" << rel << "\n";
            SI_CHECK(rel < 0.01f);
        }
    }


    // 9. Verify xdna:0 AIE2 hardware + AVX-512 tail parity for MXFP4 (M=136 -> 128 AIE2 + 8 tail)
    if (si::Device* cpu = reg.find_device("cpu:0"); xdna && cpu) {
        constexpr uint32_t M = 136, N = 512, K = 512;
        const std::size_t rb = si::dtype_nbytes(si::DType::MXFP4, K);
        auto xa = *xdna->allocate(static_cast<std::size_t>(M) * K * sizeof(float), si::MemDomain::UnifiedShared);
        auto xb = *xdna->allocate(static_cast<std::size_t>(N) * rb, si::MemDomain::UnifiedShared);
        auto xc = *xdna->allocate(static_cast<std::size_t>(M) * N * sizeof(float), si::MemDomain::UnifiedShared);
        auto ca = *cpu->allocate(static_cast<std::size_t>(M) * K * sizeof(float));
        auto cb = *cpu->allocate(static_cast<std::size_t>(N) * rb);
        auto cc = *cpu->allocate(static_cast<std::size_t>(M) * N * sizeof(float));
        auto* af = static_cast<float*>(xa->host_ptr());
        for (std::size_t i = 0; i < static_cast<std::size_t>(M) * K; ++i)
            af[i] = static_cast<float>(static_cast<int>((i * 13 + 7) % 19) - 9) * 0.04f;
        auto* bp = static_cast<uint8_t*>(xb->host_ptr());
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t blk = 0; blk < K / 32u; ++blk) {
                uint8_t* pblk = bp + static_cast<std::size_t>(r) * rb + blk * 17u;
                pblk[0] = static_cast<uint8_t>(124u + ((r + blk) & 3u)); // E8M0 scale ~0.125..1.0
                for (uint32_t j = 0; j < 16u; ++j)
                    pblk[1 + j] = static_cast<uint8_t>((((r + j) & 0xFu) << 4u) | ((r * 3 + blk + j) & 0xFu));
            }
        }
        std::memcpy(ca->host_ptr(), xa->host_ptr(), ca->size_bytes());
        std::memcpy(cb->host_ptr(), xb->host_ptr(), cb->size_bytes());
        si::GemmParams gp{.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = si::DType::MXFP4};
        SI_CHECK(xdna->op_gemm(xdna->default_stream(), *xa, *xb, *xc, gp).is_ok());
        SI_CHECK(cpu->op_gemm(cpu->default_stream(), *ca, *cb, *cc, gp).is_ok());
        const auto* got = static_cast<const float*>(xc->host_ptr());
        const auto* ref = static_cast<const float*>(cc->host_ptr());
        float md = 0.0f, mr = 1e-6f;
        for (std::size_t i = 0; i < static_cast<std::size_t>(M) * N; ++i) {
            md = std::max(md, std::fabs(got[i] - ref[i]));
            mr = std::max(mr, std::fabs(ref[i]));
        }
        std::cout << "  [OK] xdna:0 AIE2 MXFP4 (136x512x512) vs cpu:0 rel=" << (md / mr) << "\n";
        SI_CHECK((md / mr) < 0.015f);
    }

    // 10. Verify hip:0 fused F16 preq in op_add_rmsnorm -> op_gemm (Q4_K, M=16, K=512) vs cpu:0
    if (si::Device* hip = reg.find_device("hip:0"); hip && reg.find_device("cpu:0")) {
        si::Device* cpu = reg.find_device("cpu:0");
        constexpr uint32_t M = 16, N = 256, K = 512;
        const std::size_t rb = si::dtype_nbytes(si::DType::Q4_K, K);
        std::vector<float> a_h(M * K), b_h(M * K), w_h(K);
        for (std::size_t i = 0; i < a_h.size(); ++i) {
            a_h[i] = std::sin(static_cast<float>(i) * 0.043f) * 0.6f;
            b_h[i] = std::cos(static_cast<float>(i) * 0.061f) * 0.4f;
        }
        for (uint32_t i = 0; i < K; ++i) w_h[i] = 0.9f + 0.1f * std::sin(static_cast<float>(i) * 0.07f);
        std::vector<uint8_t> wq(N * rb);
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t blk = 0; blk < K / 256u; ++blk) {
                uint8_t* pblk = wq.data() + static_cast<std::size_t>(r) * rb + blk * 144u;
                pblk[0] = 0x00; pblk[1] = 0x2C; pblk[2] = 0x00; pblk[3] = 0x28;
                for (uint32_t j = 0; j < 12u; ++j) pblk[4 + j] = static_cast<uint8_t>(1u + ((r + j) & 7u));
                for (uint32_t j = 0; j < 128u; ++j) pblk[16 + j] = static_cast<uint8_t>((((r + j) & 0xFu) << 4u) | ((r * 3 + j) & 0xFu));
            }
        }
        auto ga = *hip->allocate(M * K * 4), gb = *hip->allocate(M * K * 4), gw = *hip->allocate(K * 4);
        auto gh = *hip->allocate(M * K * 4), gy = *hip->allocate(M * K * 4), gwq = *hip->allocate(wq.size()), gc = *hip->allocate(M * N * 4);
        SI_CHECK(hip->copy_to_device(*ga, 0, a_h.data(), M * K * 4).is_ok());
        SI_CHECK(hip->copy_to_device(*gb, 0, b_h.data(), M * K * 4).is_ok());
        SI_CHECK(hip->copy_to_device(*gw, 0, w_h.data(), K * 4).is_ok());
        SI_CHECK(hip->copy_to_device(*gwq, 0, wq.data(), wq.size()).is_ok());
        SI_CHECK(hip->op_add_rmsnorm(hip->default_stream(), *ga, *gb, *gw, *gh, *gy,
                                     {.rows = M, .cols = K, .eps = 1e-6f, .add_one = false}).is_ok());
        SI_CHECK(hip->op_gemm(hip->default_stream(), *gy, *gwq, *gc,
                              {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = si::DType::Q4_K, .reuse_a_preq = true}).is_ok());
        SI_CHECK(hip->synchronize().is_ok());
        std::vector<float> got(M * N);
        SI_CHECK(hip->copy_from_device(got.data(), *gc, 0, M * N * 4).is_ok());

        auto ca = *cpu->allocate(M * K * 4), cb = *cpu->allocate(M * K * 4), cw = *cpu->allocate(K * 4);
        auto ch = *cpu->allocate(M * K * 4), cy = *cpu->allocate(M * K * 4), cwq = *cpu->allocate(wq.size()), cc = *cpu->allocate(M * N * 4);
        std::memcpy(ca->host_ptr(), a_h.data(), M * K * 4);
        std::memcpy(cb->host_ptr(), b_h.data(), M * K * 4);
        std::memcpy(cw->host_ptr(), w_h.data(), K * 4);
        std::memcpy(cwq->host_ptr(), wq.data(), wq.size());
        SI_CHECK(cpu->op_add_rmsnorm(cpu->default_stream(), *ca, *cb, *cw, *ch, *cy,
                                     {.rows = M, .cols = K, .eps = 1e-6f, .add_one = false}).is_ok());
        SI_CHECK(cpu->op_gemm(cpu->default_stream(), *cy, *cwq, *cc,
                              {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = si::DType::Q4_K}).is_ok());
        const auto* ref = static_cast<const float*>(cc->host_ptr());
        float md = 0.0f, mr = 1e-6f;
        for (std::size_t i = 0; i < M * N; ++i) {
            md = std::max(md, std::fabs(got[i] - ref[i]));
            mr = std::max(mr, std::fabs(ref[i]));
        }
        std::cout << "  [OK] hip:0 fused add_rmsnorm->F16 preq->Q4_K WMMA (16x256x512) rel=" << (md / mr) << "\n";
        SI_CHECK((md / mr) < 5e-3f);
    }

    std::cout << "PASS test_xdna_dmabuf\n";
    return 0;
}
