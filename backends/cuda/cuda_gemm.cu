#include "cuda_device.h"
#include "../common/ggml_gpu_kernels.h"

namespace si::cuda {

namespace {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
inline constexpr uint64_t nvfp4_plan_key(uint32_t m_key, uint32_t n_pad, uint32_t k,
                                         bool c_is_f16 = false) noexcept {
    return (c_is_f16 ? (1ULL << 63) : 0ULL) |
           (static_cast<uint64_t>(m_key) << 40) |
           (static_cast<uint64_t>(n_pad) << 20) |
           static_cast<uint64_t>(k);
}
#endif
} // namespace

void CudaDevice::init_gemm_runtime() {
    prewarm_cuda_kernel(reinterpret_cast<const void*>(si::gpu::k_dequant_q8_0_to_f16));
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    if (has_fp4_tc_) {
        prewarm_cuda_kernel(reinterpret_cast<const void*>(si::gpu::k_f32_to_nvfp4_swizzled_2d));
        prewarm_cuda_kernel(reinterpret_cast<const void*>(si::gpu::k_silu_mul_to_nvfp4_swizzled_2d));
    }
#endif
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    // Pre-warm cuBLASLt Blackwell NVFP4 cubin/JIT ONCE at init so Chunk 1 of prefill has ZERO 80ms cold spike!
    if (cublaslt_ && has_fp4_tc_) {
        // Compact ~23 MiB temporary prewarm (freed immediately) using runtime workspace size so even 8 GB Blackwell SKUs prewarm large-NK cubins cleanly.
        constexpr uint32_t kWm = 384u, kWn = 4096u, kWk = 4096u;
        constexpr std::size_t kWs = kNvfp4LtWsBytes;
        void *da = nullptr, *db = nullptr, *dc = nullptr, *dsa = nullptr, *dsb = nullptr, *dws = nullptr;
        if (cudaMalloc(&da, (kWm * kWk) / 2u) == cudaSuccess &&
            cudaMalloc(&db, (kWn * kWk) / 2u) == cudaSuccess &&
            cudaMalloc(&dc, kWm * kWn * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&dsa, si::gpu::nvfp4_sf_bytes(kWm, kWk)) == cudaSuccess &&
            cudaMalloc(&dsb, si::gpu::nvfp4_sf_bytes(kWn, kWk)) == cudaSuccess &&
            cudaMalloc(&dws, kWs) == cudaSuccess) {
            cudaMemsetAsync(da, 0, (kWm * kWk) / 2u, stream_->handle());
            cudaMemsetAsync(db, 0, (kWn * kWk) / 2u, stream_->handle());
            cudaMemsetAsync(dsa, 0, si::gpu::nvfp4_sf_bytes(kWm, kWk), stream_->handle());
            cudaMemsetAsync(dsb, 0, si::gpu::nvfp4_sf_bytes(kWn, kWk), stream_->handle());
            cublasLtMatmulDesc_t desc = nullptr;
            if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
                const cublasOperation_t opA = CUBLAS_OP_T, opB = CUBLAS_OP_N;
                const cublasLtMatmulMatrixScale_t sc = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
                (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
                (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
                (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sc, sizeof(sc));
                (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sc, sizeof(sc));
                (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dsb, sizeof(dsb));
                (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dsa, sizeof(dsa));
                cublasLtMatmulPreference_t pref = nullptr;
                if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                    (void)cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &kWs, sizeof(kWs));
                    const float alpha_v = 1.0f, beta_v = 0.0f;
                    // Pre-warm small/mid/large-M (16..384) and 1K/2K/4K-NK Blackwell FP4 TC cubins
                    // reusing the same scratch so first short or long prompt has zero JIT spike.
                    struct WarmShape { uint32_t m, n, k; };
                    static constexpr WarmShape kShapes[] = {
                        {16u, 1024u, 1024u}, {48u, 1024u, 1024u}, {112u, 1024u, 1024u},
                        {16u, 256u, 4096u}, {112u, 256u, 4096u}, {112u, 4096u, 1024u},
                        {112u, 512u, 2048u}, {112u, 2048u, 512u},
                        {128u, 2048u, 2048u}, {256u, 2048u, 2048u},
                        {144u, 4096u, 4096u}, {384u, 4096u, 4096u},
                    };
                    for (const auto& ws : kShapes) {
                        cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
                        if (cublasLtMatrixLayoutCreate(&layA, CUDA_R_4F_E2M1, ws.k, ws.n, ws.k) == CUBLAS_STATUS_SUCCESS &&
                            cublasLtMatrixLayoutCreate(&layB, CUDA_R_4F_E2M1, ws.k, ws.m, ws.k) == CUBLAS_STATUS_SUCCESS &&
                            cublasLtMatrixLayoutCreate(&layC, CUDA_R_32F, ws.n, ws.m, ws.n) == CUBLAS_STATUS_SUCCESS) {
                            cublasLtMatmulHeuristicResult_t heur{};
                            int found = 0;
                            if (cublasLtMatmulAlgoGetHeuristic(cublaslt_, desc, layA, layB, layC, layC, pref, 1, &heur, &found) == CUBLAS_STATUS_SUCCESS && found > 0) {
                                (void)cublasLtMatmul(cublaslt_, desc, &alpha_v, db, layA, da, layB, &beta_v, dc, layC, dc, layC, &heur.algo, dws, kWs, stream_->handle());
                            }
                        }
                        if (layC) cublasLtMatrixLayoutDestroy(layC);
                        if (layB) cublasLtMatrixLayoutDestroy(layB);
                        if (layA) cublasLtMatrixLayoutDestroy(layA);
                    }
                    (void)cudaStreamSynchronize(stream_->handle());
                    cublasLtMatmulPreferenceDestroy(pref);
                }
                cublasLtMatmulDescDestroy(desc);
            }
        }
        if (dws) cudaFree(dws);
        if (dsb) cudaFree(dsb);
        if (dsa) cudaFree(dsa);
        if (dc)  cudaFree(dc);
        if (db)  cudaFree(db);
        if (da)  cudaFree(da);
    }
#endif
}

StatusOr<BufferPtr> CudaDevice::upload_quantized_weight(DType dt, const void* src,
                                            uint64_t rows, uint64_t cols,
                                            MemDomain domain) {
    if (dt != DType::NVFP4 || domain != MemDomain::DeviceLocal ||
        !src || rows == 0u || cols == 0u || (cols & 63u) != 0u) {
        return Status::unimplemented("cuda upload_quantized_weight: fallback to raw");
    }
    const uint32_t N = static_cast<uint32_t>(rows);
    const uint32_t K = static_cast<uint32_t>(cols);
    const uint32_t nb64 = K >> 6u;
    const std::size_t total_blks = static_cast<std::size_t>(N) * nb64;
    const auto* blks = static_cast<const BlockNVFP4*>(src);
    const float d0 = blks[0].d;
    uint32_t d0_bits = 0u;
    std::memcpy(&d0_bits, &d0, sizeof(uint32_t));
    bool uniform_d = true;
    for (std::size_t i = 1u; i < total_blks; ++i) {
        uint32_t bi = 0u;
        std::memcpy(&bi, &blks[i].d, sizeof(uint32_t));
        if (bi != d0_bits) { uniform_d = false; break; }
    }
    if (!uniform_d) {
        return Status::unimplemented("cuda upload_quantized_weight: non-uniform NVFP4 d");
    }

    const uint32_t N_pad = (N + 15u) & ~15u;
    const std::size_t row_qs_b = static_cast<std::size_t>(K >> 1u);
    const std::size_t qs_bytes = (static_cast<std::size_t>(N_pad) * row_qs_b + 255ull) & ~255ull;
    const std::size_t sf_bytes = si::gpu::nvfp4_sf_bytes(N_pad, K);
    const std::size_t tot_bytes = qs_bytes + sf_bytes;

    std::vector<uint8_t> staged(tot_bytes, 0u);
    uint8_t* qs_dst = staged.data();
    auto* sf_dst32 = reinterpret_cast<uint32_t*>(staged.data() + qs_bytes);

    auto pack_rows = [&](uint32_t r_beg, uint32_t r_end) {
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const BlockNVFP4* brow = blks + static_cast<std::size_t>(r) * nb64;
            uint8_t* qrow = qs_dst + static_cast<std::size_t>(r) * row_qs_b;
            const uint32_t r_tile   = r >> 7u;
            const uint32_t r_loc    = r & 127u;
            const uint32_t row_grp  = r_loc & 31u;
            const uint32_t row_quad = r_loc >> 5u;
            const std::size_t tile_base = static_cast<std::size_t>(r_tile) * nb64;
            const std::size_t lane_off  = static_cast<std::size_t>(row_grp) * 4u + row_quad;
            for (uint32_t b = 0u; b < nb64; ++b) {
                std::memcpy(qrow + static_cast<std::size_t>(b) * 32u, brow[b].qs, 32u);
                uint32_t sw = 0u;
                std::memcpy(&sw, brow[b].sc, 4u);
                sf_dst32[(tile_base + b) * 128u + lane_off] = sw;
            }
        }
    };

    if (tot_bytes >= (4ull * 1024ull * 1024ull) && N >= 256u) {
        const uint32_t n_thr = std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
        std::vector<std::thread> workers;
        workers.reserve(n_thr);
        const uint32_t chunk = (N + n_thr - 1u) / n_thr;
        for (uint32_t t = 0u; t < n_thr; ++t) {
            const uint32_t rb = t * chunk;
            const uint32_t re = std::min<uint32_t>(N, rb + chunk);
            if (rb < re) workers.emplace_back(pack_rows, rb, re);
        }
        for (auto& w : workers) w.join();
    } else {
        pack_rows(0u, N);
    }

    auto buf_or = allocate(tot_bytes, MemDomain::DeviceLocal);
    if (!buf_or) return buf_or.status();
    Status st = copy_to_device(**buf_or, 0, staged.data(), tot_bytes);
    if (!st) return st;
    auto* cb = static_cast<CudaBuffer*>(buf_or->get());
    cb->set_nvfp4_meta(CudaBuffer::Nvfp4PlanarMeta{
        .active = true,
        .N = N,
        .N_pad = N_pad,
        .K = K,
        .sf_offset = qs_bytes,
        .scale2 = d0,
    });
    return buf_or;
}

bool CudaDevice::launch_cublas_gemm_ex(const void* b_ptr, cudaDataType_t b_type,
                                       const void* a_ptr, cudaDataType_t a_type,
                                       void* c_ptr, const GemmParams& p, cublasGemmAlgo_t algo) const {
    const float alpha_v = p.alpha;
    const float beta_v  = p.beta;
    return cublasGemmEx(
        cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
        static_cast<int>(p.N), static_cast<int>(p.M), static_cast<int>(p.K),
        &alpha_v,
        b_ptr, b_type, static_cast<int>(p.K),
        a_ptr, a_type, static_cast<int>(p.K),
        &beta_v,
        c_ptr, CUDA_R_32F, static_cast<int>(p.N),
        CUBLAS_COMPUTE_32F, algo) == CUBLAS_STATUS_SUCCESS;
}

bool CudaDevice::try_gemm_nvfp4_planar(const Buffer& a, const Buffer& b, Buffer& c,
                                       const GemmParams& p, Status& out_st) {
    // Native Compact Planar+Swizzled Blackwell NVFP4 path (36 B / 64 elems):
    //   - M >= 16: ZERO weight conversion! Passes qs & swizzled sf directly to cuBLASLt FP4 TC!
    //   - M = 1..15: Blackwell sm_120a cvt.rn.f16x2.e2m1x2 coalesced GEMV!
    if (p.b_dtype != DType::NVFP4 || !p.trans_b || (p.K & 63u) != 0u) return false;
    const auto& cb = static_cast<const CudaBuffer&>(b);
    const auto& pm = cb.nvfp4_meta();
    if (!pm.active || pm.N != p.N || pm.K != p.K) return false;

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    if (!nvfp4_lt_disabled() && cublaslt_ && has_fp4_tc_ &&
        nvfp4_lt_eligible(p.M, p.N, p.K)) {
        const uint32_t M_pad = (p.M + 15u) & ~15u;
        const uint32_t N_pad = pm.N_pad;
        const bool can_write_direct = (N_pad == p.N) && (p.beta == 0.0f) &&
                                      (c.size_bytes() >= static_cast<std::size_t>(M_pad) * p.N * sizeof(float));
        const bool need_pad = !can_write_direct && (M_pad != p.M || N_pad != p.N);
        const std::size_t c_pad_b = need_pad ? (static_cast<std::size_t>(M_pad) * N_pad * sizeof(float)) : 0u;
        const uint64_t key = nvfp4_plan_key(M_pad, N_pad, p.K);
        const bool lt_ready = ensure_nvfp4_lt_scratch(M_pad, p.K, c_pad_b) &&
                              (!capturing_graph_ || nvfp4_plan_cache_.find(key) != nvfp4_plan_cache_.end());
        if (lt_ready) {
            const bool reuse_a = p.reuse_a_preq && nvfp4_a_match(a, p.M, p.K) &&
                                 c.native_handle() != a.native_handle();
            if (!reuse_a) {
                const uint32_t k_sf_pad = ((p.K >> 4u) + 3u) & ~3u;
                dim3 qgrd((k_sf_pad + 255u) / 256u, p.M);
                si::gpu::k_f32_to_nvfp4_swizzled_2d<<<qgrd, 256u, 0, stream_->handle()>>>(
                    static_cast<const float*>(a.native_handle()),
                    static_cast<uint8_t*>(nvfp4_a_->native_handle()),
                    static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), p.M, M_pad, p.K);
                if (c.native_handle() != a.native_handle()) nvfp4_a_commit(a, p.M, p.K);
                else nvfp4_a_invalidate();
            }

            if (execute_nvfp4_plan(p.M, M_pad, p.N, N_pad, p.K, false,
                                   cb.native_handle(), cb.nvfp4_sf_raw(),
                                   nvfp4_a_->native_handle(), nvfp4_a_sf_->native_handle(),
                                   c.native_handle(), p.alpha * pm.scale2, p.beta,
                                   need_pad, kNvfp4LtWsBytes)) {
                out_st = check_launch();
                return true;
            }
        }
    }
#endif
    const float alpha_s2 = p.alpha * pm.scale2;
    const auto* a_ptr = static_cast<const float*>(a.native_handle());
    auto* c_ptr = static_cast<float*>(c.native_handle());
    if (p.M == 1u) {
        if (p.N <= 512u) {
            si::gpu::si_launch_pdl(has_pdl_, dim3(p.N), dim3(128u), stream_->handle(),
                si::gpu::k_gemv_nvfp4_planar_m1_1r,
                a_ptr, cb.nvfp4_qs_ptr(), cb.nvfp4_sf_ptr(), c_ptr, p.N, p.K, alpha_s2, p.beta);
        } else {
            si::gpu::si_launch_pdl(has_pdl_, dim3((p.N + 7u) / 8u), dim3(128u), stream_->handle(),
                si::gpu::k_gemv_nvfp4_planar_m1_2r,
                a_ptr, cb.nvfp4_qs_ptr(), cb.nvfp4_sf_ptr(), c_ptr, p.N, p.K, alpha_s2, p.beta);
        }
        out_st = check_launch();
        return true;
    }
    if (p.M >= 2u && p.M <= 16u) {
        const uint32_t gx = (p.N + 7u) / 8u;
        auto launch_mb = [&]<uint32_t MB>() {
            si::gpu::k_gemv_nvfp4_planar_mb<MB><<<gx, 128u, 0, stream_->handle()>>>(
                a_ptr, cb.nvfp4_qs_ptr(), cb.nvfp4_sf_ptr(), c_ptr, p.N, p.K, alpha_s2, p.beta);
        };
        dispatch_const_range<2u, 16u>(p.M, launch_mb);
        out_st = check_launch();
        return true;
    }
    si::gpu::k_gemv_nvfp4_planar_multi_m<<<dim3((p.N + 3u) / 4u, p.M), 128u, 0, stream_->handle()>>>(
        a_ptr, cb.nvfp4_qs_ptr(), cb.nvfp4_sf_ptr(), c_ptr, p.M, p.N, p.K, alpha_s2, p.beta);
    out_st = check_launch();
    return true;
}

bool CudaDevice::ensure_cublas_a_dt16(const Buffer& a, const Buffer& c, uint32_t M, uint32_t K,
                                      bool is_bf16, bool reuse_a_preq) {
    const std::size_t a_16_bytes = static_cast<std::size_t>(M) * K * sizeof(uint16_t);
    const void* prev_a = cublas_a_f16_ ? cublas_a_f16_->native_handle() : nullptr;
    if (!ensure_dev_buf_opt(cublas_a_f16_, a_16_bytes)) return false;
    if (cublas_a_f16_->native_handle() != prev_a) cublas_a_invalidate();
    const bool reuse_hit = reuse_a_preq &&
        (cublas_a_last_ptr_ == a.native_handle()) &&
        (cublas_a_last_m_ == M) && (cublas_a_last_k_ == K) &&
        (cublas_a_last_bf16_ == is_bf16) && (c.native_handle() != a.native_handle());
    if (!reuse_hit) {
        const std::size_t a_elems = static_cast<std::size_t>(M) * K;
        const uint32_t a_grd = static_cast<uint32_t>(((a_elems + 3u) / 4u + 255u) / 256u);
        if (is_bf16) {
            si::gpu::k_f32_to_bf16<<<a_grd, 256u, 0, stream_->handle()>>>(
                static_cast<const float*>(a.native_handle()),
                static_cast<uint16_t*>(cublas_a_f16_->native_handle()), a_elems);
        } else {
            si::gpu::k_f32_to_f16<<<a_grd, 256u, 0, stream_->handle()>>>(
                static_cast<const float*>(a.native_handle()),
                static_cast<half*>(cublas_a_f16_->native_handle()), a_elems);
        }
        if (c.native_handle() != a.native_handle()) {
            cublas_a_last_ptr_ = a.native_handle();
            cublas_a_last_m_ = M;
            cublas_a_last_k_ = K;
            cublas_a_last_bf16_ = is_bf16;
        } else {
            cublas_a_invalidate();
        }
    }
    return true;
}

bool CudaDevice::try_gemm_cublas_dt16(const Buffer& a, const Buffer& b, Buffer& c,
                                      const GemmParams& p, Status& out_st) {
    // Direct zero-weight-copy cuBLAS BF16 (sm_80+) / F16 (sm_60 P100 & sm_70+ Volta..Blackwell).
    // Gate on M >= 32 or (M >= 16 && N >= 1024) so tiny BF16 projections stay on zero-overhead k_gemm_bf16.
    if (!cublas_ || !has_fast_fp16_ || !p.trans_b ||
        !(p.M >= 32u || (p.M >= 16u && p.N >= 1024u)) ||
        !(p.b_dtype == DType::BF16 || p.b_dtype == DType::F16)) {
        return false;
    }
    const bool is_bf16 = (p.b_dtype == DType::BF16);
    if (is_bf16 && !has_int8_mma_) return false;
    if (!ensure_cublas_a_dt16(a, c, p.M, p.K, is_bf16, p.reuse_a_preq)) return false;
    const cudaDataType_t dt16 = is_bf16 ? CUDA_R_16BF : CUDA_R_16F;
    const cublasGemmAlgo_t algo = has_cublas_fp16_tc_ ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT;
    if (!launch_cublas_gemm_ex(b.native_handle(), dt16, cublas_a_f16_->native_handle(), dt16,
                               c.native_handle(), p, algo)) {
        return false;
    }
    out_st = check_launch();
    return true;
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
bool CudaDevice::try_gemm_nvfp4_dequant(const Buffer& a, const Buffer& b, Buffer& c,
                                        const GemmParams& p, Status& out_st) {
    // Blackwell sm_120+ Native NVFP4 (CUDA_R_4F_E2M1 + VEC16_UE4M3) cublasLtMatmul path.
    if (nvfp4_lt_disabled() || !cublaslt_ || !has_fp4_tc_ || !p.trans_b || capturing_graph_ ||
        !si::gpu::can_dequant_to_nvfp4(p.b_dtype) ||
        !(p.M >= 64u || (p.M >= 32u && (p.b_dtype == DType::NVFP4 || p.b_dtype == DType::NVFP4_SPLIT))) ||
        p.N < 256u || (p.K & 63u) != 0u) {
        return false;
    }
    const uint32_t M_pad = (p.M + 15u) & ~15u;
    const uint32_t N_pad = (p.N + 15u) & ~15u;
    const bool can_write_direct = (N_pad == p.N) && (p.beta == 0.0f) &&
                                  (c.size_bytes() >= static_cast<std::size_t>(M_pad) * p.N * sizeof(float));
    const bool need_pad = !can_write_direct && (M_pad != p.M || N_pad != p.N);
    constexpr std::size_t kWsBytes = kNvfp4LtWsBytes;
    if (!ensure_nvfp4_ab_scratch(M_pad, N_pad, p.K, need_pad, kWsBytes) ||
        !si::gpu::launch_dequant_to_nvfp4(
            p.b_dtype, stream_->handle(),
            static_cast<const uint8_t*>(b.native_handle()),
            static_cast<uint8_t*>(nvfp4_b_->native_handle()),
            static_cast<uint8_t*>(nvfp4_b_sf_->native_handle()), p.N, N_pad, p.K, p.nvfp4_uniform_d > 0.0f)) {
        return false;
    }
    const bool reuse_a = p.reuse_a_preq && nvfp4_a_match(a, p.M, p.K) &&
                         c.native_handle() != a.native_handle();
    if (!reuse_a) {
        const uint32_t k_sf_pad = ((p.K >> 4u) + 3u) & ~3u;
        dim3 qgrd((k_sf_pad + 255u) / 256u, p.M);
        si::gpu::k_f32_to_nvfp4_swizzled_2d<<<qgrd, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(a.native_handle()),
            static_cast<uint8_t*>(nvfp4_a_->native_handle()),
            static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), p.M, M_pad, p.K);
        if (c.native_handle() != a.native_handle()) nvfp4_a_commit(a, p.M, p.K);
        else nvfp4_a_invalidate();
    }

    const float alpha_v = (p.b_dtype == DType::NVFP4 && p.nvfp4_uniform_d > 0.0f)
                              ? (p.alpha * p.nvfp4_uniform_d) : p.alpha;
    if (!execute_nvfp4_plan(p.M, M_pad, p.N, N_pad, p.K, false,
                            nvfp4_b_->native_handle(), nvfp4_b_sf_->native_handle(),
                            nvfp4_a_->native_handle(), nvfp4_a_sf_->native_handle(),
                            c.native_handle(), alpha_v, p.beta,
                            need_pad, kWsBytes)) {
        return false;
    }
    out_st = check_launch();
    return true;
}
#endif

bool CudaDevice::try_gemm_cublas_dequant(const Buffer& a, const Buffer& b, Buffer& c,
                                         const GemmParams& p, Status& out_st) {
    if (!cublas_ || !p.trans_b || capturing_graph_) return false;
    // Fast cuBLAS FP16 path for quantized/low-precision prefill GEMMs on sm_60 (P100) & sm_70+.
    // Skip misaligned-N (N%8!=0) Q8_0 shapes when sm_80+ INT8 MMA is available.
    const bool cublas_q8_misaligned_n = (p.b_dtype == DType::Q8_0 && has_int8_mma_ &&
                                         (p.N & 7u) != 0u && (p.K & 63u) == 0u);
    if (has_fast_fp16_ && (p.M >= 32u || (p.M >= 16u && p.N >= 1024u)) && !cublas_q8_misaligned_n) {
        const std::size_t b_f16_bytes = static_cast<std::size_t>(p.N) * p.K * sizeof(half);
        const bool direct_f16 = (p.b_dtype == DType::F16);
        if (direct_f16 || b_f16_bytes <= max_deq_scratch_bytes_) {
            bool b_ready = direct_f16;
            const void* b_f16_ptr = direct_f16 ? b.native_handle() : nullptr;
            if (!direct_f16 && ensure_dev_buf_opt(cublas_b_f16_, b_f16_bytes)) {
                auto* b_dst = static_cast<half*>(cublas_b_f16_->native_handle());
                b_ready = si::gpu::launch_dequant_to_f16(
                    p.b_dtype, stream_->handle(),
                    static_cast<const uint8_t*>(b.native_handle()), b_dst, p.N, p.K);
                b_f16_ptr = b_dst;
            }
            if (b_ready && b_f16_ptr && ensure_cublas_a_dt16(a, c, p.M, p.K, false, p.reuse_a_preq)) {
                const cublasGemmAlgo_t algo = has_cublas_fp16_tc_ ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT;
                if (launch_cublas_gemm_ex(b_f16_ptr, CUDA_R_16F, cublas_a_f16_->native_handle(), CUDA_R_16F,
                                          c.native_handle(), p, algo)) {
                    out_st = check_launch();
                    return true;
                }
            }
        }
    }
    // Pascal sm_61 (GTX 1050..1080 Ti / P40) fast FP32 cuBLAS prefill fallback (avoids 1/64-rate FP16):
    if (!has_fast_fp16_ && p.M >= 16u) {
        const std::size_t b_f32_bytes = static_cast<std::size_t>(p.N) * p.K * sizeof(float);
        if (b_f32_bytes <= max_deq_scratch_bytes_) {
            if (ensure_dev_buf_opt(cublas_b_f32_, b_f32_bytes) && si::gpu::launch_dequant_to_f32(
                    p.b_dtype, stream_->handle(),
                    static_cast<const uint8_t*>(b.native_handle()),
                    static_cast<float*>(cublas_b_f32_->native_handle()), p.N, p.K)) {
                if (launch_cublas_gemm_ex(cublas_b_f32_->native_handle(), CUDA_R_32F,
                                          a.native_handle(), CUDA_R_32F,
                                          c.native_handle(), p, CUBLAS_GEMM_DEFAULT)) {
                    out_st = check_launch();
                    return true;
                }
            }
        }
    }
    return false;
}

bool CudaDevice::try_gemm_w8a8(const Buffer& a, const Buffer& b, Buffer& c,
                               const GemmParams& p, Status& out_st) {
    if (p.b_dtype != DType::I8 || p.w8a8_act_mode == W8A8ActMode::None) return false;
    if (!p.b_row_scales || !p.trans_b) {
        out_st = Status::invalid_argument("cuda W8A8 op_gemm requires trans_b=true and b_row_scales");
        return true;
    }
    const std::size_t q_bytes = static_cast<std::size_t>(p.M) * p.K;
    const std::size_t s_bytes = static_cast<std::size_t>(p.M) * sizeof(float);
    if (!ensure_dev_buf_opt(w8a8_a_i8_, q_bytes, q_bytes) ||
        !ensure_dev_buf_opt(w8a8_a_sc_, s_bytes, std::max<std::size_t>(s_bytes, 1024u))) {
        out_st = Status::out_of_memory("cuda W8A8 activation scratch allocation failed");
        return true;
    }
    uint32_t sbits = 0u;
    std::memcpy(&sbits, &p.a_static_scale, sizeof(sbits));
    const void* a_ptr = a.native_handle();
    const bool cache_hit = p.reuse_a_preq && w8a8_a_src_ == a_ptr &&
                           w8a8_a_m_ == p.M && w8a8_a_k_ == p.K &&
                           w8a8_a_mode_ == p.w8a8_act_mode &&
                           w8a8_a_policy_ == p.a_scale_policy_id &&
                           w8a8_a_sbits_ == sbits;
    auto* aq_ptr = static_cast<int8_t*>(w8a8_a_i8_->native_handle());
    auto* as_ptr = static_cast<float*>(w8a8_a_sc_->native_handle());
    if (!cache_hit) {
        si::gpu::launch_w8a8_quantize_a(stream_->handle(), static_cast<const float*>(a_ptr),
                                        aq_ptr, as_ptr, p.M, p.K,
                                        p.w8a8_act_mode, p.a_static_scale);
        if (c.native_handle() != a_ptr) {
            w8a8_a_src_ = a_ptr;
            w8a8_a_m_ = p.M;
            w8a8_a_k_ = p.K;
            w8a8_a_mode_ = p.w8a8_act_mode;
            w8a8_a_policy_ = p.a_scale_policy_id;
            w8a8_a_sbits_ = sbits;
        }
    }
    if (!si::gpu::launch_w8a8_gemm(stream_->handle(), aq_ptr, as_ptr,
                                   static_cast<const int8_t*>(b.native_handle()),
                                   static_cast<const float*>(p.b_row_scales->native_handle()),
                                   static_cast<float*>(c.native_handle()),
                                   p.M, p.N, p.K, p.ldc, p.c_col_offset,
                                   p.alpha, p.beta, has_int8_mma_)) {
        out_st = Status::unimplemented("cuda W8A8 op_gemm unsupported K (>131072)");
        return true;
    }
    out_st = check_launch();
    return true;
}

Status CudaDevice::op_gemm(Stream&, const Buffer& a, const Buffer& b, Buffer& c, const GemmParams& p) {
    if (p.M == 0 || p.N == 0 || p.K == 0) return Status::ok();
    ScopedQ8Invalidate inv_c_guard{this, &c};
    cudaSetDevice(dev_id_);
    const int prof_tag = (p.N >= 100000u) ? 5
                       : (p.b_dtype == DType::F32) ? 3
                       : (p.b_dtype == DType::Q5_K) ? 2
                       : 1;
    struct FlushOnExit {
        CudaDevice* d;
        bool do_flush;
        ~FlushOnExit() { if (do_flush) d->prof_flush(); }
    } flush_guard{this, prof_ops_ && p.N >= 100000u && p.M == prof_m_ && !capturing_graph_};
    ScopedEv ev_guard(*this, prof_tag, p.M == prof_m_);
    if (p.b_dtype == DType::F32) {
        return launch_f32_gemm(a, b, c, p);
    }
    Status fast_st = Status::ok();
    if (try_gemm_w8a8(a, b, c, p, fast_st)) return fast_st;
    if (try_gemm_nvfp4_planar(a, b, c, p, fast_st)) return fast_st;
    // Native CUDA MXFP8 GEMM: Blackwell/SM80+ FP16 Tensor Core BM=64,BN=64 (M >= 16) + fast vectorized GEMV (M < 16)
    if (p.trans_b && p.b_dtype == DType::MXFP8 && (p.K & 31u) == 0u && p.ldc == 0u && p.c_col_offset == 0u) {
        return launch_mxfp8_gemm(a, b, c, p);
    }
    if (try_gemm_cublas_dt16(a, b, c, p, fast_st)) return fast_st;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    if (try_gemm_nvfp4_dequant(a, b, c, p, fast_st)) return fast_st;
#endif
    if (try_gemm_cublas_dequant(a, b, c, p, fast_st)) return fast_st;

    const auto mma = has_tensor_cores_ ? si::gpu::GpuMmaKind::CudaWmma : si::gpu::GpuMmaKind::None;
    const bool want_q8_int8_mma = (p.b_dtype == DType::Q8_0 && has_int8_mma_ && p.M >= 13u && (p.K & 63u) == 0u);
    const int rad_ty_c = si::gpu::dtype_to_rad_ggml(p.b_dtype);
    const bool is_q8_fmt_c = (rad_ty_c >= RAD_GG_Q4_0 && rad_ty_c <= RAD_GG_IQ4_XS) ||
                             (rad_ty_c >= RAD_GG_IQ2_XXS && rad_ty_c <= RAD_GG_IQ3_XXS);
    const bool gemm_uses_q8 = ((p.K & 31u) == 0u) && (
        (p.b_dtype == DType::MXFP4 && p.M == 1u) ||
        (is_q8_fmt_c && p.M < 16u &&
         !(p.b_dtype == DType::Q4_K && p.M == 1u && (p.K & 255u) == 0u) &&
         !(p.b_dtype == DType::Q4_K && p.M >= 8u && has_tensor_cores_ && (p.K & 255u) == 0u) &&
         !(p.b_dtype == DType::Q5_K && p.M >= 13u && has_tensor_cores_ && (p.K & 255u) == 0u) &&
         !(p.b_dtype == DType::Q8_0 && p.M >= 13u && (p.K & 63u) == 0u && !has_int8_mma_)));
    const uint32_t a_elems = p.M * p.K;
    const bool can_reuse_q8 = gemm_uses_q8 && q8_preq_match(a, a_elems);
    bool populated_preq = false;
    RadGgmlQ8_1* q8_ptr = nullptr;
    if (can_reuse_q8) {
        q8_ptr = static_cast<RadGgmlQ8_1*>(q8_preq_buf_->native_handle());
    } else if (gemm_uses_q8 && p.M <= 12u && c.native_handle() != a.native_handle()) {
        q8_ptr = q8_preq_prepare(a_elems);
        if (q8_ptr) populated_preq = true;
    }
    if (!q8_ptr && (p.M < 16u || want_q8_int8_mma) && (p.K & 31u) == 0u) {
        const std::size_t q8_bytes = static_cast<std::size_t>(p.M) * (p.K >> 5) * sizeof(RadGgmlQ8_1);
        const std::size_t q8_alloc = (p.M <= 12u)
            ? std::max<std::size_t>(q8_bytes, static_cast<std::size_t>(12u) * (p.K >> 5) * sizeof(RadGgmlQ8_1))
            : q8_bytes;
        if (ensure_dev_buf_opt(q8_act_, q8_bytes, q8_alloc)) {
            q8_ptr = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
        }
    }
    if (!si::gpu::launch_ggml_gemm(p.b_dtype, stream_->handle(), mma,
                                   static_cast<const float*>(a.native_handle()),
                                   static_cast<const uint8_t*>(b.native_handle()),
                                   static_cast<float*>(c.native_handle()),
                                   p.M, p.N, p.K, p.alpha, p.beta, q8_ptr, has_int8_mma_, can_reuse_q8, 0u, num_sms_, has_pdl_)) {
        return Status::unimplemented(std::string("cuda op_gemm unsupported b_dtype: ") + dtype_name(p.b_dtype));
    }
    if (populated_preq) q8_preq_commit(a, a_elems);
    return check_launch();
}

Status CudaDevice::op_gemm_multi(Stream&, const Buffer& a,
                     const GemmMultiOut* outs, uint32_t count,
                     uint32_t M, uint32_t K) {
    if (!outs || count < 2u || M == 0u || K == 0u || (K & 31u) != 0u) {
        return Status::unimplemented("cuda op_gemm_multi unsupported shape");
    }
    struct InvalidateMulti {
        CudaDevice* d;
        const GemmMultiOut* outs;
        uint32_t count;
        ~InvalidateMulti() {
            for (uint32_t i = 0u; i < count; ++i) {
                if (outs[i].c) d->q8_preq_invalidate(*outs[i].c);
            }
        }
    } inv_multi_guard{this, outs, count};
    // Stage 3.3: Native SmoothQuant W8A8 multi-output GEMM (fused QKV / Gate+Up with per-output b_row_scales & policy-safe A reuse).
    if (outs[0].b_dtype == DType::I8 && outs[0].w8a8_act_mode != W8A8ActMode::None) {
        bool all_w8 = true;
        for (uint32_t i = 0u; i < count; ++i) {
            if (!outs[i].b || !outs[i].c || !outs[i].b_row_scales ||
                outs[i].b_dtype != DType::I8 || outs[i].w8a8_act_mode == W8A8ActMode::None) {
                all_w8 = false; break;
            }
        }
        if (all_w8) {
            cudaSetDevice(dev_id_);
            for (uint32_t i = 0u; i < count; ++i) {
                GemmParams gp{};
                gp.M = M;
                gp.N = outs[i].N;
                gp.K = K;
                gp.trans_b = true;
                gp.alpha = outs[i].alpha;
                gp.beta = outs[i].beta;
                gp.dtype = DType::F32;
                gp.b_dtype = DType::I8;
                gp.reuse_a_preq = (i > 0u);
                gp.ldc = outs[i].c_row_stride;
                gp.c_col_offset = outs[i].c_col_offset;
                gp.b_row_scales = outs[i].b_row_scales;
                gp.a_static_scale = outs[i].a_static_scale;
                gp.w8a8_act_mode = outs[i].w8a8_act_mode;
                gp.a_scale_policy_id = outs[i].a_scale_policy_id;
                Status fast_st = Status::ok();
                if (!try_gemm_w8a8(a, *outs[i].b, *outs[i].c, gp, fast_st)) {
                    return Status::unimplemented("cuda W8A8 op_gemm_multi failed");
                }
                if (!fast_st) return fast_st;
            }
            return Status::ok();
        }
    }
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    // Prefill / batch (M >= kNvfp4LtMinM) planar NVFP4 multi-output GEMM: quantizes A ONCE -> cuBLASLt FP4 TC for all outputs!
    ScopedEv ev_multi_guard(*this, 1, M == prof_m_);
    if (!nvfp4_lt_disabled() && M >= kNvfp4LtMinM && cublaslt_ && has_fp4_tc_ &&
        outs[0].b_dtype == DType::NVFP4 && (K & 63u) == 0u &&
        (M >= 13u || K >= 2048u)) {
        bool all_ok = true;
        uint32_t max_n_pad = 0u;
        const uint32_t M_pad = (M + 15u) & ~15u;
        for (uint32_t i = 0u; i < count; ++i) {
            if (!outs[i].b || !outs[i].c || outs[i].b_dtype != DType::NVFP4 ||
                !nvfp4_lt_eligible(M, outs[i].N, K) || outs[i].c_col_offset != 0u ||
                (outs[i].c_row_stride != 0u && outs[i].c_row_stride != outs[i].N)) {
                all_ok = false; break;
            }
            const auto& cb = static_cast<const CudaBuffer&>(*outs[i].b);
            const auto& pm = cb.nvfp4_meta();
            if (!pm.active || pm.N != outs[i].N || pm.K != K) { all_ok = false; break; }
            if (capturing_graph_) {
                const uint64_t key = nvfp4_plan_key(M_pad, pm.N_pad, K);
                if (nvfp4_plan_cache_.find(key) == nvfp4_plan_cache_.end()) { all_ok = false; break; }
            }
            max_n_pad = std::max(max_n_pad, pm.N_pad);
        }
        if (all_ok) {
            cudaSetDevice(dev_id_);
            bool any_pad = false;
            for (uint32_t i = 0u; i < count; ++i) {
                const auto& pm = static_cast<const CudaBuffer&>(*outs[i].b).nvfp4_meta();
                const bool can_dir = (pm.N_pad == outs[i].N) && (outs[i].beta == 0.0f) &&
                                     (outs[i].c->size_bytes() >= static_cast<std::size_t>(M_pad) * outs[i].N * sizeof(float));
                if (!can_dir && (M_pad != M || pm.N_pad != outs[i].N)) any_pad = true;
            }
            const std::size_t c_pad_b = any_pad ? (static_cast<std::size_t>(M_pad) * max_n_pad * sizeof(float)) : 0u;
            if (ensure_nvfp4_lt_scratch(M_pad, K, c_pad_b)) {
                const uint32_t k_sf_pad = ((K >> 4u) + 3u) & ~3u;
                dim3 qgrd((k_sf_pad + 255u) / 256u, M);
                si::gpu::k_f32_to_nvfp4_swizzled_2d<<<qgrd, 256u, 0, stream_->handle()>>>(
                    static_cast<const float*>(a.native_handle()),
                    static_cast<uint8_t*>(nvfp4_a_->native_handle()),
                    static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), M, M_pad, K);
                nvfp4_a_commit(a, M, K);

                bool all_lt_ok = true;
                for (uint32_t i = 0u; i < count; ++i) {
                    const auto& cb = static_cast<const CudaBuffer&>(*outs[i].b);
                    const auto& pm = cb.nvfp4_meta();
                    const uint32_t N_pad = pm.N_pad;
                    const bool can_dir = (N_pad == outs[i].N) && (outs[i].beta == 0.0f) &&
                                         (outs[i].c->size_bytes() >= static_cast<std::size_t>(M_pad) * outs[i].N * sizeof(float));
                    const bool need_pad = !can_dir && (M_pad != M || N_pad != outs[i].N);
                    if (!execute_nvfp4_plan(M, M_pad, outs[i].N, N_pad, K, false,
                                            cb.native_handle(), cb.nvfp4_sf_raw(),
                                            nvfp4_a_->native_handle(), nvfp4_a_sf_->native_handle(),
                                            outs[i].c->native_handle(), outs[i].alpha * pm.scale2, outs[i].beta,
                                            need_pad, kNvfp4LtWsBytes)) {
                        all_lt_ok = false; break;
                    }
                }
                if (all_lt_ok) return check_launch();
            }
        }
    }
#endif
    if (M > 12u) {
        return Status::unimplemented("cuda op_gemm_multi unsupported M > 12");
    }
    if (outs[0].b_dtype == DType::NVFP4 && count <= si::gpu::Nvfp4MultiDesc::kMaxOut && (K & 63u) == 0u) {
        si::gpu::Nvfp4MultiDesc desc{};
        desc.count = count;
        desc.prefix[0] = 0u;
        bool all_ok = true;
        for (uint32_t i = 0u; i < count; ++i) {
            if (!outs[i].b || !outs[i].c || outs[i].b_dtype != DType::NVFP4 ||
                outs[i].N == 0u || (outs[i].N & 1u) != 0u) {
                all_ok = false; break;
            }
            const auto& cb = static_cast<const CudaBuffer&>(*outs[i].b);
            const auto& pm = cb.nvfp4_meta();
            if (!pm.active || pm.N != outs[i].N || pm.K != K) { all_ok = false; break; }
            desc.Qs[i]        = cb.nvfp4_qs_ptr();
            desc.Sf[i]        = cb.nvfp4_sf_ptr();
            desc.C[i]         = static_cast<float*>(outs[i].c->native_handle());
            desc.prefix[i+1u] = desc.prefix[i] + outs[i].N;
            desc.c_col_off[i] = outs[i].c_col_offset;
            desc.c_stride[i]  = (outs[i].c_row_stride > 0u) ? outs[i].c_row_stride : outs[i].N;
            desc.alpha_s2[i]  = outs[i].alpha * pm.scale2;
            desc.beta[i]      = outs[i].beta;
        }
        if (all_ok) {
            cudaSetDevice(dev_id_);
            const uint32_t total_N = desc.prefix[count];
            const uint32_t gx = (total_N + 7u) / 8u;
            const auto* a_ptr = static_cast<const float*>(a.native_handle());
            auto launch_m = [&]<uint32_t MB>() {
                si::gpu::k_gemv_nvfp4_planar_multi_out<MB><<<gx, 128u, 0, stream_->handle()>>>(a_ptr, desc, K);
            };
            dispatch_const_range<1u, 12u>(M, launch_m);
            return check_launch();
        }
        return Status::unimplemented("cuda op_gemm_multi NVFP4 requires planar weights with even N");
    }
    if (count > si::gpu::Q8MultiDesc::kMaxOut) {
        return Status::unimplemented("cuda op_gemm_multi unsupported count");
    }
    si::gpu::Q8MultiDesc desc{};
    desc.count = count;
    desc.prefix[0] = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        if (!outs[i].b || !outs[i].c || outs[i].b_dtype != DType::Q8_0 || outs[i].N == 0u) {
            return Status::unimplemented("cuda op_gemm_multi requires non-empty Q8_0 outputs");
        }
        desc.B[i]         = static_cast<const uint8_t*>(outs[i].b->native_handle());
        desc.C[i]         = static_cast<float*>(outs[i].c->native_handle());
        desc.prefix[i+1u] = desc.prefix[i] + outs[i].N;
        desc.c_col_off[i] = outs[i].c_col_offset;
        desc.c_stride[i]  = (outs[i].c_row_stride > 0u) ? outs[i].c_row_stride : outs[i].N;
        desc.alpha[i]     = outs[i].alpha;
        desc.beta[i]      = outs[i].beta;
    }
    cudaSetDevice(dev_id_);
    const uint32_t a_elems = M * K;
    const bool reuse_q8 = q8_preq_match(a, a_elems);
    bool populated_preq = false;
    RadGgmlQ8_1* q8_ptr = nullptr;
    if (reuse_q8) {
        q8_ptr = static_cast<RadGgmlQ8_1*>(q8_preq_buf_->native_handle());
    } else {
        q8_ptr = q8_preq_prepare(a_elems);
        if (q8_ptr) {
            populated_preq = true;
        } else {
            const std::size_t q8_bytes = static_cast<std::size_t>(M) * (K >> 5) * sizeof(RadGgmlQ8_1);
            const std::size_t q8_alloc = std::max<std::size_t>(
                q8_bytes, static_cast<std::size_t>(12u) * (K >> 5) * sizeof(RadGgmlQ8_1));
            if (Status st = ensure_dev_buf(q8_act_, q8_bytes, q8_alloc); !st) return st;
            q8_ptr = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
        }
    }
    if (!si::gpu::launch_ggml_q8_0_multi(stream_->handle(),
                                         static_cast<const float*>(a.native_handle()),
                                         desc, M, K, q8_ptr, reuse_q8)) {
        return Status::unimplemented("cuda op_gemm_multi launch failed");
    }
    if (populated_preq) q8_preq_commit(a, a_elems);
    return check_launch();
}

Status CudaDevice::op_silu_mul_gemm(Stream&, const Buffer& gate, const Buffer& up,
                        const Buffer& w_down, Buffer& out,
                        uint32_t M, uint32_t N, uint32_t K,
                        DType down_dt, float alpha, bool gelu) {
    q8_preq_invalidate(out);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    if (nvfp4_lt_disabled() || !cublaslt_ || !has_fp4_tc_ || (K & 63u) != 0u || M == 0u || N == 0u) {
        return Status::unimplemented("cuda op_silu_mul_gemm unsupported");
    }
    const auto& cb = static_cast<const CudaBuffer&>(w_down);
    const auto& pm = cb.nvfp4_meta();
    const bool is_planar = (down_dt == DType::NVFP4 && pm.active && pm.N == N && pm.K == K &&
                            nvfp4_lt_eligible(M, N, K));
    const bool is_dequant = !is_planar && !capturing_graph_ &&
                            si::gpu::can_dequant_to_nvfp4(down_dt) &&
                            (M >= 64u || (M >= 32u && (down_dt == DType::NVFP4 || down_dt == DType::NVFP4_SPLIT))) &&
                            N >= 256u;
    if (!is_planar && !is_dequant) {
        return Status::unimplemented("cuda op_silu_mul_gemm unsupported shape/dtype");
    }
    cudaSetDevice(dev_id_);
    ScopedEv ev_guard(*this, 1, M == prof_m_);
    const uint32_t M_pad = (M + 15u) & ~15u;
    const uint32_t N_pad = is_planar ? pm.N_pad : ((N + 15u) & ~15u);
    const bool can_write_direct = (N_pad == N) &&
                                  (out.size_bytes() >= static_cast<std::size_t>(M_pad) * N * sizeof(float));
    const bool need_pad = !can_write_direct && (M_pad != M || N_pad != N);
    const void* b_mat = nullptr;
    const void* b_sf  = nullptr;
    std::size_t ws_bytes = kNvfp4LtWsBytes;
    float eff_alpha = alpha;
    if (is_planar) {
        const std::size_t c_pad_b = need_pad ? (static_cast<std::size_t>(M_pad) * N_pad * sizeof(float)) : 0u;
        if (!ensure_nvfp4_lt_scratch(M_pad, K, c_pad_b)) {
            return Status::unimplemented("cuda op_silu_mul_gemm scratch unavailable");
        }
        b_mat = cb.native_handle();
        b_sf  = cb.nvfp4_sf_raw();
        eff_alpha = alpha * pm.scale2;
    } else {
        if (!ensure_nvfp4_ab_scratch(M_pad, N_pad, K, need_pad, ws_bytes) ||
            !si::gpu::launch_dequant_to_nvfp4(
                down_dt, stream_->handle(),
                static_cast<const uint8_t*>(w_down.native_handle()),
                static_cast<uint8_t*>(nvfp4_b_->native_handle()),
                static_cast<uint8_t*>(nvfp4_b_sf_->native_handle()), N, N_pad, K, false)) {
            return Status::unimplemented("cuda op_silu_mul_gemm dequant scratch unavailable");
        }
        b_mat = nvfp4_b_->native_handle();
        b_sf  = nvfp4_b_sf_->native_handle();
    }
    const uint32_t k_sf_pad = ((K >> 4u) + 3u) & ~3u;
    dim3 qgrd((k_sf_pad + 255u) / 256u, M);
    nvfp4_a_invalidate();
    si::gpu::k_silu_mul_to_nvfp4_swizzled_2d<<<qgrd, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(gate.native_handle()),
        static_cast<const float*>(up.native_handle()),
        static_cast<uint8_t*>(nvfp4_a_->native_handle()),
        static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()),
        M, M_pad, K, gelu ? 1u : 0u);
    if (!execute_nvfp4_plan(M, M_pad, N, N_pad, K, false,
                            b_mat, b_sf,
                            nvfp4_a_->native_handle(), nvfp4_a_sf_->native_handle(),
                            out.native_handle(), eff_alpha, 0.0f,
                            need_pad, ws_bytes)) {
        return Status::device_error("cuda op_silu_mul_gemm cublasLtMatmul failed");
    }
    return check_launch();
#else
    (void)gate; (void)up; (void)w_down; (void)out;
    (void)M; (void)N; (void)K; (void)down_dt; (void)alpha; (void)gelu;
    return Status::unimplemented("cuda op_silu_mul_gemm requires CUDA 12.8+");
#endif
}

Status CudaDevice::op_fused_gate_up_silu(Stream&, const Buffer& x,
                             const Buffer& w_gate, const Buffer& w_up, Buffer& act,
                             uint32_t M, uint32_t FF, uint32_t H,
                             DType gate_dt, DType up_dt, bool gelu) {
    if (M == 0u || FF == 0u || H == 0u || gate_dt != up_dt) {
        return Status::unimplemented("cuda op_fused_gate_up_silu unsupported shape/dtype");
    }
    if (gate_dt == DType::Q8_0 && M == 1u && (H & 31u) == 0u) {
        cudaSetDevice(dev_id_);
        ScopedEv ev_guard(*this, 1, M == prof_m_);
        const bool hit_x = q8_preq_match(x, H);
        RadGgmlQ8_1* q8_ptr = nullptr;
        if (hit_x) {
            q8_ptr = static_cast<RadGgmlQ8_1*>(q8_preq_buf_->native_handle());
        } else {
            const uint32_t total_slabs = H >> 5u;
            const std::size_t q8_b = static_cast<std::size_t>(total_slabs) * sizeof(RadGgmlQ8_1);
            if (Status st = ensure_dev_buf(q8_act_, q8_b,
                    static_cast<std::size_t>(12u) * total_slabs * sizeof(RadGgmlQ8_1),
                    "cuda op_fused_gate_up_silu q8_act_ missing in graph"); !st) return st;
            q8_ptr = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
            si::gpu::k_quantize_q8_1<<<(total_slabs + 3u) / 4u, 128u, 0, stream_->handle()>>>(
                static_cast<const float*>(x.native_handle()), q8_ptr, total_slabs);
        }
        const std::size_t rb = dtype_nbytes(DType::Q8_0, H);
        if ((FF & 31u) == 0u && FF > 1152u) {
            const std::size_t out_q8_b = static_cast<std::size_t>(FF >> 5u) * sizeof(RadGgmlQ8_1);
            // Double-buffer output Q8_1 so out_q8 never aliases q8_ptr when hit_x is true!
            BufferPtr& dst_slot = hit_x ? q8_act_ : q8_preq_buf_;
            RadGgmlQ8_1* out_q8 = ensure_dev_buf_opt(dst_slot, out_q8_b,
                    static_cast<std::size_t>(12u) * 1024u * sizeof(RadGgmlQ8_1))
                ? static_cast<RadGgmlQ8_1*>(dst_slot->native_handle()) : nullptr;
            if (FF <= 6144u) {
                si::gpu::k_fused_gate_up_silu_q8_0_m1_q8out<true><<<FF >> 5u, 512u, 0, stream_->handle()>>>(
                    q8_ptr,
                    static_cast<const uint8_t*>(w_gate.native_handle()),
                    static_cast<const uint8_t*>(w_up.native_handle()),
                    static_cast<float*>(act.native_handle()),
                    out_q8, FF, H, rb, gelu ? 1u : 0u);
            } else {
                si::gpu::k_fused_gate_up_silu_q8_0_m1_q8out<false><<<FF >> 5u, 512u, 0, stream_->handle()>>>(
                    q8_ptr,
                    static_cast<const uint8_t*>(w_gate.native_handle()),
                    static_cast<const uint8_t*>(w_up.native_handle()),
                    static_cast<float*>(act.native_handle()),
                    out_q8, FF, H, rb, gelu ? 1u : 0u);
            }
            if (out_q8) {
                if (hit_x) std::swap(q8_preq_buf_, q8_act_);
                q8_preq_commit(act, FF);
            } else {
                q8_preq_invalidate(act);
            }
        } else {
            si::gpu::k_fused_gate_up_silu_q8_0_m1<<<(FF + 3u) / 4u, 128u, 0, stream_->handle()>>>(
                q8_ptr,
                static_cast<const uint8_t*>(w_gate.native_handle()),
                static_cast<const uint8_t*>(w_up.native_handle()),
                static_cast<float*>(act.native_handle()),
                FF, H, rb, gelu ? 1u : 0u);
            q8_preq_invalidate(act);
        }
        return check_launch();
    }
    if (gate_dt == DType::Q4_K && M == 1u && (H & 255u) == 0u) {
        cudaSetDevice(dev_id_);
        ScopedEv ev_guard(*this, 1, M == prof_m_);
        si::gpu::k_fused_gate_up_silu_q4_k_m1<<<(FF + 3u) / 4u, 128u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()),
            static_cast<const uint8_t*>(w_gate.native_handle()),
            static_cast<const uint8_t*>(w_up.native_handle()),
            static_cast<float*>(act.native_handle()),
            FF, H, gelu ? 1u : 0u);
        q8_preq_invalidate(act);
        return check_launch();
    }
    if (gate_dt != DType::NVFP4 || M > 8u || (H & 63u) != 0u) {
        return Status::unimplemented("cuda op_fused_gate_up_silu unsupported shape/dtype");
    }
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    // On Blackwell FP4 TC, M >= kNvfp4LtMinM is 2-4.6x faster via op_gemm_multi + op_silu_mul_gemm than SIMT GEMV.
    if (!nvfp4_lt_disabled() && cublaslt_ && has_fp4_tc_ && nvfp4_lt_eligible(M, FF, H)) {
        return Status::unimplemented("cuda op_fused_gate_up_silu deferring M>=3 planar NVFP4 to cuBLASLt FP4 TC");
    }
#endif
    q8_preq_invalidate(act);
    cudaSetDevice(dev_id_);
    ScopedEv ev_guard(*this, 1, M == prof_m_);
    const auto& cbg = static_cast<const CudaBuffer&>(w_gate);
    const auto& cbu = static_cast<const CudaBuffer&>(w_up);
    const auto& pmg = cbg.nvfp4_meta();
    const auto& pmu = cbu.nvfp4_meta();
    if (pmg.active && pmu.active && pmg.N == FF && pmg.K == H && pmu.N == FF && pmu.K == H) {
        const uint32_t gx = (FF + 3u) / 4u;
        const auto* x_ptr = static_cast<const float*>(x.native_handle());
        auto* act_ptr = static_cast<float*>(act.native_handle());
        const uint32_t gf = gelu ? 1u : 0u;
        auto launch_gu = [&]<uint32_t MB>() {
            si::gpu::k_fused_gate_up_silu_nvfp4_planar<MB><<<gx, 128u, 0, stream_->handle()>>>(
                x_ptr, cbg.nvfp4_qs_ptr(), cbg.nvfp4_sf_ptr(), pmg.scale2,
                cbu.nvfp4_qs_ptr(), cbu.nvfp4_sf_ptr(), pmu.scale2,
                act_ptr, FF, H, gf);
        };
        dispatch_const_range<1u, 8u>(M, launch_gu);
        return check_launch();
    }
    if (M == 1u && !pmg.active && !pmu.active) {
        si::gpu::k_fused_gate_up_silu_nvfp4_m1<<<(FF + 3u) / 4u, 128u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()),
            static_cast<const uint8_t*>(w_gate.native_handle()),
            static_cast<const uint8_t*>(w_up.native_handle()),
            static_cast<float*>(act.native_handle()),
            FF, H, gelu ? 1u : 0u);
        return check_launch();
    }
    return Status::unimplemented("cuda op_fused_gate_up_silu unsupported layout");
}

Status CudaDevice::op_fused_qkv(Stream& s, const Buffer& x,
                    const Buffer& wq, const Buffer& wk, const Buffer& wv,
                    Buffer& q, Buffer& k, Buffer& v,
                    uint32_t M, uint32_t Q_dim, uint32_t KV_dim, uint32_t H,
                    DType q_dt, DType k_dt, DType v_dt) {
    ScopedQ8Invalidate inv_qkv_guard{this, &q, &k, &v};
    if (M == 0u || (Q_dim & 1u) != 0u || (KV_dim & 1u) != 0u) {
        return Status::unimplemented("cuda op_fused_qkv unsupported shape");
    }
    if (M == 1u && q_dt == DType::Q4_K && k_dt == DType::Q4_K &&
        (v_dt == DType::Q4_K || v_dt == DType::Q6_K) && (H & 255u) == 0u) {
        cudaSetDevice(dev_id_);
        ScopedEv ev_guard(*this, 1, M == prof_m_);
        si::gpu::k_fused_qkv_q4_k_m1<<<(Q_dim + 2u * KV_dim + 7u) / 8u, 128u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()),
            static_cast<const uint8_t*>(wq.native_handle()),
            static_cast<const uint8_t*>(wk.native_handle()),
            static_cast<const uint8_t*>(wv.native_handle()),
            static_cast<float*>(q.native_handle()),
            static_cast<float*>(k.native_handle()),
            static_cast<float*>(v.native_handle()),
            Q_dim, KV_dim, H, (v_dt == DType::Q6_K) ? 1u : 0u);
        return check_launch();
    }
    if (M == 1u && q_dt == DType::Q8_0 && k_dt == DType::Q8_0 && v_dt == DType::Q8_0 && (H & 31u) == 0u) {
        cudaSetDevice(dev_id_);
        ScopedEv ev_guard(*this, 1, M == prof_m_);
        RadGgmlQ8_1* q8_ptr = nullptr;
        if (q8_preq_match(x, H)) {
            q8_ptr = static_cast<RadGgmlQ8_1*>(q8_preq_buf_->native_handle());
        } else {
            const uint32_t total_slabs = H >> 5u;
            const std::size_t q8_b = static_cast<std::size_t>(total_slabs) * sizeof(RadGgmlQ8_1);
            if (Status st = ensure_dev_buf(q8_act_, q8_b,
                    static_cast<std::size_t>(12u) * total_slabs * sizeof(RadGgmlQ8_1),
                    "cuda op_fused_qkv q8_act_ missing in graph"); !st) return st;
            q8_ptr = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
            si::gpu::k_quantize_q8_1<<<(total_slabs + 3u) / 4u, 128u, 0, stream_->handle()>>>(
                static_cast<const float*>(x.native_handle()), q8_ptr, total_slabs);
        }
        const std::size_t rb = dtype_nbytes(DType::Q8_0, H);
        si::gpu::k_fused_qkv_q8_0_m1<<<(Q_dim + 2u * KV_dim + 7u) / 8u, 128u, 0, stream_->handle()>>>(
            q8_ptr,
            static_cast<const uint8_t*>(wq.native_handle()),
            static_cast<const uint8_t*>(wk.native_handle()),
            static_cast<const uint8_t*>(wv.native_handle()),
            static_cast<float*>(q.native_handle()),
            static_cast<float*>(k.native_handle()),
            static_cast<float*>(v.native_handle()),
            Q_dim, KV_dim, H, rb);
        return check_launch();
    }
    if (q_dt != DType::NVFP4 || k_dt != DType::NVFP4 || v_dt != DType::NVFP4 || (H & 63u) != 0u) {
        return Status::unimplemented("cuda op_fused_qkv unsupported shape/dtype");
    }
    const auto& cbq = static_cast<const CudaBuffer&>(wq);
    if (cbq.nvfp4_meta().active) {
        const GemmMultiOut outs[3] = {
            {&wq, &q, Q_dim, 0u, Q_dim, q_dt, 1.0f, 0.0f},
            {&wk, &k, KV_dim, 0u, KV_dim, k_dt, 1.0f, 0.0f},
            {&wv, &v, KV_dim, 0u, KV_dim, v_dt, 1.0f, 0.0f},
        };
        return op_gemm_multi(s, x, outs, 3u, M, H);
    }
    if (M > 12u) {
        return Status::unimplemented("cuda op_fused_qkv unsupported M > 12");
    }
    if (M == 1u) {
        cudaSetDevice(dev_id_);
        ScopedEv ev_guard(*this, 1, true);
        si::gpu::k_fused_qkv_nvfp4_m1<<<(Q_dim + 2u * KV_dim + 7u) / 8u, 128u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()),
            static_cast<const uint8_t*>(wq.native_handle()),
            static_cast<const uint8_t*>(wk.native_handle()),
            static_cast<const uint8_t*>(wv.native_handle()),
            static_cast<float*>(q.native_handle()),
            static_cast<float*>(k.native_handle()),
            static_cast<float*>(v.native_handle()),
            Q_dim, KV_dim, H);
        return check_launch();
    }
    return Status::unimplemented("cuda op_fused_qkv unsupported layout");
}

Status CudaDevice::op_embedding(Stream&, const Buffer& table, const Buffer& token_ids,
                    Buffer& out, const EmbeddingParams& p) {
    q8_preq_invalidate(out);
    if (p.tokens == 0 || p.hidden_dim == 0) return Status::ok();
    cudaSetDevice(dev_id_);
    if (!si::gpu::launch_ggml_embedding(p.weight_dtype, stream_->handle(),
                                        static_cast<const uint8_t*>(table.native_handle()),
                                        static_cast<const int32_t*>(token_ids.native_handle()),
                                        static_cast<float*>(out.native_handle()),
                                        p.tokens, p.hidden_dim, p.vocab_size, p.scale)) {
        return Status::unimplemented(std::string("cuda op_embedding unsupported dtype: ") + dtype_name(p.weight_dtype));
    }
    return check_launch();
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080

bool CudaDevice::try_nvfp4_gemm_raw(const void* a_ptr, bool a_is_f16,
                        const void* b_ptr, DType b_dtype,
                        void* c_ptr, bool c_is_f16,
                        uint32_t M, uint32_t N, uint32_t K,
                        float alpha_v, float beta_v,
                        bool a_already_nvfp4,
                        uint32_t c_row_stride) {
    if (nvfp4_lt_disabled() || !cublaslt_ || !has_fp4_tc_ || capturing_graph_ ||
        M < 64u || N < 256u || (K & 63u) != 0u) {
        return false;
    }
    const uint32_t M_pad = (M + 15u) & ~15u;
    const uint32_t N_pad = (N + 15u) & ~15u;
    const bool direct_c = (beta_v == 0.0f) &&
                          ((c_is_f16 && N_pad == N) || (!c_is_f16 && c_row_stride == N_pad));
    const bool need_pad = !direct_c && (M_pad != M || N_pad != N);
    if (c_is_f16 && need_pad) return false;
    constexpr std::size_t kWsBytes = kNvfp4LtWsBytes;
    if (!ensure_nvfp4_ab_scratch(M_pad, N_pad, K, need_pad, kWsBytes)) {
        return false;
    }
    if (!si::gpu::launch_dequant_to_nvfp4(
            b_dtype, stream_->handle(),
            static_cast<const uint8_t*>(b_ptr),
            static_cast<uint8_t*>(nvfp4_b_->native_handle()),
            static_cast<uint8_t*>(nvfp4_b_sf_->native_handle()), N, N_pad, K)) {
        return false;
    }
    if (!a_already_nvfp4) {
        nvfp4_a_invalidate();
        if (a_is_f16) {
            const std::size_t a_blks = si::gpu::nvfp4_sf_bytes(M_pad, K);
            si::gpu::k_f16_to_nvfp4_swizzled<<<static_cast<uint32_t>((a_blks + 255u) / 256u), 256u, 0, stream_->handle()>>>(
                static_cast<const __half*>(a_ptr),
                static_cast<uint8_t*>(nvfp4_a_->native_handle()),
                static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), M, M_pad, K);
        } else {
            const uint32_t k_sf_pad = ((K >> 4u) + 3u) & ~3u;
            dim3 qgrd((k_sf_pad + 255u) / 256u, M);
            si::gpu::k_f32_to_nvfp4_swizzled_2d<<<qgrd, 256u, 0, stream_->handle()>>>(
                static_cast<const float*>(a_ptr),
                static_cast<uint8_t*>(nvfp4_a_->native_handle()),
                static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), M, M_pad, K);
        }
    }
    return execute_nvfp4_plan(M, M_pad, N, N_pad, K, c_is_f16,
                              nvfp4_b_->native_handle(), nvfp4_b_sf_->native_handle(),
                              nvfp4_a_->native_handle(), nvfp4_a_sf_->native_handle(),
                              c_ptr, alpha_v, beta_v, need_pad, kWsBytes);
}
#endif

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
bool CudaDevice::ensure_nvfp4_lt_scratch(uint32_t M_pad, uint32_t K, std::size_t c_pad_b) {
    const std::size_t a_fp4_b = (static_cast<std::size_t>(M_pad) * K) >> 1u;
    const std::size_t a_sf_b  = si::gpu::nvfp4_sf_bytes(M_pad, K);
    const void* prev_a = nvfp4_a_ ? nvfp4_a_->native_handle() : nullptr;
    const void* prev_sf = nvfp4_a_sf_ ? nvfp4_a_sf_->native_handle() : nullptr;
    const bool a_ok  = ensure_dev_buf_opt(nvfp4_a_, a_fp4_b, (16u * 33280u) >> 1u, true);
    const bool sf_ok = ensure_dev_buf_opt(nvfp4_a_sf_, a_sf_b, si::gpu::nvfp4_sf_bytes(16u, 33280u), true);
    if ((nvfp4_a_ ? nvfp4_a_->native_handle() : nullptr) != prev_a ||
        (nvfp4_a_sf_ ? nvfp4_a_sf_->native_handle() : nullptr) != prev_sf) {
        nvfp4_a_invalidate();
    }
    if (!a_ok || !sf_ok) return false;
    if (!ensure_dev_buf_opt(cublaslt_ws_, kNvfp4LtWsBytes)) return false;
    if (c_pad_b > 0u && !ensure_dev_buf_opt(nvfp4_c_pad_, c_pad_b, 0u, true)) return false;
    return true;
}

bool CudaDevice::ensure_nvfp4_ab_scratch(uint32_t M_pad, uint32_t N_pad, uint32_t K,
                                         bool need_pad, std::size_t ws_bytes) {
    const std::size_t a_fp4_b = (static_cast<std::size_t>(M_pad) * K) >> 1u;
    const std::size_t b_fp4_b = (static_cast<std::size_t>(N_pad) * K) >> 1u;
    const std::size_t a_sf_b  = si::gpu::nvfp4_sf_bytes(M_pad, K);
    const std::size_t b_sf_b  = si::gpu::nvfp4_sf_bytes(N_pad, K);
    const void* prev_a = nvfp4_a_ ? nvfp4_a_->native_handle() : nullptr;
    const void* prev_sf = nvfp4_a_sf_ ? nvfp4_a_sf_->native_handle() : nullptr;
    const bool a_ok  = ensure_dev_buf_opt(nvfp4_a_, a_fp4_b);
    const bool sf_ok = ensure_dev_buf_opt(nvfp4_a_sf_, a_sf_b);
    if ((nvfp4_a_ ? nvfp4_a_->native_handle() : nullptr) != prev_a ||
        (nvfp4_a_sf_ ? nvfp4_a_sf_->native_handle() : nullptr) != prev_sf) {
        nvfp4_a_invalidate();
    }
    if (!a_ok || !sf_ok) return false;
    if (!ensure_dev_buf_opt(nvfp4_b_, b_fp4_b) || !ensure_dev_buf_opt(nvfp4_b_sf_, b_sf_b)) return false;
    if (!ensure_dev_buf_opt(cublaslt_ws_, ws_bytes)) return false;
    if (need_pad && !ensure_dev_buf_opt(nvfp4_c_pad_, static_cast<std::size_t>(M_pad) * N_pad * sizeof(float))) {
        return false;
    }
    return true;
}

CudaDevice::Nvfp4Plan* CudaDevice::get_or_create_nvfp4_plan(uint32_t M_pad, uint32_t N_pad, uint32_t K,
                                    bool c_is_f16,
                                    const void* a_mat, const void* a_sc_ptr,
                                    const void* b_mat, const void* b_sc_ptr,
                                    void* c_mat, std::size_t ws_bytes,
                                    bool can_autotune) {
    const uint64_t key = nvfp4_plan_key(M_pad, N_pad, K, c_is_f16);
    if (auto it = nvfp4_plan_cache_.find(key); it != nvfp4_plan_cache_.end()) {
        return &it->second;
    }
    if (capturing_graph_) return nullptr;
    Nvfp4Plan plan{};
    if (cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
        const cublasOperation_t opA = CUBLAS_OP_T;
        const cublasOperation_t opB = CUBLAS_OP_N;
        const cublasLtMatmulMatrixScale_t sc_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
        (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sc_mode, sizeof(sc_mode));
        (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sc_mode, sizeof(sc_mode));
        (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc_ptr, sizeof(a_sc_ptr));
        (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sc_ptr, sizeof(b_sc_ptr));
        plan.a_sf_ptr = a_sc_ptr;
        plan.b_sf_ptr = b_sc_ptr;
        const cudaDataType_t c_type = c_is_f16 ? CUDA_R_16F : CUDA_R_32F;
        if (cublasLtMatrixLayoutCreate(&plan.layA, CUDA_R_4F_E2M1, K, N_pad, K) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&plan.layB, CUDA_R_4F_E2M1, K, M_pad, K) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&plan.layC, c_type, N_pad, M_pad, N_pad) == CUBLAS_STATUS_SUCCESS) {
            const uint64_t akey = nvfp4_plan_key(nvfp4_m_bucket(M_pad), N_pad, K, c_is_f16);
            if (auto ait = nvfp4_algo_cache_.find(akey); ait != nvfp4_algo_cache_.end()) {
                plan.algo = ait->second;
                plan.valid = true;
            } else {
                cublasLtMatmulPreference_t pref = nullptr;
                if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                    (void)cublasLtMatmulPreferenceSetAttribute(
                        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
                    static const bool enable_tune = env_flag_enabled("SI_ENABLE_NVFP4_AUTOTUNE");
                    static const bool log_tune = env_flag_enabled("SI_PROFILE_NVFP4_TUNE");
                    // On CUDA 12.8+/13.x Blackwell, cublasLt heurs[0] is already optimal on almost all
                    // shapes, while probing 4-8 candidates forces 10-22ms of cold SASS JIT/module loads
                    // and host syncs. Default to single-heuristic lookup; keep opt-in via SI_ENABLE_NVFP4_AUTOTUNE=1.
                    const bool should_tune = enable_tune && can_autotune &&
                                             (M_pad >= 128u && N_pad >= 1024u && K > N_pad);
                    constexpr int kMaxHeur = 8;
                    const int req_heur = should_tune ? kMaxHeur : 1;
                    cublasLtMatmulHeuristicResult_t heurs[kMaxHeur]{};
                    int found = 0;
                    if (cublasLtMatmulAlgoGetHeuristic(cublaslt_, plan.desc, plan.layA, plan.layB,
                                                       plan.layC, plan.layC, pref, req_heur,
                                                       heurs, &found) == CUBLAS_STATUS_SUCCESS &&
                        found > 0) {
                        int best_idx = 0;
                        if (should_tune && found > 1 &&
                            a_mat && b_mat && c_mat && cublaslt_ws_) {
                            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                            if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
                                const float alpha_t = 1.0f, beta_t = 0.0f;
                                float best_ms = 1e30f;
                                float h0_ms = -1.0f;
                                // Warm clocks/caches twice with heuristic 0 before single-shot timing each candidate
                                for (int wi = 0; wi < 2; ++wi) {
                                    (void)cublasLtMatmul(cublaslt_, plan.desc, &alpha_t,
                                                         a_mat, plan.layA, b_mat, plan.layB,
                                                         &beta_t, c_mat, plan.layC, c_mat, plan.layC,
                                                         &heurs[0].algo, cublaslt_ws_->native_handle(),
                                                         ws_bytes, stream_->handle());
                                }
                                for (int hi = 0; hi < found; ++hi) {
                                    if (heurs[hi].workspaceSize > ws_bytes) continue;
                                    cudaEventRecord(ev0, stream_->handle());
                                    const cublasStatus_t tst = cublasLtMatmul(
                                        cublaslt_, plan.desc, &alpha_t,
                                        a_mat, plan.layA, b_mat, plan.layB,
                                        &beta_t, c_mat, plan.layC, c_mat, plan.layC,
                                        &heurs[hi].algo, cublaslt_ws_->native_handle(),
                                        ws_bytes, stream_->handle());
                                    cudaEventRecord(ev1, stream_->handle());
                                    if (tst != CUBLAS_STATUS_SUCCESS) continue;
                                    cudaEventSynchronize(ev1);
                                    float ms = 0.0f;
                                    if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms > 0.0f) {
                                        if (hi == 0) h0_ms = ms;
                                        if (ms < best_ms) {
                                            best_ms = ms;
                                            best_idx = hi;
                                        }
                                    }
                                }
                                if (log_tune) {
                                    std::fprintf(stderr,
                                        "[nvfp4-tune] M=%u N=%u K=%u f16c=%d found=%d best=%d h0=%.4fms best=%.4fms\n",
                                        M_pad, N_pad, K, c_is_f16 ? 1 : 0, found, best_idx, h0_ms, best_ms);
                                }
                            }
                            if (ev0) cudaEventDestroy(ev0);
                            if (ev1) cudaEventDestroy(ev1);
                        }
                        plan.algo = heurs[best_idx].algo;
                        plan.valid = true;
                        nvfp4_algo_cache_.emplace(akey, plan.algo);
                    }
                    cublasLtMatmulPreferenceDestroy(pref);
                }
            }
        }
    }
    if (plan.valid) {
        return &nvfp4_plan_cache_.emplace(key, plan).first->second;
    }
    if (plan.layC) cublasLtMatrixLayoutDestroy(plan.layC);
    if (plan.layB) cublasLtMatrixLayoutDestroy(plan.layB);
    if (plan.layA) cublasLtMatrixLayoutDestroy(plan.layA);
    if (plan.desc) cublasLtMatmulDescDestroy(plan.desc);
    return nullptr;
}


bool CudaDevice::execute_nvfp4_plan(uint32_t M, uint32_t M_pad, uint32_t N, uint32_t N_pad, uint32_t K,
                        bool c_is_f16,
                        const void* a_mat, const void* a_sc_ptr,
                        const void* b_mat, const void* b_sc_ptr,
                        void* c_ptr, float alpha_v, float beta_v,
                        bool need_pad, std::size_t ws_bytes) {
    void* c_dst = need_pad ? nvfp4_c_pad_->native_handle() : c_ptr;
    const bool tune_ok = (need_pad || beta_v == 0.0f);
    Nvfp4Plan* plan_ptr = get_or_create_nvfp4_plan(
        M_pad, N_pad, K, c_is_f16, a_mat, a_sc_ptr, b_mat, b_sc_ptr, c_dst, ws_bytes, tune_ok);
    if (!plan_ptr) return false;
    Nvfp4Plan& plan = *plan_ptr;
    if (plan.a_sf_ptr != a_sc_ptr) {
        (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc_ptr, sizeof(a_sc_ptr));
        plan.a_sf_ptr = a_sc_ptr;
    }
    if (plan.b_sf_ptr != b_sc_ptr) {
        (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sc_ptr, sizeof(b_sc_ptr));
        plan.b_sf_ptr = b_sc_ptr;
    }
    const float eff_beta = need_pad ? 0.0f : beta_v;
    if (cublasLtMatmul(cublaslt_, plan.desc, &alpha_v,
                       a_mat, plan.layA, b_mat, plan.layB, &eff_beta,
                       c_dst, plan.layC, c_dst, plan.layC,
                       &plan.algo, cublaslt_ws_->native_handle(), ws_bytes,
                       stream_->handle()) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    if (need_pad) {
        if (c_is_f16) {
            cudaMemcpyAsync(c_ptr, c_dst, static_cast<std::size_t>(M) * N * sizeof(__half),
                            cudaMemcpyDeviceToDevice, stream_->handle());
        } else {
            const std::size_t out_n = static_cast<std::size_t>(M) * N;
            si::gpu::k_copy_unpad_f32<<<static_cast<uint32_t>((out_n + 255u) / 256u), 256u, 0, stream_->handle()>>>(
                static_cast<const float*>(c_dst), static_cast<float*>(c_ptr),
                M, N, N_pad, beta_v);
        }
    }
    return true;
}
#endif

void CudaDevice::launch_quantize_q8_1(const float* src, RadGgmlQ8_1* dst, uint32_t slabs, bool use_pdl) {
    if (use_pdl) {
        si::gpu::si_launch_pdl(has_pdl_, dim3((slabs + 3u) / 4u), dim3(128u), stream_->handle(),
                               si::gpu::k_quantize_q8_1, src, dst, slabs);
    } else {
        si::gpu::k_quantize_q8_1<<<(slabs + 3u) / 4u, 128u, 0, stream_->handle()>>>(src, dst, slabs);
    }
}

void CudaDevice::launch_q8_0_int8_mma_preq_raw(const RadGgmlQ8_1* a_q8, const uint8_t* b_q8, float* c,
                                               uint32_t M, uint32_t N, uint32_t K, std::size_t rb,
                                               float alpha, float beta) {
    si::gpu::launch_q8_0_int8_mma_preq(stream_->handle(), a_q8, b_q8, c, M, N, K, rb, alpha, beta, num_sms_);
}

} // namespace si::cuda
