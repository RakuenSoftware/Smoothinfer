#include "cuda_device.h"
#include "../common/ggml_gpu_kernels.h"
#include "../common/qwen4_gpu_kernels.h"

namespace si::cuda {

void CudaDevice::init_gemm_moe_runtime() {
    if (has_fp4_tc_) {
        // Warp-level mma.sync.aligned.kind::mxf4nvf4 is sm_120a/sm_121a only (sm_100a/103a use tcgen05/cuBLASLt).
        if (cc_major_ >= 12) {
            int* d_flag = nullptr;
            if (cudaMalloc(&d_flag, sizeof(int)) == cudaSuccess && d_flag) {
                int h_flag = 0;
                si::gpu::k_probe_sm120a<<<1u, 1u, 0, stream_->handle()>>>(d_flag);
                if (cudaMemcpyAsync(&h_flag, d_flag, sizeof(int), cudaMemcpyDeviceToHost, stream_->handle()) == cudaSuccess &&
                    cudaStreamSynchronize(stream_->handle()) == cudaSuccess) {
                    has_fp4_mma_ = (h_flag == 1);
                }
                (void)cudaFree(d_flag);
            }
        }
    }
    if (has_coop_launch_ && num_sms_ > 0u) {
        gdn_coop_grd_   = si::gpu::coop_grid_size(reinterpret_cast<const void*>(si::gpu::k_gdn_m1_coop<false>), 128u, num_sms_, 4u);
        gdn_coop_grd_r_ = si::gpu::coop_grid_size(reinterpret_cast<const void*>(si::gpu::k_gdn_m1_coop<true>), 128u, num_sms_, 4u);
        gdn_mb_coop_grd_ = si::gpu::coop_grid_size(reinterpret_cast<const void*>(si::gpu::k_gdn_mb_coop), 128u, num_sms_, 2u);
    }
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    // Pre-warm cuBLASLt Blackwell NVFP4 cubin/JIT ONCE at init so Chunk 1 of prefill has ZERO 80ms cold spike!
    if (cublaslt_ && has_fp4_tc_) {
        // Compact 3 MiB prewarm so even 8 GB Blackwell SKUs (RTX 5050/5060) prewarm cuBLASLt cleanly.
        constexpr uint32_t kWm = 256u, kWn = 1024u, kWk = 1024u;
        constexpr std::size_t kWs = 4ull * 1024ull * 1024ull;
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
            cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
            if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
                const cublasOperation_t opA = CUBLAS_OP_T, opB = CUBLAS_OP_N;
                const cublasLtMatmulMatrixScale_t sc = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
                (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
                (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
                (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sc, sizeof(sc));
                (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sc, sizeof(sc));
                (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dsb, sizeof(dsb));
                (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dsa, sizeof(dsa));
                if (cublasLtMatrixLayoutCreate(&layA, CUDA_R_4F_E2M1, kWk, kWn, kWk) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatrixLayoutCreate(&layB, CUDA_R_4F_E2M1, kWk, kWm, kWk) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatrixLayoutCreate(&layC, CUDA_R_32F, kWn, kWm, kWn) == CUBLAS_STATUS_SUCCESS) {
                    cublasLtMatmulPreference_t pref = nullptr;
                    if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                        (void)cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &kWs, sizeof(kWs));
                        cublasLtMatmulHeuristicResult_t heur{};
                        int found = 0;
                        if (cublasLtMatmulAlgoGetHeuristic(cublaslt_, desc, layA, layB, layC, layC, pref, 1, &heur, &found) == CUBLAS_STATUS_SUCCESS && found > 0) {
                            const float alpha_v = 1.0f, beta_v = 0.0f;
                            (void)cublasLtMatmul(cublaslt_, desc, &alpha_v, db, layA, da, layB, &beta_v, dc, layC, dc, layC, &heur.algo, dws, kWs, stream_->handle());
                            (void)cudaStreamSynchronize(stream_->handle());
                        }
                        cublasLtMatmulPreferenceDestroy(pref);
                    }
                }
                if (layC) cublasLtMatrixLayoutDestroy(layC);
                if (layB) cublasLtMatrixLayoutDestroy(layB);
                if (layA) cublasLtMatrixLayoutDestroy(layA);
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
    // Native Compact Planar+Swizzled Blackwell NVFP4 path (36 B / 64 elems):
    //   - M >= 16: ZERO weight conversion! Passes qs & swizzled sf directly to cuBLASLt FP4 TC!
    //   - M = 1..15: Blackwell sm_120a cvt.rn.f16x2.e2m1x2 coalesced GEMV!
    if (p.b_dtype == DType::NVFP4 && p.trans_b && (p.K & 63u) == 0u) {
        const auto& cb = static_cast<const CudaBuffer&>(b);
        const auto& pm = cb.nvfp4_meta();
        if (pm.active && pm.N == p.N && pm.K == p.K) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
            static const bool disable_nvfp4_planar_lt = []() {
                const char* v = std::getenv("SI_DISABLE_NVFP4_GEMM");
                return v && v[0] == '1';
            }();
            if (!disable_nvfp4_planar_lt && cublaslt_ && has_fp4_tc_ &&
                p.M >= 13u && p.N >= 16u) {
                const uint32_t M_pad = (p.M + 15u) & ~15u;
                const uint32_t N_pad = pm.N_pad;
                const bool can_write_direct = (N_pad == p.N) && (p.beta == 0.0f) &&
                                              (c.size_bytes() >= static_cast<std::size_t>(M_pad) * p.N * sizeof(float));
                const bool need_pad = !can_write_direct && (M_pad != p.M || N_pad != p.N);
                const std::size_t a_fp4_b = (static_cast<std::size_t>(M_pad) * p.K) >> 1u;
                const std::size_t a_sf_b  = si::gpu::nvfp4_sf_bytes(M_pad, p.K);
                const std::size_t c_pad_b = need_pad ? (static_cast<std::size_t>(M_pad) * N_pad * sizeof(float)) : 0u;
                constexpr std::size_t kWsBytes = 8ull * 1024ull * 1024ull;
                const uint64_t key = (static_cast<uint64_t>(M_pad) << 40) |
                                     (static_cast<uint64_t>(N_pad) << 20) |
                                     static_cast<uint64_t>(p.K);
                ensure_dev_buf_opt(nvfp4_a_, a_fp4_b, (16u * 33280u) >> 1u, true);
                ensure_dev_buf_opt(nvfp4_a_sf_, a_sf_b, si::gpu::nvfp4_sf_bytes(16u, 33280u), true);
                ensure_dev_buf_opt(cublaslt_ws_, kWsBytes);
                if (need_pad) ensure_dev_buf_opt(nvfp4_c_pad_, c_pad_b, 0u, true);
                const bool lt_ready = nvfp4_a_ && nvfp4_a_->size_bytes() >= a_fp4_b &&
                                      nvfp4_a_sf_ && nvfp4_a_sf_->size_bytes() >= a_sf_b &&
                                      cublaslt_ws_ &&
                                      (!need_pad || (nvfp4_c_pad_ && nvfp4_c_pad_->size_bytes() >= c_pad_b)) &&
                                      (!capturing_graph_ || nvfp4_plan_cache_.find(key) != nvfp4_plan_cache_.end());
                if (lt_ready) {
                    const uint32_t k_sf_pad = ((p.K >> 4u) + 3u) & ~3u;
                    dim3 qgrd((k_sf_pad + 255u) / 256u, p.M);
                    si::gpu::k_f32_to_nvfp4_swizzled_2d<<<qgrd, 256u, 0, stream_->handle()>>>(
                        static_cast<const float*>(a.native_handle()),
                        static_cast<uint8_t*>(nvfp4_a_->native_handle()),
                        static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), p.M, M_pad, p.K);

                    if (execute_nvfp4_plan(p.M, M_pad, p.N, N_pad, p.K, false,
                                           cb.native_handle(), cb.nvfp4_sf_raw(),
                                           nvfp4_a_->native_handle(), nvfp4_a_sf_->native_handle(),
                                           c.native_handle(), p.alpha * pm.scale2, p.beta,
                                           need_pad, kWsBytes)) {
                        return check_launch();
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
                return check_launch();
            }
            if (p.M >= 2u && p.M <= 16u) {
                const uint32_t gx = (p.N + 7u) / 8u;
                auto launch_mb = [&]<uint32_t MB>() {
                    si::gpu::k_gemv_nvfp4_planar_mb<MB><<<gx, 128u, 0, stream_->handle()>>>(
                        a_ptr, cb.nvfp4_qs_ptr(), cb.nvfp4_sf_ptr(), c_ptr, p.N, p.K, alpha_s2, p.beta);
                };
                dispatch_const_range<2u, 16u>(p.M, launch_mb);
                return check_launch();
            }
            si::gpu::k_gemv_nvfp4_planar_multi_m<<<dim3((p.N + 3u) / 4u, p.M), 128u, 0, stream_->handle()>>>(
                a_ptr, cb.nvfp4_qs_ptr(), cb.nvfp4_sf_ptr(), c_ptr, p.M, p.N, p.K, alpha_s2, p.beta);
            return check_launch();
        }
    }

    // Native CUDA MXFP8 GEMM: Blackwell/SM80+ FP16 Tensor Core BM=64,BN=64 (M >= 16) + fast vectorized GEMV (M < 16)
    if (p.trans_b && p.b_dtype == DType::MXFP8 && (p.K & 31u) == 0u && p.ldc == 0u && p.c_col_offset == 0u) {
        return launch_mxfp8_gemm(a, b, c, p);
    }

    // Direct zero-weight-copy cuBLAS Tensor Core BF16 / F16 GEMM (M >= 8):
    // Converts ONLY A (M*K*2 B) and passes B directly to cublasGemmEx with ZERO weight copy,
    // ZERO 96 MiB cap (handles Gemma 4 12B/31B 118-220 MiB FFNs & 2 GB lm_head!), and exact precision!
    // Gate on M >= 32 or (M >= 16 && N >= 1024) so tiny BF16 projections (e.g. DFlash2 sel_hidden_proj M=15,N=256)
    // stay on zero-overhead k_gemm_bf16 without triggering cuBLAS BF16 kernel lazy-load & ~200 MiB VRAM workspace!
    // Direct zero-weight-copy cuBLAS BF16 (sm_80+) / F16 (sm_60 P100 & sm_70+ Volta/Turing/Ampere/Ada/Hopper/Blackwell).
    if (cublas_ && has_fast_fp16_ && p.trans_b &&
        (p.M >= 32u || (p.M >= 16u && p.N >= 1024u)) &&
        (p.b_dtype == DType::BF16 || p.b_dtype == DType::F16)) {
        const bool is_bf16 = (p.b_dtype == DType::BF16);
        // Native BF16 Tensor Cores require SM80+ (Ampere/Ada/Hopper/Blackwell).
        if (!is_bf16 || has_int8_mma_) {
            const std::size_t a_16_bytes = static_cast<std::size_t>(p.M) * p.K * sizeof(uint16_t);
            ensure_dev_buf_opt(cublas_a_f16_, a_16_bytes);
            if (cublas_a_f16_ && cublas_a_f16_->size_bytes() >= a_16_bytes) {
                const bool reuse_hit = p.reuse_a_preq &&
                    (cublas_a_last_ptr_ == a.native_handle()) &&
                    (cublas_a_last_m_ == p.M) && (cublas_a_last_k_ == p.K) &&
                    (cublas_a_last_bf16_ == is_bf16) && (c.native_handle() != a.native_handle());
                if (!reuse_hit) {
                    const std::size_t a_elems = static_cast<std::size_t>(p.M) * p.K;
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
                    cublas_a_last_ptr_ = a.native_handle();
                    cublas_a_last_m_ = p.M;
                    cublas_a_last_k_ = p.K;
                    cublas_a_last_bf16_ = is_bf16;
                }
                const float alpha_v = p.alpha;
                const float beta_v  = p.beta;
                const cudaDataType_t dt16 = is_bf16 ? CUDA_R_16BF : CUDA_R_16F;
                const cublasStatus_t cb = cublasGemmEx(
                    cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                    static_cast<int>(p.N), static_cast<int>(p.M), static_cast<int>(p.K),
                    &alpha_v,
                    b.native_handle(), dt16, static_cast<int>(p.K),
                    cublas_a_f16_->native_handle(), dt16, static_cast<int>(p.K),
                    &beta_v,
                    c.native_handle(), CUDA_R_32F, static_cast<int>(p.N),
                    CUBLAS_COMPUTE_32F,
                    has_cublas_fp16_tc_ ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT);
                if (cb == CUBLAS_STATUS_SUCCESS) return check_launch();
            }
        }
    }

    // Blackwell sm_120+ Native NVFP4 (CUDA_R_4F_E2M1 + VEC16_UE4M3) cublasLtMatmul path!
    // Runs at ~350-450 TFLOPs with 4x smaller scratch VRAM than FP16 (12 MiB vs 48 MiB),
    // pads M & N to multiples of 16 so ALL M>=64 & N>=256 (including hc_down_inject N=260!)
    // fly on Blackwell FP4 Tensor Cores, and caches cublasLtMatmulAlgo_t per shape!
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    static const bool disable_nvfp4_gemm = []() {
        const char* v = std::getenv("SI_DISABLE_NVFP4_GEMM");
        return v && v[0] == '1';
    }();
    if (!disable_nvfp4_gemm && cublaslt_ && has_fp4_tc_ && p.trans_b && !capturing_graph_ &&
        si::gpu::can_dequant_to_nvfp4(p.b_dtype) &&
        (p.M >= 64u || (p.M >= 32u && (p.b_dtype == DType::NVFP4 || p.b_dtype == DType::NVFP4_SPLIT))) &&
        p.N >= 256u && (p.K & 63u) == 0u) {
        const uint32_t M_pad = (p.M + 15u) & ~15u;
        const uint32_t N_pad = (p.N + 15u) & ~15u;
        const bool can_write_direct = (N_pad == p.N) && (p.beta == 0.0f) &&
                                      (c.size_bytes() >= static_cast<std::size_t>(M_pad) * p.N * sizeof(float));
        const bool need_pad  = !can_write_direct && (M_pad != p.M || N_pad != p.N);
        const std::size_t a_fp4_b = (static_cast<std::size_t>(M_pad) * p.K) >> 1u;
        const std::size_t b_fp4_b = (static_cast<std::size_t>(N_pad) * p.K) >> 1u;
        const std::size_t a_sf_b  = si::gpu::nvfp4_sf_bytes(M_pad, p.K);
        const std::size_t b_sf_b  = si::gpu::nvfp4_sf_bytes(N_pad, p.K);
        constexpr std::size_t kWsBytes = 8ull * 1024ull * 1024ull;
        ensure_dev_buf_opt(nvfp4_a_, a_fp4_b);
        ensure_dev_buf_opt(nvfp4_a_sf_, a_sf_b);
        ensure_dev_buf_opt(nvfp4_b_, b_fp4_b);
        ensure_dev_buf_opt(nvfp4_b_sf_, b_sf_b);
        ensure_dev_buf_opt(cublaslt_ws_, kWsBytes);
        if (need_pad) {
            ensure_dev_buf_opt(nvfp4_c_pad_, static_cast<std::size_t>(M_pad) * N_pad * sizeof(float));
        }
        if (nvfp4_a_ && nvfp4_a_sf_ && nvfp4_b_ && nvfp4_b_sf_ && cublaslt_ws_ &&
            (!need_pad || nvfp4_c_pad_) &&
            si::gpu::launch_dequant_to_nvfp4(
                p.b_dtype, stream_->handle(),
                static_cast<const uint8_t*>(b.native_handle()),
                static_cast<uint8_t*>(nvfp4_b_->native_handle()),
                static_cast<uint8_t*>(nvfp4_b_sf_->native_handle()), p.N, N_pad, p.K, p.nvfp4_uniform_d > 0.0f)) {
            const std::size_t a_blks = si::gpu::nvfp4_sf_bytes(M_pad, p.K);
            si::gpu::k_f32_to_nvfp4_swizzled<<<static_cast<uint32_t>((a_blks + 255u) / 256u), 256u, 0, stream_->handle()>>>(
                static_cast<const float*>(a.native_handle()),
                static_cast<uint8_t*>(nvfp4_a_->native_handle()),
                static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), p.M, M_pad, p.K);

            const float alpha_v = (p.b_dtype == DType::NVFP4 && p.nvfp4_uniform_d > 0.0f)
                                      ? (p.alpha * p.nvfp4_uniform_d) : p.alpha;
            if (execute_nvfp4_plan(p.M, M_pad, p.N, N_pad, p.K, false,
                                   nvfp4_b_->native_handle(), nvfp4_b_sf_->native_handle(),
                                   nvfp4_a_->native_handle(), nvfp4_a_sf_->native_handle(),
                                   c.native_handle(), alpha_v, p.beta,
                                   need_pad, kWsBytes)) {
                return check_launch();
            }
        }
    }
#endif

    // Fast cuBLAS FP16 path for quantized/low-precision prefill GEMMs (M >= 32) on sm_60 (P100) & sm_70+:
    // Dequantizes B into a VRAM-scaled reusable FP16 scratch buffer and runs cuBLAS GEMM.
    if (cublas_ && has_fast_fp16_ && p.trans_b && p.M >= 32u && !capturing_graph_) {
        const std::size_t a_f16_bytes = static_cast<std::size_t>(p.M) * p.K * sizeof(half);
        const std::size_t b_f16_bytes = static_cast<std::size_t>(p.N) * p.K * sizeof(half);
        const bool direct_f16 = (p.b_dtype == DType::F16);
        if (direct_f16 || b_f16_bytes <= max_deq_scratch_bytes_) {
            ensure_dev_buf_opt(cublas_a_f16_, a_f16_bytes);
            bool b_ready = direct_f16;
            const void* b_f16_ptr = direct_f16 ? b.native_handle() : nullptr;
            if (!direct_f16 && cublas_a_f16_) {
                ensure_dev_buf_opt(cublas_b_f16_, b_f16_bytes);
                if (cublas_b_f16_) {
                    auto* b_dst = static_cast<half*>(cublas_b_f16_->native_handle());
                    b_ready = si::gpu::launch_dequant_to_f16(
                        p.b_dtype, stream_->handle(),
                        static_cast<const uint8_t*>(b.native_handle()), b_dst, p.N, p.K);
                    b_f16_ptr = b_dst;
                }
            }
            if (b_ready && cublas_a_f16_ && b_f16_ptr) {
                const std::size_t a_elems = static_cast<std::size_t>(p.M) * p.K;
                const uint32_t a_grd = static_cast<uint32_t>(((a_elems + 3u) / 4u + 255u) / 256u);
                si::gpu::k_f32_to_f16<<<a_grd, 256u, 0, stream_->handle()>>>(
                    static_cast<const float*>(a.native_handle()),
                    static_cast<half*>(cublas_a_f16_->native_handle()), a_elems);
                const float alpha_v = p.alpha;
                const float beta_v  = p.beta;
                const cublasStatus_t cb = cublasGemmEx(
                    cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                    static_cast<int>(p.N), static_cast<int>(p.M), static_cast<int>(p.K),
                    &alpha_v,
                    b_f16_ptr, CUDA_R_16F, static_cast<int>(p.K),
                    cublas_a_f16_->native_handle(), CUDA_R_16F, static_cast<int>(p.K),
                    &beta_v,
                    c.native_handle(), CUDA_R_32F, static_cast<int>(p.N),
                    CUBLAS_COMPUTE_32F,
                    has_cublas_fp16_tc_ ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT);
                if (cb == CUBLAS_STATUS_SUCCESS) return check_launch();
            }
        }
    }

    // Pascal sm_61 (GTX 1050..1080 Ti / P40) fast FP32 cuBLAS prefill fallback (avoids 1/64-rate FP16):
    if (cublas_ && !has_fast_fp16_ && p.trans_b && p.M >= 16u && !capturing_graph_) {
        const std::size_t b_f32_bytes = static_cast<std::size_t>(p.N) * p.K * sizeof(float);
        if (b_f32_bytes <= max_deq_scratch_bytes_) {
            ensure_dev_buf_opt(cublas_b_f32_, b_f32_bytes);
            if (cublas_b_f32_ && si::gpu::launch_dequant_to_f32(
                    p.b_dtype, stream_->handle(),
                    static_cast<const uint8_t*>(b.native_handle()),
                    static_cast<float*>(cublas_b_f32_->native_handle()), p.N, p.K)) {
                const float alpha_v = p.alpha;
                const float beta_v  = p.beta;
                const cublasStatus_t cb = cublasGemmEx(
                    cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                    static_cast<int>(p.N), static_cast<int>(p.M), static_cast<int>(p.K),
                    &alpha_v,
                    cublas_b_f32_->native_handle(), CUDA_R_32F, static_cast<int>(p.K),
                    a.native_handle(), CUDA_R_32F, static_cast<int>(p.K),
                    &beta_v,
                    c.native_handle(), CUDA_R_32F, static_cast<int>(p.N),
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (cb == CUBLAS_STATUS_SUCCESS) return check_launch();
            }
        }
    }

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
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    // Prefill / batch (M >= 16) planar NVFP4 multi-output GEMM: quantizes A ONCE -> fires cuBLASLt FP4 TC for all outputs!
    static const bool disable_nvfp4_multi_lt = []() {
        const char* v = std::getenv("SI_DISABLE_NVFP4_GEMM");
        return v && v[0] == '1';
    }();
    ScopedEv ev_multi_guard(*this, 1, M == prof_m_);
    if (!disable_nvfp4_multi_lt && M >= 16u && cublaslt_ && has_fp4_tc_ &&
        outs[0].b_dtype == DType::NVFP4 && (K & 63u) == 0u) {
        bool all_ok = true;
        uint32_t max_n_pad = 0u;
        const uint32_t M_pad = (M + 15u) & ~15u;
        for (uint32_t i = 0u; i < count; ++i) {
            if (!outs[i].b || !outs[i].c || outs[i].b_dtype != DType::NVFP4 ||
                outs[i].N < 16u || outs[i].c_col_offset != 0u ||
                (outs[i].c_row_stride != 0u && outs[i].c_row_stride != outs[i].N)) {
                all_ok = false; break;
            }
            const auto& cb = static_cast<const CudaBuffer&>(*outs[i].b);
            const auto& pm = cb.nvfp4_meta();
            if (!pm.active || pm.N != outs[i].N || pm.K != K) { all_ok = false; break; }
            if (capturing_graph_) {
                const uint64_t key = (static_cast<uint64_t>(M_pad) << 40) |
                                     (static_cast<uint64_t>(pm.N_pad) << 20) |
                                     static_cast<uint64_t>(K);
                if (nvfp4_plan_cache_.find(key) == nvfp4_plan_cache_.end()) { all_ok = false; break; }
            }
            max_n_pad = std::max(max_n_pad, pm.N_pad);
        }
        if (all_ok) {
            cudaSetDevice(dev_id_);
            const std::size_t a_fp4_b = (static_cast<std::size_t>(M_pad) * K) >> 1u;
            const std::size_t a_sf_b  = si::gpu::nvfp4_sf_bytes(M_pad, K);
            constexpr std::size_t kWsBytes = 8ull * 1024ull * 1024ull;
            bool any_pad = false;
            for (uint32_t i = 0u; i < count; ++i) {
                const auto& pm = static_cast<const CudaBuffer&>(*outs[i].b).nvfp4_meta();
                const bool can_dir = (pm.N_pad == outs[i].N) && (outs[i].beta == 0.0f) &&
                                     (outs[i].c->size_bytes() >= static_cast<std::size_t>(M_pad) * outs[i].N * sizeof(float));
                if (!can_dir && (M_pad != M || pm.N_pad != outs[i].N)) any_pad = true;
            }
            const std::size_t c_pad_b = any_pad ? (static_cast<std::size_t>(M_pad) * max_n_pad * sizeof(float)) : 0u;
            ensure_dev_buf_opt(nvfp4_a_, a_fp4_b, (16u * 33280u) >> 1u, true);
            ensure_dev_buf_opt(nvfp4_a_sf_, a_sf_b, si::gpu::nvfp4_sf_bytes(16u, 33280u), true);
            ensure_dev_buf_opt(cublaslt_ws_, kWsBytes);
            if (any_pad) ensure_dev_buf_opt(nvfp4_c_pad_, c_pad_b, 0u, true);
            const bool multi_lt_ready = nvfp4_a_ && nvfp4_a_->size_bytes() >= a_fp4_b &&
                                        nvfp4_a_sf_ && nvfp4_a_sf_->size_bytes() >= a_sf_b &&
                                        cublaslt_ws_ &&
                                        (!any_pad || (nvfp4_c_pad_ && nvfp4_c_pad_->size_bytes() >= c_pad_b));
            if (multi_lt_ready) {
                const uint32_t k_sf_pad = ((K >> 4u) + 3u) & ~3u;
                dim3 qgrd((k_sf_pad + 255u) / 256u, M);
                si::gpu::k_f32_to_nvfp4_swizzled_2d<<<qgrd, 256u, 0, stream_->handle()>>>(
                    static_cast<const float*>(a.native_handle()),
                    static_cast<uint8_t*>(nvfp4_a_->native_handle()),
                    static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), M, M_pad, K);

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
                                            need_pad, kWsBytes)) {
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
    static const bool disable_nvfp4_lt = []() {
        const char* v = std::getenv("SI_DISABLE_NVFP4_GEMM");
        return v && v[0] == '1';
    }();
    if (disable_nvfp4_lt || down_dt != DType::NVFP4 || !cublaslt_ || !has_fp4_tc_ ||
        M < 13u || N < 16u || (K & 63u) != 0u) {
        return Status::unimplemented("cuda op_silu_mul_gemm unsupported");
    }
    const auto& cb = static_cast<const CudaBuffer&>(w_down);
    const auto& pm = cb.nvfp4_meta();
    if (!pm.active || pm.N != N || pm.K != K) {
        return Status::unimplemented("cuda op_silu_mul_gemm requires planar NVFP4");
    }
    cudaSetDevice(dev_id_);
    ScopedEv ev_guard(*this, 1, M == prof_m_);
    const uint32_t M_pad = (M + 15u) & ~15u;
    const uint32_t N_pad = pm.N_pad;
    const bool can_write_direct = (N_pad == N) &&
                                  (out.size_bytes() >= static_cast<std::size_t>(M_pad) * N * sizeof(float));
    const bool need_pad = !can_write_direct && (M_pad != M || N_pad != N);
    const std::size_t a_fp4_b = (static_cast<std::size_t>(M_pad) * K) >> 1u;
    const std::size_t a_sf_b  = si::gpu::nvfp4_sf_bytes(M_pad, K);
    const std::size_t c_pad_b = need_pad ? (static_cast<std::size_t>(M_pad) * N_pad * sizeof(float)) : 0u;
    constexpr std::size_t kWsBytes = 8ull * 1024ull * 1024ull;
    ensure_dev_buf_opt(nvfp4_a_, a_fp4_b, (16u * 33280u) >> 1u, true);
    ensure_dev_buf_opt(nvfp4_a_sf_, a_sf_b, si::gpu::nvfp4_sf_bytes(16u, 33280u), true);
    ensure_dev_buf_opt(cublaslt_ws_, kWsBytes);
    if (need_pad) ensure_dev_buf_opt(nvfp4_c_pad_, c_pad_b, 0u, true);
    if (!nvfp4_a_ || nvfp4_a_->size_bytes() < a_fp4_b ||
        !nvfp4_a_sf_ || nvfp4_a_sf_->size_bytes() < a_sf_b ||
        !cublaslt_ws_ || (need_pad && (!nvfp4_c_pad_ || nvfp4_c_pad_->size_bytes() < c_pad_b))) {
        return Status::unimplemented("cuda op_silu_mul_gemm scratch unavailable");
    }
    const uint32_t k_sf_pad = ((K >> 4u) + 3u) & ~3u;
    dim3 qgrd((k_sf_pad + 255u) / 256u, M);
    si::gpu::k_silu_mul_to_nvfp4_swizzled_2d<<<qgrd, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(gate.native_handle()),
        static_cast<const float*>(up.native_handle()),
        static_cast<uint8_t*>(nvfp4_a_->native_handle()),
        static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()),
        M, M_pad, K, gelu ? 1u : 0u);
    if (!execute_nvfp4_plan(M, M_pad, N, N_pad, K, false,
                            cb.native_handle(), cb.nvfp4_sf_raw(),
                            nvfp4_a_->native_handle(), nvfp4_a_sf_->native_handle(),
                            out.native_handle(), alpha * pm.scale2, 0.0f,
                            need_pad, kWsBytes)) {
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
    if (q_dt != DType::NVFP4 || k_dt != DType::NVFP4 || v_dt != DType::NVFP4 ||
        M > 12u || (H & 63u) != 0u) {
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

Status CudaDevice::op_hc_enter(Stream&, const Buffer& x, Buffer& h, const HcParams& p) {
    q8_preq_invalidate(h);
    const uint32_t total = p.tokens * p.hc_count * p.hidden_dim;
    if (total == 0) return Status::ok();
    cudaSetDevice(dev_id_);
    si::gpu::k_hc_enter<<<(total + 255u) / 256u, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(x.native_handle()),
        static_cast<float*>(h.native_handle()),
        p.tokens, p.hidden_dim, p.hc_count);
    return check_launch();
}

Status CudaDevice::op_hc_norm(Stream&, const Buffer& h, const Buffer& w, Buffer& n_out, const HcParams& p) {
    q8_preq_invalidate(n_out);
    const uint32_t blocks = p.tokens * p.hc_count;
    if (blocks == 0 || p.hidden_dim == 0) return Status::ok();
    cudaSetDevice(dev_id_);
    si::gpu::k_hc_norm<<<blocks, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(h.native_handle()),
        static_cast<const float*>(w.native_handle()),
        static_cast<float*>(n_out.native_handle()),
        p.tokens, p.hidden_dim, p.hc_count, p.eps, p.add_one ? 1u : 0u);
    return check_launch();
}

Status CudaDevice::op_hc_split_gate(Stream&, const Buffer& lo_inj, Buffer& lo, Buffer* inj, const HcParams& p) {
    q8_preq_invalidate(lo); if (inj) q8_preq_invalidate(*inj);
    const uint32_t stride = inj ? (p.low_rank + p.hc_count) : p.low_rank;
    const uint32_t total = p.tokens * stride;
    if (total == 0) return Status::ok();
    cudaSetDevice(dev_id_);
    si::gpu::k_hc_split_gate<<<(total + 255u) / 256u, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(lo_inj.native_handle()),
        static_cast<float*>(lo.native_handle()),
        inj ? static_cast<float*>(inj->native_handle()) : nullptr,
        p.tokens, p.low_rank, p.hc_count);
    return check_launch();
}

Status CudaDevice::op_hc_mix(Stream&, const Buffer& n_in, const Buffer& gate, Buffer& x_out, const HcParams& p) {
    q8_preq_invalidate(x_out);
    const uint32_t total = p.tokens * p.hidden_dim;
    if (total == 0) return Status::ok();
    cudaSetDevice(dev_id_);
    if ((p.hidden_dim & 3u) == 0u) {
        const uint32_t total4 = total >> 2u;
        si::gpu::k_hc_mix_f4<<<(total4 + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(n_in.native_handle()),
            static_cast<const float*>(gate.native_handle()),
            static_cast<float*>(x_out.native_handle()),
            p.tokens, p.hidden_dim, p.hc_count);
        return check_launch();
    }
    si::gpu::k_hc_mix<<<(total + 255u) / 256u, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(n_in.native_handle()),
        static_cast<const float*>(gate.native_handle()),
        static_cast<float*>(x_out.native_handle()),
        p.tokens, p.hidden_dim, p.hc_count);
    return check_launch();
}

Status CudaDevice::op_hc_write(Stream&, const Buffer& y, const Buffer& inj, Buffer& h, const HcParams& p) {
    q8_preq_invalidate(h);
    const uint32_t total = p.tokens * p.hc_count * p.hidden_dim;
    if (total == 0) return Status::ok();
    cudaSetDevice(dev_id_);
    if ((p.hidden_dim & 3u) == 0u) {
        const uint32_t total4 = total >> 2u;
        si::gpu::k_hc_write_f4<<<(total4 + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(y.native_handle()),
            static_cast<const float*>(inj.native_handle()),
            static_cast<float*>(h.native_handle()),
            p.tokens, p.hidden_dim, p.hc_count);
        return check_launch();
    }
    si::gpu::k_hc_write<<<(total + 255u) / 256u, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(y.native_handle()),
        static_cast<const float*>(inj.native_handle()),
        static_cast<float*>(h.native_handle()),
        p.tokens, p.hidden_dim, p.hc_count);
    return check_launch();
}

Status CudaDevice::op_hc_static_read(Stream&, const Buffer& h_streams,
                         const Buffer& w_read, const Buffer& norm_w,
                         Buffer& x_out, const HcParams& p) {
    q8_preq_invalidate(x_out);
    if (p.tokens == 0 || p.hidden_dim == 0 || p.hc_count == 0 || p.hc_count > 8u) {
        return Status::unimplemented("cuda op_hc_static_read unsupported shape");
    }
    cudaSetDevice(dev_id_);
    si::gpu::k_hc_static_read<<<p.tokens, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(h_streams.native_handle()),
        static_cast<const float*>(w_read.native_handle()),
        static_cast<const float*>(norm_w.native_handle()),
        static_cast<float*>(x_out.native_handle()),
        p.tokens, p.hidden_dim, p.hc_count, p.eps);
    return check_launch();
}

Status CudaDevice::op_hc_static_write(Stream&, Buffer& h_streams,
                          const Buffer& mix_w, const Buffer& w_write,
                          const Buffer& y, const HcParams& p) {
    q8_preq_invalidate(h_streams);
    const uint32_t total = p.tokens * p.hidden_dim;
    if (total == 0 || p.hc_count == 0 || p.hc_count > 8u) return Status::ok();
    cudaSetDevice(dev_id_);
    const uint32_t n_work = ((p.hidden_dim & 3u) == 0u && p.hc_count == 3u) ? (total >> 2u) : total;
    si::gpu::k_hc_static_write<<<(n_work + 255u) / 256u, 256u, 0, stream_->handle()>>>(
        static_cast<float*>(h_streams.native_handle()),
        static_cast<const float*>(mix_w.native_handle()),
        static_cast<const float*>(w_write.native_handle()),
        static_cast<const float*>(y.native_handle()),
        p.tokens, p.hidden_dim, p.hc_count);
    return check_launch();
}

Status CudaDevice::op_relu_clamp_sqr(Stream&, const Buffer& x, Buffer& y, uint32_t count, float cap) {
    q8_preq_invalidate(y);
    if (count == 0) return Status::ok();
    cudaSetDevice(dev_id_);
    si::gpu::k_relu_clamp_sqr<<<(count + 255u) / 256u, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(x.native_handle()),
        static_cast<float*>(y.native_handle()),
        count, cap);
    return check_launch();
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080

bool CudaDevice::try_nvfp4_gemm_raw(const void* a_ptr, bool a_is_f16,
                        const void* b_ptr, DType b_dtype,
                        void* c_ptr, bool c_is_f16,
                        uint32_t M, uint32_t N, uint32_t K,
                        float alpha_v, float beta_v,
                        bool a_already_nvfp4) {
    static const bool disable_nvfp4_gemm = []() {
        const char* v = std::getenv("SI_DISABLE_NVFP4_GEMM");
        return v && v[0] == '1';
    }();
    if (disable_nvfp4_gemm || !cublaslt_ || !has_fp4_tc_ || capturing_graph_ ||
        M < 64u || N < 256u || (K & 63u) != 0u) {
        return false;
    }
    const uint32_t M_pad = (M + 15u) & ~15u;
    const uint32_t N_pad = (N + 15u) & ~15u;
    const bool direct_f16_m = c_is_f16 && (N_pad == N) && (beta_v == 0.0f);
    const bool need_pad  = !direct_f16_m && (M_pad != M || N_pad != N);
    if (c_is_f16 && need_pad) return false;
    const std::size_t a_fp4_b = (static_cast<std::size_t>(M_pad) * K) >> 1u;
    const std::size_t b_fp4_b = (static_cast<std::size_t>(N_pad) * K) >> 1u;
    const std::size_t a_sf_b  = si::gpu::nvfp4_sf_bytes(M_pad, K);
    const std::size_t b_sf_b  = si::gpu::nvfp4_sf_bytes(N_pad, K);
    constexpr std::size_t kWsBytes = 8ull * 1024ull * 1024ull;
    ensure_dev_buf_opt(nvfp4_a_, a_fp4_b);
    ensure_dev_buf_opt(nvfp4_a_sf_, a_sf_b);
    ensure_dev_buf_opt(nvfp4_b_, b_fp4_b);
    ensure_dev_buf_opt(nvfp4_b_sf_, b_sf_b);
    ensure_dev_buf_opt(cublaslt_ws_, kWsBytes);
    if (need_pad) {
        ensure_dev_buf_opt(nvfp4_c_pad_, static_cast<std::size_t>(M_pad) * N_pad * sizeof(float));
    }
    if (!nvfp4_a_ || !nvfp4_a_sf_ || !nvfp4_b_ || !nvfp4_b_sf_ || !cublaslt_ws_ ||
        (need_pad && !nvfp4_c_pad_)) {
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
        const std::size_t a_blks = si::gpu::nvfp4_sf_bytes(M_pad, K);
        if (a_is_f16) {
            si::gpu::k_f16_to_nvfp4_swizzled<<<static_cast<uint32_t>((a_blks + 255u) / 256u), 256u, 0, stream_->handle()>>>(
                static_cast<const __half*>(a_ptr),
                static_cast<uint8_t*>(nvfp4_a_->native_handle()),
                static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), M, M_pad, K);
        } else {
            si::gpu::k_f32_to_nvfp4_swizzled<<<static_cast<uint32_t>((a_blks + 255u) / 256u), 256u, 0, stream_->handle()>>>(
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

Status CudaDevice::op_hc_read_fused(Stream& s, Buffer& h,
                        const Buffer* prev_y, const Buffer* prev_inj,
                        const Buffer& w_norm, const Buffer& w_down_inj, const Buffer& w_up,
                        Buffer& x_out, Buffer& inj_out, const HcParams& p) {
    q8_preq_invalidate(h); q8_preq_invalidate(inj_out); q8_preq_invalidate(x_out);
    if (p.tokens == 0u || p.hc_count == 0u || p.hidden_dim == 0u ||
        p.low_rank == 0u || (p.hidden_dim & 31u) != 0u) {
        return Status::unimplemented("cuda op_hc_read_fused invalid dims");
    }
    ScopedEv ev_guard(*this, 0, p.tokens == prof_m_);
    if (p.tokens > 1u) {
        cudaSetDevice(dev_id_);
        const uint32_t hn = p.hc_count * p.hidden_dim;
        const uint32_t out_cols = p.low_rank + p.hc_count;
        auto align256 = [](std::size_t x) { return (x + 255u) & ~std::size_t{255u}; };

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
        // Ultra-fast FP16 intermediate HC path for Blackwell prefill (M >= 64):
        // Cuts HC DRAM traffic & VRAM footprint in HALF (16 MB vs 32 MB at M=1024)!
        if (cublaslt_ && has_fp4_tc_ && !capturing_graph_ &&
            p.tokens >= 64u &&
            (hn & 63u) == 0u && (p.low_rank & 63u) == 0u && (p.hidden_dim & 15u) == 0u) {
            const uint32_t m_pad_hc = (p.tokens + 15u) & ~15u;
            const uint32_t r_pad_hc = (m_pad_hc + 127u) & ~127u;
            const bool use_fused_up_mix = (p.up_dtype == DType::Q8_0 && p.low_rank <= 256u &&
                                           (p.hidden_dim & 1u) == 0u);
            const std::size_t n_f16_bytes = align256(static_cast<std::size_t>(m_pad_hc) * hn * sizeof(__half));
            const std::size_t li_bytes    = align256(static_cast<std::size_t>(m_pad_hc) * ((out_cols + 15u) & ~15u) * sizeof(float));
            const std::size_t lo_bytes    = align256(static_cast<std::size_t>(m_pad_hc) * p.low_rank * sizeof(float));
            const std::size_t lo_fp4_b    = align256((static_cast<std::size_t>(m_pad_hc) * p.low_rank) >> 1u);
            const std::size_t lo_sf_b     = align256(static_cast<std::size_t>(m_pad_hc) * (p.low_rank >> 4u));
            // Fused k_hc_up_mix_{q8_,}nvfp4_tc eliminates gate_f16 (saves 25 MiB VRAM + 3.15 GB DRAM/chunk)!
            const std::size_t total_arena = use_fused_up_mix
                ? (n_f16_bytes + li_bytes + lo_bytes + lo_fp4_b + lo_sf_b)
                : (n_f16_bytes * 2u + li_bytes + lo_bytes);
            if (Status st = ensure_dev_buf(phase_arena_, total_arena, 0u, nullptr, true); !st) return st;
            // Pre-ensure nvfp4_a_ / nvfp4_a_sf_ so k_hc_write_norm_f16_batched emits NVFP4 directly!
            const std::size_t a_fp4_b = (static_cast<std::size_t>(m_pad_hc) * hn) >> 1u;
            const std::size_t a_sf_b  = si::gpu::nvfp4_sf_bytes(m_pad_hc, hn);
            ensure_dev_buf_opt(nvfp4_a_, a_fp4_b);
            ensure_dev_buf_opt(nvfp4_a_sf_, a_sf_b);
            const bool direct_fp4 = (nvfp4_a_ && nvfp4_a_sf_ &&
                                     nvfp4_a_->size_bytes() >= a_fp4_b &&
                                     nvfp4_a_sf_->size_bytes() >= a_sf_b &&
                                     (p.hidden_dim & 63u) == 0u);
            auto* abase = static_cast<uint8_t*>(phase_arena_->native_handle());
            auto* n_f16 = reinterpret_cast<__half*>(abase);
            const std::size_t off_li = use_fused_up_mix ? n_f16_bytes : (2u * n_f16_bytes);
            CudaBuffer view_li(*this, dev_id_, abase + off_li, li_bytes, MemDomain::DeviceLocal, false, false, nullptr, false);
            CudaBuffer view_lo(*this, dev_id_, abase + off_li + li_bytes, lo_bytes, MemDomain::DeviceLocal, false, false, nullptr, false);

            si::gpu::k_hc_write_norm_f16_batched<<<(direct_fp4 ? r_pad_hc : p.tokens) * p.hc_count, 256u, 0, stream_->handle()>>>(
                static_cast<float*>(h.native_handle()),
                prev_y ? static_cast<const float*>(prev_y->native_handle()) : nullptr,
                prev_inj ? static_cast<const float*>(prev_inj->native_handle()) : nullptr,
                static_cast<const float*>(w_norm.native_handle()),
                n_f16, p.tokens, p.hidden_dim, p.hc_count, p.eps, p.add_one ? 1u : 0u,
                direct_fp4 ? static_cast<uint8_t*>(nvfp4_a_->native_handle()) : nullptr,
                direct_fp4 ? static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()) : nullptr,
                m_pad_hc);
            Status st = check_launch();
            if (!st) return st;

            if (try_nvfp4_gemm_raw(n_f16, true, w_down_inj.native_handle(), p.down_inj_dtype,
                                   view_li.native_handle(), false, p.tokens, out_cols, hn, 1.0f, 0.0f,
                                   direct_fp4)) {
                st = op_hc_split_gate(s, view_li, view_lo, &inj_out, p);
                if (!st) return st;
                if (use_fused_up_mix) {
                    auto* lo_fp4 = reinterpret_cast<uint32_t*>(abase + off_li + li_bytes + lo_bytes);
                    auto* lo_sf  = reinterpret_cast<uint32_t*>(abase + off_li + li_bytes + lo_bytes + lo_fp4_b);
                    const std::size_t lo_blks = static_cast<std::size_t>(p.tokens) * (p.low_rank >> 4u);
                    si::gpu::k_f32_to_nvfp4_rowmajor<<<static_cast<uint32_t>((lo_blks + 255u) / 256u), 256u, 0, stream_->handle()>>>(
                        static_cast<const float*>(view_lo.native_handle()), lo_fp4, lo_sf, p.tokens, p.low_rank);
                    const dim3 grd_um((p.hidden_dim + 63u) / 64u, (p.tokens + 63u) / 64u);
                    const std::size_t wup_fp4_b = (static_cast<std::size_t>(hn) * p.low_rank) >> 1u;
                    const std::size_t wup_sf_b  = static_cast<std::size_t>(hn) * (p.low_rank >> 4u);
                    if (nvfp4_b_ && nvfp4_b_sf_ &&
                        nvfp4_b_->size_bytes() >= wup_fp4_b && nvfp4_b_sf_->size_bytes() >= wup_sf_b &&
                        p.tokens >= 128u) {
                        auto* wup_fp4 = static_cast<uint32_t*>(nvfp4_b_->native_handle());
                        auto* wup_sf  = static_cast<uint32_t*>(nvfp4_b_sf_->native_handle());
                        const uint32_t wup_blks = hn * (p.low_rank >> 5u);
                        si::gpu::k_q8_to_nvfp4_rowmajor<<<(wup_blks + 255u) / 256u, 256u, 0, stream_->handle()>>>(
                            static_cast<const uint8_t*>(w_up.native_handle()), wup_fp4, wup_sf, hn, p.low_rank);
                        si::gpu::k_hc_up_mix_nvfp4_tc<<<grd_um, 256u, 0, stream_->handle()>>>(
                            lo_fp4, lo_sf, wup_fp4, wup_sf,
                            n_f16, static_cast<float*>(x_out.native_handle()),
                            p.tokens, p.hidden_dim, p.hc_count, p.low_rank);
                    } else {
                        si::gpu::k_hc_up_mix_q8_nvfp4_tc<<<grd_um, 256u, 0, stream_->handle()>>>(
                            lo_fp4, lo_sf,
                            static_cast<const uint8_t*>(w_up.native_handle()),
                            n_f16, static_cast<float*>(x_out.native_handle()),
                            p.tokens, p.hidden_dim, p.hc_count, p.low_rank);
                    }
                    return check_launch();
                }
                auto* gate_f16 = reinterpret_cast<__half*>(abase + n_f16_bytes);
                if (try_nvfp4_gemm_raw(view_lo.native_handle(), false, w_up.native_handle(), p.up_dtype,
                                       gate_f16, true, p.tokens, hn, p.low_rank, 1.0f, 0.0f)) {
                    const uint32_t total4 = (p.tokens * p.hidden_dim) >> 2u;
                    si::gpu::k_hc_mix_f16<<<(total4 + 255u) / 256u, 256u, 0, stream_->handle()>>>(
                        n_f16, gate_f16, static_cast<float*>(x_out.native_handle()),
                        p.tokens, p.hidden_dim, p.hc_count);
                    return check_launch();
                }
            }
        }
#endif

        // Ultra-fast Fused M = 2..12 HC path for MTP/Suffix speculative verify (3 launches, 1x weight reads, 0 hc_gate DRAM!):
        if (p.tokens >= 2u && p.tokens <= 12u &&
            p.down_inj_dtype == DType::Q8_0 && p.up_dtype == DType::Q8_0 &&
            p.hc_count == 4u && p.low_rank == 256u) {
            const std::size_t n_bytes  = static_cast<std::size_t>(p.tokens) * hn * sizeof(float);
            const std::size_t q8_bytes = static_cast<std::size_t>(p.tokens) * (hn >> 5u) * sizeof(RadGgmlQ8_1);
            const std::size_t lo_bytes = static_cast<std::size_t>(p.tokens) * p.low_rank * sizeof(float);
            const std::size_t n_alloc  = std::max<std::size_t>(n_bytes,  static_cast<std::size_t>(12u) * hn * sizeof(float));
            const std::size_t q8_alloc = std::max<std::size_t>(q8_bytes, static_cast<std::size_t>(12u) * (hn >> 5u) * sizeof(RadGgmlQ8_1));
            const std::size_t lo_alloc = std::max<std::size_t>(lo_bytes, static_cast<std::size_t>(12u) * p.low_rank * sizeof(float));
            if (Status st = ensure_dev_buf(hc_n_, n_bytes, n_alloc); !st) return st;
            if (Status st = ensure_dev_buf(q8_act_, q8_bytes, q8_alloc); !st) return st;
            if (Status st = ensure_dev_buf(hc_lo_, lo_bytes, lo_alloc); !st) return st;
            auto* n_ptr  = static_cast<float*>(hc_n_->native_handle());
            auto* n_q8   = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
            auto* lo_ptr = static_cast<float*>(hc_lo_->native_handle());

            if (p.hidden_dim <= 2048u && (p.hidden_dim & 31u) == 0u) {
                si::gpu::k_hc_write_norm_q8_1_mb_1024<<<p.tokens * p.hc_count, 1024u, 0, stream_->handle()>>>(
                    static_cast<float*>(h.native_handle()),
                    prev_y ? static_cast<const float*>(prev_y->native_handle()) : nullptr,
                    prev_inj ? static_cast<const float*>(prev_inj->native_handle()) : nullptr,
                    static_cast<const float*>(w_norm.native_handle()),
                    n_ptr, n_q8, p.tokens, p.hidden_dim, p.hc_count, p.eps, p.add_one ? 1u : 0u);
            } else {
                si::gpu::k_hc_write_norm_q8_1_batched<<<p.tokens * p.hc_count, 256u, 0, stream_->handle()>>>(
                    static_cast<float*>(h.native_handle()),
                    prev_y ? static_cast<const float*>(prev_y->native_handle()) : nullptr,
                    prev_inj ? static_cast<const float*>(prev_inj->native_handle()) : nullptr,
                    static_cast<const float*>(w_norm.native_handle()),
                    n_ptr, n_q8, p.tokens, p.hidden_dim, p.hc_count, p.eps, p.add_one ? 1u : 0u);
            }
            Status st = check_launch();
            if (!st) return st;

            const std::size_t down_rb = dtype_nbytes(DType::Q8_0, hn);
            auto launch_mb = [&]<uint32_t MB>() -> Status {
                si::gpu::k_hc_down_inj_split_q8_0_mb<MB><<<out_cols, 256u, 0, stream_->handle()>>>(
                    n_q8, static_cast<const uint8_t*>(w_down_inj.native_handle()),
                    lo_ptr, static_cast<float*>(inj_out.native_handle()),
                    p.low_rank, p.hc_count, hn, down_rb);
                Status s1 = check_launch();
                if (!s1) return s1;
                si::gpu::k_hc_up_mix_q8_0_mb_hc4_lr256<MB><<<(p.hidden_dim + 7u) / 8u, 256u, 0, stream_->handle()>>>(
                    lo_ptr, n_ptr, static_cast<const uint8_t*>(w_up.native_handle()),
                    static_cast<float*>(x_out.native_handle()), p.hidden_dim);
                return check_launch();
            };
            return dispatch_const_range<2u, 12u>(p.tokens, launch_mb);
        }

        const bool use_preq_int8 = (p.down_inj_dtype == DType::Q8_0 && has_int8_mma_ &&
                                    p.tokens >= 13u && p.tokens < 32u && (hn & 63u) == 0u);
        const std::size_t n_bytes  = align256(static_cast<std::size_t>(p.tokens) * hn * sizeof(float));
        const std::size_t li_bytes = align256(static_cast<std::size_t>(p.tokens) * out_cols * sizeof(float));
        const std::size_t lo_bytes = align256(static_cast<std::size_t>(p.tokens) * p.low_rank * sizeof(float));
        const std::size_t total_arena = n_bytes * 2u + li_bytes + lo_bytes;
        if (Status st = ensure_dev_buf(phase_arena_, total_arena, 0u, nullptr, true); !st) return st;
        auto* abase = static_cast<uint8_t*>(phase_arena_->native_handle());
        CudaBuffer view_n(*this, dev_id_, abase, n_bytes, MemDomain::DeviceLocal, false, false, nullptr, false);
        CudaBuffer view_gate(*this, dev_id_, abase + n_bytes, n_bytes, MemDomain::DeviceLocal, false, false, nullptr, false);
        CudaBuffer view_li(*this, dev_id_, abase + 2u * n_bytes, li_bytes, MemDomain::DeviceLocal, false, false, nullptr, false);
        CudaBuffer view_lo(*this, dev_id_, abase + 2u * n_bytes + li_bytes, lo_bytes, MemDomain::DeviceLocal, false, false, nullptr, false);

        RadGgmlQ8_1* n_q8 = nullptr;
        if (use_preq_int8) {
            const std::size_t q8_bytes = static_cast<std::size_t>(p.tokens) * (hn >> 5u) * sizeof(RadGgmlQ8_1);
            if (Status st = ensure_dev_buf(q8_act_, q8_bytes); !st) return st;
            n_q8 = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
        }

        si::gpu::k_hc_write_norm_q8_1_batched<<<p.tokens * p.hc_count, 256u, 0, stream_->handle()>>>(
            static_cast<float*>(h.native_handle()),
            prev_y ? static_cast<const float*>(prev_y->native_handle()) : nullptr,
            prev_inj ? static_cast<const float*>(prev_inj->native_handle()) : nullptr,
            static_cast<const float*>(w_norm.native_handle()),
            static_cast<float*>(view_n.native_handle()),
            n_q8, p.tokens, p.hidden_dim, p.hc_count, p.eps, p.add_one ? 1u : 0u);
        Status st = check_launch();
        if (!st) return st;

        if (use_preq_int8 && n_q8) {
            const std::size_t down_rb = dtype_nbytes(DType::Q8_0, hn);
            si::gpu::launch_q8_0_int8_mma_preq(
                stream_->handle(), n_q8,
                static_cast<const uint8_t*>(w_down_inj.native_handle()),
                static_cast<float*>(view_li.native_handle()),
                p.tokens, out_cols, hn, down_rb, 1.0f, 0.0f, num_sms_);
            st = check_launch();
            if (!st) return st;
        } else {
            st = op_gemm(s, view_n, w_down_inj, view_li,
                         {.M = p.tokens, .N = out_cols, .K = hn, .trans_b = true, .b_dtype = p.down_inj_dtype});
            if (!st) return st;
        }

        st = op_hc_split_gate(s, view_li, view_lo, &inj_out, p);
        if (!st) return st;
        st = op_gemm(s, view_lo, w_up, view_gate,
                     {.M = p.tokens, .N = hn, .K = p.low_rank, .trans_b = true, .b_dtype = p.up_dtype});
        if (!st) return st;
        return op_hc_mix(s, view_n, view_gate, x_out, p);
    }

    if (p.down_inj_dtype != DType::Q8_0 || p.up_dtype != DType::Q8_0 ||
        p.low_rank > 512u || (p.low_rank & 31u) != 0u) {
        return Status::unimplemented("cuda op_hc_read_fused M==1 requires Q8_0, low_rank<=512");
    }
    cudaSetDevice(dev_id_);
    const uint32_t hn = p.hc_count * p.hidden_dim;
    const std::size_t n_bytes = static_cast<std::size_t>(hn) * sizeof(float);
    const std::size_t q8_bytes = static_cast<std::size_t>(hn >> 5u) * sizeof(RadGgmlQ8_1);
    const std::size_t lo_bytes = static_cast<std::size_t>(p.low_rank) * sizeof(float);
    const std::size_t n_alloc  = static_cast<std::size_t>(12u) * n_bytes;
    const std::size_t q8_alloc = static_cast<std::size_t>(12u) * q8_bytes;
    const std::size_t lo_alloc = static_cast<std::size_t>(12u) * lo_bytes;
    if (Status st = ensure_dev_buf(hc_n_, n_bytes, n_alloc); !st) return st;
    if (Status st = ensure_dev_buf(q8_act_, q8_bytes, q8_alloc); !st) return st;
    if (Status st = ensure_dev_buf(hc_lo_, lo_bytes, lo_alloc); !st) return st;

    auto* n_ptr  = static_cast<float*>(hc_n_->native_handle());
    auto* n_q8   = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
    auto* lo_ptr = static_cast<float*>(hc_lo_->native_handle());

    // 1. Optional prev hc_write + grouped RMSNorm + Q8_1 quantize (1024-thread + Hopper/Blackwell PDL!)
    if (p.hidden_dim <= 2048u && (p.hidden_dim & 31u) == 0u) {
        si::gpu::si_launch_pdl(has_pdl_, dim3(p.hc_count), dim3(1024u), stream_->handle(),
            si::gpu::k_hc_write_norm_q8_1_m1_1024,
            static_cast<float*>(h.native_handle()),
            prev_y ? static_cast<const float*>(prev_y->native_handle()) : nullptr,
            prev_inj ? static_cast<const float*>(prev_inj->native_handle()) : nullptr,
            static_cast<const float*>(w_norm.native_handle()),
            n_ptr, n_q8, p.hidden_dim, p.hc_count, p.eps, p.add_one ? 1u : 0u);
    } else {
        si::gpu::k_hc_write_norm_q8_1_m1<<<p.hc_count, 256u, 0, stream_->handle()>>>(
            static_cast<float*>(h.native_handle()),
            prev_y ? static_cast<const float*>(prev_y->native_handle()) : nullptr,
            prev_inj ? static_cast<const float*>(prev_inj->native_handle()) : nullptr,
            static_cast<const float*>(w_norm.native_handle()),
            n_ptr, n_q8, p.hidden_dim, p.hc_count, p.eps, p.add_one ? 1u : 0u);
    }
    Status st = check_launch();
    if (!st) return st;

    // 2. hc_down_inject (Q8_0) + silu/2*sigmoid split (8 warps/row + PDL weight prefetch!)
    const uint32_t out_cols = p.low_rank + p.hc_count;
    const std::size_t down_rb = dtype_nbytes(DType::Q8_0, hn);
    si::gpu::si_launch_pdl(has_pdl_, dim3(out_cols), dim3(256u), stream_->handle(),
        si::gpu::k_hc_down_inj_split_q8_0_m1_256,
        n_q8, static_cast<const uint8_t*>(w_down_inj.native_handle()),
        lo_ptr, static_cast<float*>(inj_out.native_handle()),
        p.low_rank, p.hc_count, hn, down_rb);
    st = check_launch();
    if (!st) return st;

    // 3. Shared-mem Lo Q8_1 quantize + hc_up (Q8_0) + sigmoid*N + fused X_q8_out emission into q8_preq_buf_!
    if (p.hc_count == 4u && p.low_rank == 256u) {
        if ((p.hidden_dim & 31u) == 0u) {
            RadGgmlQ8_1* x_q8_out = q8_preq_prepare(p.hidden_dim);
            si::gpu::si_launch_pdl(has_pdl_, dim3(p.hidden_dim >> 5u), dim3(1024u), stream_->handle(),
                si::gpu::k_hc_up_mix_q8_0_m1_hc4_lr256_q8out,
                lo_ptr, n_ptr, static_cast<const uint8_t*>(w_up.native_handle()),
                static_cast<float*>(x_out.native_handle()), x_q8_out, p.hidden_dim);
            if (x_q8_out) q8_preq_commit(x_out, p.hidden_dim);
            return check_launch();
        }
        si::gpu::k_hc_up_mix_q8_0_m1_hc4_lr256<<<(p.hidden_dim + 7u) / 8u, 256u, 0, stream_->handle()>>>(
            lo_ptr, n_ptr, static_cast<const uint8_t*>(w_up.native_handle()),
            static_cast<float*>(x_out.native_handle()), p.hidden_dim);
        return check_launch();
    }
    const std::size_t up_rb = dtype_nbytes(DType::Q8_0, p.low_rank);
    si::gpu::k_hc_up_mix_q8_0_m1<<<(p.hidden_dim + 3u) / 4u, 128u, 0, stream_->handle()>>>(
        lo_ptr, n_ptr, static_cast<const uint8_t*>(w_up.native_handle()),
        static_cast<float*>(x_out.native_handle()),
        p.hidden_dim, p.hc_count, p.low_rank, up_rb);
    return check_launch();
}

Status CudaDevice::op_q_gate_split(Stream&, const Buffer& qg, Buffer& q, Buffer& gate, const QGateSplitParams& p) {
    q8_preq_invalidate(q); q8_preq_invalidate(gate);
    const uint32_t total = p.tokens * p.n_heads * p.head_dim;
    if (total == 0) return Status::ok();
    cudaSetDevice(dev_id_);
    si::gpu::si_launch_pdl(has_pdl_ && p.tokens == 1u, dim3((total + 255u) / 256u), dim3(256u), stream_->handle(),
        si::gpu::k_q_gate_split,
        static_cast<const float*>(qg.native_handle()),
        static_cast<float*>(q.native_handle()),
        static_cast<float*>(gate.native_handle()),
        p.tokens, p.n_heads, p.head_dim);
    return check_launch();
}

Status CudaDevice::op_sigmoid_mul(Stream&, const Buffer& gate, Buffer& y, const SigmoidMulParams& p) {
    const uint32_t total = p.rows * p.cols;
    if (total == 0) return Status::ok();
    cudaSetDevice(dev_id_);
    if (p.rows == 1u && (p.cols & 31u) == 0u) {
        if (RadGgmlQ8_1* y_q8 = q8_preq_prepare(total)) {
            const uint32_t n_slabs = total >> 5u;
            si::gpu::si_launch_pdl(has_pdl_, dim3((n_slabs + 3u) / 4u), dim3(128u), stream_->handle(),
                si::gpu::k_sigmoid_mul_q8out,
                static_cast<const float*>(gate.native_handle()),
                static_cast<float*>(y.native_handle()),
                y_q8, n_slabs, p.scalar_gate ? 1u : 0u);
            q8_preq_commit(y, total);
            return check_launch();
        }
    }
    q8_preq_invalidate(y);
    si::gpu::k_sigmoid_mul<<<(total + 255u) / 256u, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(gate.native_handle()),
        static_cast<float*>(y.native_handle()),
        p.rows, p.cols, p.scalar_gate ? 1u : 0u);
    return check_launch();
}

Status CudaDevice::op_gdn_step(Stream&,
                   const Buffer& qkvz, const Buffer* z_sep,
                   const Buffer& ba, const Buffer* alpha_sep,
                   const Buffer& conv_w, const Buffer* a_log,
                   const Buffer* dt_bias, const Buffer* norm_w,
                   Buffer& conv_state, Buffer& ssm_state,
                   Buffer& out, const GdnGpuParams& p,
                   Buffer* snap_conv, Buffer* snap_ssm) {
    q8_preq_invalidate(out);
    if (p.seq_len == 0 || p.n_v_heads == 0 || p.conv_dim == 0) return Status::ok();
    if (p.head_k_dim > 256u || p.head_v_dim > 256u) {
        return Status::unimplemented("cuda op_gdn_step head_dim > 256");
    }
    cudaSetDevice(dev_id_);
    if (snap_conv) {
        cudaMemcpyAsync(snap_conv->native_handle(), conv_state.native_handle(),
                        conv_state.size_bytes(), cudaMemcpyDeviceToDevice, stream_->handle());
    }
    if (snap_ssm) {
        cudaMemcpyAsync(snap_ssm->native_handle(), ssm_state.native_handle(),
                        ssm_state.size_bytes(), cudaMemcpyDeviceToDevice, stream_->handle());
    }
    ScopedEv ev_guard(*this, 6, p.seq_len == prof_m_);
    const uint32_t R_pre = std::max<uint32_t>(1u, p.householder_count);
    const bool want_c16_pre = (p.seq_len >= 16u && p.head_k_dim == 128u &&
                               (p.head_v_dim == 128u || p.head_v_dim == 64u) &&
                               has_int8_mma_);
    const uint32_t gdn_slice_len = (want_c16_pre && p.seq_len > 512u) ? 512u : p.seq_len;
    const std::size_t co_bytes = static_cast<std::size_t>(gdn_slice_len) * p.conv_dim * sizeof(float);
    const std::size_t co_aligned = (co_bytes + 255u) & ~std::size_t{255u};
    float* co_ptr = nullptr;
    uint8_t* c16_ws_base = nullptr;
    std::size_t c16_ws_bytes = 0u;
    if (want_c16_pre) {
        const uint32_t n_chunks = (gdn_slice_len * R_pre + 15u) >> 4u;
        const std::size_t n_blk = static_cast<std::size_t>(p.n_v_heads) * n_chunks;
        c16_ws_bytes = n_blk * (2048u + 16u * p.head_v_dim + 2048u + 2048u + 256u) * sizeof(__half) +
                       n_blk * sizeof(float) + 256u;
    }
    if (p.seq_len > 12u && !capturing_graph_) {
        const std::size_t need = co_aligned + c16_ws_bytes;
        if (Status st = ensure_dev_buf(phase_arena_, need, 0u, nullptr, true); !st) return st;
        auto* ab = static_cast<uint8_t*>(phase_arena_->native_handle());
        co_ptr = reinterpret_cast<float*>(ab);
        c16_ws_base = ab + co_aligned;
    } else {
        const std::size_t alloc_co = (p.seq_len <= 12u)
            ? std::max<std::size_t>(co_bytes, static_cast<std::size_t>(12u) * p.conv_dim * sizeof(float))
            : co_bytes;
        if (Status st = ensure_dev_buf(gdn_conv_out_, co_bytes, alloc_co); !st) return st;
        co_ptr = static_cast<float*>(gdn_conv_out_->native_handle());
    }

    // Cooperative single-launch GDN mega-kernel (M==1 8-lane 128B w/ OutQ8 or M=2..12 multi-token):
    uint32_t R_coop = std::max<uint32_t>(1u, p.householder_count);
    const uint32_t coop_cap = (R_coop == 1u) ? gdn_coop_grd_ : gdn_coop_grd_r_;
    const bool coop_dims_ok = has_coop_launch_ && p.head_k_dim == 128u &&
                              (p.head_v_dim & 31u) == 0u && p.head_v_dim <= 128u;
    const bool coop_m1_ok = coop_dims_ok && coop_cap >= 4u && p.seq_len == 1u;
    const bool coop_mb_ok = coop_dims_ok && gdn_mb_coop_grd_ >= 4u &&
                            p.seq_len >= 2u && p.seq_len <= 12u && R_coop == 1u;
    if (coop_m1_ok || coop_mb_ok) {
        const float* qkvz_p = static_cast<const float*>(qkvz.native_handle());
        uint32_t qkvz_s     = p.qkvz_stride;
        const float* zsep_p = z_sep ? static_cast<const float*>(z_sep->native_handle()) : nullptr;
        const float* ba_p   = static_cast<const float*>(ba.native_handle());
        uint32_t ba_s       = p.ba_stride;
        const float* asep_p = alpha_sep ? static_cast<const float*>(alpha_sep->native_handle()) : nullptr;
        const float* cw_p   = static_cast<const float*>(conv_w.native_handle());
        const float* alog_p = a_log ? static_cast<const float*>(a_log->native_handle()) : nullptr;
        const float* dtb_p  = dt_bias ? static_cast<const float*>(dt_bias->native_handle()) : nullptr;
        const float* nw_p   = norm_w ? static_cast<const float*>(norm_w->native_handle()) : nullptr;
        float* cstate_p     = static_cast<float*>(conv_state.native_handle());
        float* sstate_p     = static_cast<float*>(ssm_state.native_handle());
        float* out_p        = static_cast<float*>(out.native_handle());
        uint32_t slen       = p.seq_len;
        uint32_t cdim       = p.conv_dim;
        uint32_t cwk        = p.conv_kernel;
        uint32_t nkh        = p.n_k_heads;
        uint32_t nvh        = p.n_v_heads;
        uint32_t hvd        = p.head_v_dim;
        float neps          = p.norm_eps;
        uint32_t aneg       = p.a_is_neg_exp ? 1u : 0u;
        uint32_t sgate      = p.sigmoid_gate ? 1u : 0u;
        uint32_t tv         = p.tiled_v_heads ? 1u : 0u;
        float dmin          = p.decay_min;
        uint32_t gbn        = p.gate_before_norm ? 1u : 0u;
        if (coop_m1_ok) {
            const uint32_t out_elems = p.n_v_heads * p.head_v_dim;
            RadGgmlQ8_1* out_q8_p = q8_preq_prepare(out_elems);
            void* args[] = {
                &qkvz_p, &qkvz_s, &zsep_p, &ba_p, &ba_s, &asep_p,
                &cw_p, &alog_p, &dtb_p, &nw_p, &cstate_p, &co_ptr, &sstate_p, &out_p,
                &cdim, &cwk, &nkh, &nvh, &hvd, &neps, &aneg, &sgate, &tv, &dmin, &gbn, &R_coop,
                &out_q8_p
            };
            const uint32_t need_blks = std::max(p.n_v_heads * (p.head_v_dim >> 4u),
                                                std::max((p.conv_dim + 127u) / 128u, p.n_v_heads));
            const uint32_t launch_grd = std::min(coop_cap, need_blks);
            const void* k_fn = (R_coop == 1u)
                ? reinterpret_cast<const void*>(si::gpu::k_gdn_m1_coop<false>)
                : reinterpret_cast<const void*>(si::gpu::k_gdn_m1_coop<true>);
            if (si::gpu::si_launch_coop_pdl(has_pdl_, k_fn, dim3(launch_grd), dim3(128u), args, 0, stream_->handle()) == cudaSuccess) {
                if (out_q8_p) q8_preq_commit(out, out_elems);
                return Status::ok();
            }
        } else {
            void* args[] = {
                &qkvz_p, &qkvz_s, &zsep_p, &ba_p, &ba_s, &asep_p,
                &cw_p, &alog_p, &dtb_p, &nw_p, &cstate_p, &co_ptr, &sstate_p, &out_p,
                &slen, &cdim, &cwk, &nkh, &nvh, &hvd, &neps, &aneg, &sgate, &tv, &dmin, &gbn
            };
            if (cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(si::gpu::k_gdn_mb_coop),
                    dim3(gdn_mb_coop_grd_), dim3(128u), args, 0, stream_->handle()) == cudaSuccess) {
                return Status::ok();
            }
        }
    }
    Status st = Status::ok();
    const uint32_t R = (p.householder_count > 0u) ? p.householder_count : 1u;
    static const bool disable_gdn_c16 = []() {
        const char* e = std::getenv("SI_DISABLE_GDN_C16");
        return e && e[0] == '1';
    }();
    const bool try_c16 = (!disable_gdn_c16 && has_int8_mma_ && p.seq_len >= 16u &&
                          p.head_k_dim == 128u && (p.head_v_dim == 128u || p.head_v_dim == 64u));
    if (try_c16) {
        const uint32_t max_n_chunks = (gdn_slice_len * R + 15u) >> 4u;
        const std::size_t max_n_blk = static_cast<std::size_t>(p.n_v_heads) * max_n_chunks;
        const std::size_t max_ws_bytes =
            max_n_blk * (2048u + 16u * p.head_v_dim + 2048u + 2048u + 256u) * sizeof(__half) +
            max_n_blk * sizeof(float) + 256u;
        uint8_t* c16_base = c16_ws_base;
        if (!c16_base) {
            if (ensure_dev_buf_opt(gdn_c16_ws_, max_ws_bytes)) {
                c16_base = static_cast<uint8_t*>(gdn_c16_ws_->native_handle());
            }
        }
        if (c16_base) {
            const auto* qkvz_base = static_cast<const float*>(qkvz.native_handle());
            const auto* zsep_base = z_sep ? static_cast<const float*>(z_sep->native_handle()) : nullptr;
            const auto* ba_base   = static_cast<const float*>(ba.native_handle());
            const auto* asep_base = alpha_sep ? static_cast<const float*>(alpha_sep->native_handle()) : nullptr;
            auto*       out_base  = static_cast<float*>(out.native_handle());
            const std::size_t v_dim = static_cast<std::size_t>(p.n_v_heads) * p.head_v_dim;
            for (uint32_t off = 0u; off < p.seq_len; off += gdn_slice_len) {
                const uint32_t sn = std::min<uint32_t>(gdn_slice_len, p.seq_len - off);
                const float* qkvz_s = qkvz_base + static_cast<std::size_t>(off) * p.qkvz_stride;
                const float* zsep_s = zsep_base ? (zsep_base + static_cast<std::size_t>(off) * v_dim) : nullptr;
                const float* ba_s   = ba_base + static_cast<std::size_t>(off) * p.ba_stride;
                const float* asep_s = asep_base ? (asep_base + static_cast<std::size_t>(off) * p.n_v_heads) : nullptr;
                float*       out_s  = out_base + static_cast<std::size_t>(off) * v_dim;

                if (sn >= 16u && p.conv_kernel <= 4u) {
                    dim3 cgrd((p.conv_dim + 255u) / 256u, (sn + 7u) / 8u);
                    si::gpu::k_gdn_conv1d_prefill<<<cgrd, 256u, 0, stream_->handle()>>>(
                        qkvz_s, p.qkvz_stride,
                        static_cast<const float*>(conv_w.native_handle()),
                        static_cast<const float*>(conv_state.native_handle()),
                        co_ptr, sn, p.conv_dim, p.conv_kernel);
                    st = check_launch();
                    if (!st) return st;
                    si::gpu::k_gdn_conv1d_state_upd<<<(p.conv_dim + 255u) / 256u, 256u, 0, stream_->handle()>>>(
                        qkvz_s, p.qkvz_stride,
                        static_cast<float*>(conv_state.native_handle()),
                        sn, p.conv_dim, p.conv_kernel);
                    st = check_launch();
                    if (!st) return st;
                } else {
                    si::gpu::k_gdn_conv1d<<<(p.conv_dim + 255u) / 256u, 256u, 0, stream_->handle()>>>(
                        qkvz_s, p.qkvz_stride,
                        static_cast<const float*>(conv_w.native_handle()),
                        static_cast<float*>(conv_state.native_handle()),
                        co_ptr, sn, p.conv_dim, p.conv_kernel);
                    st = check_launch();
                    if (!st) return st;
                }

                const uint32_t n_chunks = (sn * R + 15u) >> 4u;
                const std::size_t n_blk = static_cast<std::size_t>(p.n_v_heads) * n_chunks;
                const std::size_t sz_w   = n_blk * 2048u * sizeof(__half);
                const std::size_t sz_u0  = n_blk * 16u * p.head_v_dim * sizeof(__half);
                const std::size_t sz_qd  = n_blk * 2048u * sizeof(__half);
                const std::size_t sz_kd  = n_blk * 2048u * sizeof(__half);
                const std::size_t sz_mqk = n_blk * 256u * sizeof(__half);
                uint8_t* base = c16_base;
                auto* d_w    = reinterpret_cast<__half*>(base);
                auto* d_u0   = reinterpret_cast<__half*>(base + sz_w);
                auto* d_qd   = reinterpret_cast<__half*>(base + sz_w + sz_u0);
                auto* d_kd   = reinterpret_cast<__half*>(base + sz_w + sz_u0 + sz_qd);
                auto* d_mqk  = reinterpret_cast<__half*>(base + sz_w + sz_u0 + sz_qd + sz_kd);
                auto* d_gend = reinterpret_cast<float*>(base + ((sz_w + sz_u0 + sz_qd + sz_kd + sz_mqk + 15u) & ~std::size_t{15u}));

                si::gpu::k_gdn_chunk16_prep<<<dim3(p.n_v_heads, n_chunks), 128u, 0, stream_->handle()>>>(
                    co_ptr, ba_s, p.ba_stride, asep_s,
                    a_log ? static_cast<const float*>(a_log->native_handle()) : nullptr,
                    dt_bias ? static_cast<const float*>(dt_bias->native_handle()) : nullptr,
                    d_w, d_u0, d_qd, d_kd, d_mqk, d_gend,
                    sn, p.conv_dim, p.n_k_heads, p.n_v_heads, p.head_v_dim,
                    p.a_is_neg_exp ? 1u : 0u, p.tiled_v_heads ? 1u : 0u, p.decay_min, 1u, R);
                st = check_launch();
                if (!st) return st;
                if ((p.head_v_dim & 31u) == 0u) {
                    si::gpu::k_gdn_chunk16_recurrence_v32<<<dim3(p.n_v_heads, p.head_v_dim >> 5u), 256u, 0, stream_->handle()>>>(
                        d_w, d_u0, d_qd, d_kd, d_mqk, d_gend,
                        static_cast<float*>(ssm_state.native_handle()),
                        out_s, sn, p.n_v_heads, p.head_v_dim, R);
                } else {
                    si::gpu::k_gdn_chunk16_recurrence<<<dim3(p.n_v_heads, p.head_v_dim >> 4u), 128u, 0, stream_->handle()>>>(
                        d_w, d_u0, d_qd, d_kd, d_mqk, d_gend,
                        static_cast<float*>(ssm_state.native_handle()),
                        out_s, sn, p.n_v_heads, p.head_v_dim, R);
                }
                st = check_launch();
                if (!st) return st;
                si::gpu::k_gdn_rmsnorm_gate<<<sn * p.n_v_heads, 128u, 0, stream_->handle()>>>(
                    out_s, qkvz_s, p.qkvz_stride, zsep_s,
                    norm_w ? static_cast<const float*>(norm_w->native_handle()) : nullptr,
                    sn, p.conv_dim, p.n_v_heads, p.head_v_dim,
                    p.norm_eps, p.sigmoid_gate ? 1u : 0u, p.gate_before_norm ? 1u : 0u);
                st = check_launch();
                if (!st) return st;
            }
            return Status::ok();
        }
    }

    // Non-c16 fallback requires full-length co_ptr!
    if (gdn_slice_len < p.seq_len) {
        const std::size_t full_co = static_cast<std::size_t>(p.seq_len) * p.conv_dim * sizeof(float);
        if (Status st = ensure_dev_buf(gdn_conv_out_, full_co); !st) return st;
        co_ptr = static_cast<float*>(gdn_conv_out_->native_handle());
    }
    if (p.seq_len >= 16u && p.conv_kernel <= 4u) {
        dim3 cgrd((p.conv_dim + 255u) / 256u, (p.seq_len + 7u) / 8u);
        si::gpu::k_gdn_conv1d_prefill<<<cgrd, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(qkvz.native_handle()), p.qkvz_stride,
            static_cast<const float*>(conv_w.native_handle()),
            static_cast<const float*>(conv_state.native_handle()),
            co_ptr, p.seq_len, p.conv_dim, p.conv_kernel);
        st = check_launch();
        if (!st) return st;
        si::gpu::k_gdn_conv1d_state_upd<<<(p.conv_dim + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(qkvz.native_handle()), p.qkvz_stride,
            static_cast<float*>(conv_state.native_handle()),
            p.seq_len, p.conv_dim, p.conv_kernel);
        st = check_launch();
        if (!st) return st;
    } else {
        si::gpu::k_gdn_conv1d<<<(p.conv_dim + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(qkvz.native_handle()), p.qkvz_stride,
            static_cast<const float*>(conv_w.native_handle()),
            static_cast<float*>(conv_state.native_handle()),
            co_ptr, p.seq_len, p.conv_dim, p.conv_kernel);
        st = check_launch();
        if (!st) return st;
    }

    {
        dim3 norm_grd(p.seq_len, (1u + R) * p.n_k_heads);
        si::gpu::k_gdn_l2norm_qk<<<norm_grd, 64u, 0, stream_->handle()>>>(
            co_ptr, p.seq_len, p.conv_dim, p.n_k_heads, p.head_k_dim, R);
        st = check_launch();
        if (!st) return st;
    }

    if (p.seq_len >= 8u && p.head_k_dim == 128u && (p.head_v_dim == 128u || p.head_v_dim == 64u)) {
        dim3 vt_grd(p.n_v_heads, p.head_v_dim >> 3u);
        si::gpu::k_gdn_recurrence_prefill_vtile<<<vt_grd, 128u, 0, stream_->handle()>>>(
            co_ptr,
            static_cast<const float*>(ba.native_handle()), p.ba_stride,
            alpha_sep ? static_cast<const float*>(alpha_sep->native_handle()) : nullptr,
            a_log ? static_cast<const float*>(a_log->native_handle()) : nullptr,
            dt_bias ? static_cast<const float*>(dt_bias->native_handle()) : nullptr,
            static_cast<float*>(ssm_state.native_handle()),
            static_cast<float*>(out.native_handle()),
            p.seq_len, p.conv_dim, p.n_k_heads, p.n_v_heads, p.head_v_dim,
            p.a_is_neg_exp ? 1u : 0u, p.tiled_v_heads ? 1u : 0u, R, p.decay_min);
        st = check_launch();
        if (!st) return st;

        si::gpu::k_gdn_rmsnorm_gate<<<p.seq_len * p.n_v_heads, 128u, 0, stream_->handle()>>>(
            static_cast<float*>(out.native_handle()),
            static_cast<const float*>(qkvz.native_handle()), p.qkvz_stride,
            z_sep ? static_cast<const float*>(z_sep->native_handle()) : nullptr,
            norm_w ? static_cast<const float*>(norm_w->native_handle()) : nullptr,
            p.seq_len, p.conv_dim, p.n_v_heads, p.head_v_dim,
            p.norm_eps, p.sigmoid_gate ? 1u : 0u, p.gate_before_norm ? 1u : 0u);
        return check_launch();
    }

    si::gpu::k_gdn_recurrence<<<p.n_v_heads, 256u, 0, stream_->handle()>>>(
        co_ptr,
        static_cast<const float*>(qkvz.native_handle()), p.qkvz_stride,
        z_sep ? static_cast<const float*>(z_sep->native_handle()) : nullptr,
        static_cast<const float*>(ba.native_handle()), p.ba_stride,
        alpha_sep ? static_cast<const float*>(alpha_sep->native_handle()) : nullptr,
        a_log ? static_cast<const float*>(a_log->native_handle()) : nullptr,
        dt_bias ? static_cast<const float*>(dt_bias->native_handle()) : nullptr,
        norm_w ? static_cast<const float*>(norm_w->native_handle()) : nullptr,
        static_cast<float*>(ssm_state.native_handle()),
        static_cast<float*>(out.native_handle()),
        p.seq_len, p.conv_dim, p.n_k_heads, p.n_v_heads, p.head_k_dim, p.head_v_dim,
        p.norm_eps, p.a_is_neg_exp ? 1u : 0u, p.sigmoid_gate ? 1u : 0u, p.tiled_v_heads ? 1u : 0u,
        R, p.decay_min, p.gate_before_norm ? 1u : 0u);
    return check_launch();
}

Status CudaDevice::op_ple_gate_conv_add(Stream&,
                            const Buffer& k_proj, const Buffer& v_proj,
                            const Buffer& w_norm_key, const Buffer& w_norm_query,
                            const Buffer& w_norm_conv, const Buffer& w_conv1d,
                            Buffer& conv_hist, Buffer& h_stream,
                            const PleGpuParams& p) {
    q8_preq_invalidate(h_stream);
    if (p.seq_len == 0 || p.hidden_dim == 0 || p.hc_count == 0) return Status::ok();
    const uint32_t hlen = (p.conv_width > 1u) ? (p.conv_width - 1u) * p.dilation : 0u;
    if (hlen > 32u) return Status::unimplemented("cuda op_ple_gate_conv_add hist_len > 32");
    cudaSetDevice(dev_id_);
    const uint32_t hn = p.hc_count * p.hidden_dim;
    const std::size_t buf_bytes = (static_cast<std::size_t>(p.seq_len) * hn * sizeof(float) + 255u) & ~std::size_t{255u};
    float* gv_ptr = nullptr;
    float* gvn_ptr = nullptr;
    if (p.seq_len > 12u && !capturing_graph_) {
        if (Status st = ensure_dev_buf(phase_arena_, 2u * buf_bytes, 0u, nullptr, true); !st) return st;
        auto* ab = static_cast<uint8_t*>(phase_arena_->native_handle());
        gv_ptr  = reinterpret_cast<float*>(ab);
        gvn_ptr = reinterpret_cast<float*>(ab + buf_bytes);
    } else {
        const std::size_t alloc_ple_b = (p.seq_len <= 12u)
            ? std::max<std::size_t>(buf_bytes, static_cast<std::size_t>(12u) * p.hc_count * p.hidden_dim * sizeof(float))
            : buf_bytes;
        if (Status st = ensure_dev_buf(ple_gv_, buf_bytes, alloc_ple_b); !st) return st;
        if (Status st = ensure_dev_buf(ple_gvn_, buf_bytes, alloc_ple_b); !st) return st;
        gv_ptr  = static_cast<float*>(ple_gv_->native_handle());
        gvn_ptr = static_cast<float*>(ple_gvn_->native_handle());
    }
    dim3 g1(p.seq_len, p.hc_count);
    si::gpu::k_ple_gate<<<g1, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(k_proj.native_handle()),
        static_cast<const float*>(v_proj.native_handle()),
        static_cast<const float*>(h_stream.native_handle()),
        static_cast<const float*>(w_norm_key.native_handle()),
        static_cast<const float*>(w_norm_query.native_handle()),
        static_cast<const float*>(w_norm_conv.native_handle()),
        gv_ptr, gvn_ptr, p.seq_len, p.hidden_dim, p.hc_count, p.rms_eps, p.add_one ? 1u : 0u);
    Status st = check_launch();
    if (!st) return st;
    si::gpu::k_ple_conv_add<<<(hn + 255u) / 256u, 256u, 0, stream_->handle()>>>(
        gv_ptr, gvn_ptr,
        static_cast<const float*>(w_conv1d.native_handle()),
        static_cast<float*>(conv_hist.native_handle()),
        static_cast<float*>(h_stream.native_handle()),
        p.seq_len, hn, p.conv_width, p.dilation);
    return check_launch();
}

Status CudaDevice::op_moe_router_topk(Stream&, const Buffer& x, const Buffer& router_w,
                          Buffer& top_ids, Buffer& top_w,
                          uint32_t M, uint32_t H, uint32_t E, uint32_t top_k,
                          DType router_dtype, float router_scale,
                          bool norm_topk, const Buffer* post_scale,
                          uint32_t ep_start, uint32_t ep_count) {
    q8_preq_invalidate(top_ids); q8_preq_invalidate(top_w);
    if (M == 0u || M > 8u || E == 0u || E > 256u || top_k == 0u || top_k > 32u ||
        (H & 31u) != 0u ||
        (router_dtype != DType::BF16 && router_dtype != DType::Q8_0 && router_dtype != DType::F32)) {
        return Status::unimplemented("cuda op_moe_router_topk unsupported shape/dtype");
    }
    cudaSetDevice(dev_id_);
    ScopedEv ev_guard(*this, 3, M == prof_m_);
    const std::size_t log_b = std::max<std::size_t>(static_cast<std::size_t>(M) * E * sizeof(float),
                                                    static_cast<std::size_t>(8u) * 256u * sizeof(float));
    const std::size_t done_b = static_cast<std::size_t>(8u) * sizeof(uint32_t);
    if (Status st = ensure_dev_buf(moe_rtr_logits_, log_b, 0u,
            "cuda op_moe_router_topk logits missing in graph"); !st) return st;
    if (!moe_rtr_done_ || moe_rtr_done_->size_bytes() < done_b) {
        if (capturing_graph_) return Status::unimplemented("cuda op_moe_router_topk done missing in graph");
        auto b = allocate(done_b, MemDomain::DeviceLocal);
        if (!b) return b.status();
        moe_rtr_done_ = std::move(*b);
        cudaMemsetAsync(moe_rtr_done_->native_handle(), 0, done_b, stream_->handle());
    }
    const RadGgmlQ8_1* x_q8_ptr = nullptr;
    if (router_dtype == DType::Q8_0) {
        if (q8_preq_match(x, M * H)) {
            x_q8_ptr = static_cast<const RadGgmlQ8_1*>(q8_preq_buf_->native_handle());
        } else {
            const uint32_t slabs = M * (H >> 5u);
            const std::size_t q8_b = static_cast<std::size_t>(slabs) * sizeof(RadGgmlQ8_1);
            if (Status st = ensure_dev_buf(q8_act_, q8_b,
                    static_cast<std::size_t>(12u) * (H >> 5u) * sizeof(RadGgmlQ8_1),
                    "cuda op_moe_router_topk q8 missing in graph"); !st) return st;
            auto* qm = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
            si::gpu::k_quantize_q8_1<<<(slabs + 3u) / 4u, 128u, 0, stream_->handle()>>>(
                static_cast<const float*>(x.native_handle()), qm, slabs);
            x_q8_ptr = qm;
        }
    }
    const std::size_t rb = dtype_nbytes(router_dtype, H);
    const dim3 grd(E, M);
    const float* ps_ptr = post_scale ? static_cast<const float*>(post_scale->native_handle()) : nullptr;
    auto launch_rtr = [&]<int DT>() {
        const bool rtr_pdl = has_pdl_ && (M == 1u);
        if (E <= 128u) {
            si::gpu::si_launch_pdl(rtr_pdl, grd, dim3(256u), stream_->handle(),
                si::gpu::k_moe_router_topk_softmax<DT, 128u, 1u>,
                DT == 1 ? nullptr : static_cast<const float*>(x.native_handle()), x_q8_ptr,
                static_cast<const uint8_t*>(router_w.native_handle()),
                static_cast<float*>(moe_rtr_logits_->native_handle()),
                static_cast<uint32_t*>(moe_rtr_done_->native_handle()),
                static_cast<int32_t*>(top_ids.native_handle()),
                static_cast<float*>(top_w.native_handle()),
                ps_ptr, M, H, E, top_k, rb, router_scale, norm_topk ? 1u : 0u, ep_start, ep_count, 1.0f);
        } else {
            si::gpu::si_launch_pdl(rtr_pdl, grd, dim3(256u), stream_->handle(),
                si::gpu::k_moe_router_topk_softmax<DT, 256u, 1u>,
                DT == 1 ? nullptr : static_cast<const float*>(x.native_handle()), x_q8_ptr,
                static_cast<const uint8_t*>(router_w.native_handle()),
                static_cast<float*>(moe_rtr_logits_->native_handle()),
                static_cast<uint32_t*>(moe_rtr_done_->native_handle()),
                static_cast<int32_t*>(top_ids.native_handle()),
                static_cast<float*>(top_w.native_handle()),
                ps_ptr, M, H, E, top_k, rb, router_scale, norm_topk ? 1u : 0u, ep_start, ep_count, 1.0f);
        }
    };
    if (router_dtype == DType::BF16)      launch_rtr.template operator()<0>();
    else if (router_dtype == DType::Q8_0) launch_rtr.template operator()<1>();
    else                                  launch_rtr.template operator()<2>();
    return check_launch();
}

Status CudaDevice::op_moe_fused_ffn(Stream&,
                        const Buffer& x, const Buffer& router_logits,
                        const Buffer& gate_exps, const Buffer& up_exps,
                        const Buffer& down_exps, Buffer& out,
                        const MoeFusedParams& p,
                        const Buffer* shexp_gate,
                        const Buffer* shexp_up,
                        const Buffer* shexp_down,
                        const Buffer* shexp_gate_inp,
                        const Buffer* router_bias,
                        const Buffer* expert_slot_map,
                        const Buffer* host_up_exps,
                        const Buffer* host_down_exps,
                        void* cputail_slot_dev,
                        uint32_t* cputail_dseq,
                        uint32_t* cputail_hits,
                        const Buffer* host_gate_exps) {
    (void)expert_slot_map; (void)host_up_exps; (void)host_down_exps; (void)host_gate_exps;
    (void)cputail_slot_dev; (void)cputail_dseq; (void)cputail_hits;
    if (p.M == 0 || p.H == 0 || p.FF == 0 || p.num_experts == 0 || p.top_k == 0) return Status::ok();
    ScopedEv ev_guard(*this, 4, p.M == prof_m_);
    if (!p.preselected_topk && p.num_experts > 512u) {
        return Status::unimplemented("cuda op_moe_fused_ffn num_experts > 512");
    }
    if (p.preselected_topk && router_bias == nullptr) {
        return Status::invalid_argument("cuda op_moe_fused_ffn preselected_topk requires top_weights in router_bias");
    }
    const bool want_shexp = (shexp_gate != nullptr && shexp_up != nullptr &&
                             shexp_down != nullptr && p.shexp_ff > 0u);
    if (want_shexp) {
        if (p.M > 12u || p.shexp_dtype != DType::Q8_0 ||
            (p.M == 1u ? (p.shexp_ff > 1024u) : (p.shexp_ff > 512u)) ||
            (p.shexp_ff & 31u) != 0u || (p.H & 31u) != 0u) {
            return Status::unimplemented("cuda op_moe_fused_ffn fused shexp requires M<=12, Q8_0");
        }
    }
    cudaSetDevice(dev_id_);

    static const bool disable_fp4_moe_alloc = []() {
        const char* e = std::getenv("SI_DISABLE_NVFP4_MOE");
        return e && e[0] == '1';
    }();
    const uint32_t max_grouped_e_alloc = p.preselected_topk ? 4096u : 512u;
    const bool skip_f32_act_alloc =
        has_fp4_mma_ && !disable_fp4_moe_alloc && !want_shexp && (p.M >= 64u) && !capturing_graph_ &&
        (p.num_experts <= max_grouped_e_alloc) && ((p.H & 255u) == 0u) && ((p.FF & 63u) == 0u) &&
        (p.non_gated ? (p.up_dtype == DType::MXFP4 && (p.FF & 127u) == 0u)
                     : (p.FF <= 512u && si::gpu::moe_dtype_supports_grouped(p.gate_dtype) &&
                        p.gate_dtype != DType::MXFP4 && p.gate_dtype != DType::NVFP4 &&
                        si::gpu::moe_dtype_supports_grouped(p.up_dtype) &&
                        p.up_dtype != DType::MXFP4 && p.up_dtype != DType::NVFP4 &&
                        si::gpu::moe_dtype_supports_grouped(p.down_dtype) && p.down_dtype != DType::NVFP4));

    const std::size_t act_bytes = static_cast<std::size_t>(p.M) * p.top_k * p.FF * sizeof(float);
    float* act_ptr = nullptr;
    if (!skip_f32_act_alloc) {
        if (p.M > 12u && !capturing_graph_) {
            if (Status st = ensure_dev_buf(phase_arena_, act_bytes, 0u, nullptr, true); !st) return st;
            act_ptr = static_cast<float*>(phase_arena_->native_handle());
        } else {
            const std::size_t alloc_act_b = std::max<std::size_t>(
                act_bytes, static_cast<std::size_t>(12u) * p.top_k * p.FF * sizeof(float));
            if (Status st = ensure_dev_buf(moe_act_, act_bytes, alloc_act_b); !st) return st;
            act_ptr = static_cast<float*>(moe_act_->native_handle());
        }
    }

    const int32_t* top_ids = nullptr;
    const float* top_w = nullptr;
    Status st = Status::ok();
    if (p.preselected_topk) {
        top_ids = static_cast<const int32_t*>(router_logits.native_handle());
        top_w   = static_cast<const float*>(router_bias->native_handle());
    } else {
        const std::size_t ids_bytes = static_cast<std::size_t>(p.M) * p.top_k * sizeof(int32_t);
        const std::size_t w_bytes   = static_cast<std::size_t>(p.M) * p.top_k * sizeof(float);
        const std::size_t alloc_ids = (p.M <= 12u) ? std::max<std::size_t>(ids_bytes, static_cast<std::size_t>(12u) * p.top_k * sizeof(int32_t)) : ids_bytes;
        const std::size_t alloc_w   = (p.M <= 12u) ? std::max<std::size_t>(w_bytes,   static_cast<std::size_t>(12u) * p.top_k * sizeof(float))   : w_bytes;
        if (Status st = ensure_dev_buf(moe_top_ids_, ids_bytes, alloc_ids); !st) return st;
        if (Status st = ensure_dev_buf(moe_top_w_, w_bytes, alloc_w); !st) return st;
        auto* tids_mut = static_cast<int32_t*>(moe_top_ids_->native_handle());
        auto* tw_mut   = static_cast<float*>(moe_top_w_->native_handle());
        if (p.sigmoid_gating) {
            si::gpu::k_moe_topk_sigmoid<<<p.M, 256u, 0, stream_->handle()>>>(
                static_cast<const float*>(router_logits.native_handle()),
                router_bias ? static_cast<const float*>(router_bias->native_handle()) : nullptr,
                tids_mut, tw_mut, p.M, p.num_experts, p.top_k,
                p.norm_topk_prob ? 1u : 0u, p.router_bias_on_logits ? 1u : 0u, p.weights_scale,
                p.ep_start, p.ep_count);
        } else {
            const float* ps_ptr = (p.post_topk_expert_scale && router_bias)
                                      ? static_cast<const float*>(router_bias->native_handle()) : nullptr;
            if (p.M == 1u && p.num_experts <= 256u) {
                si::gpu::si_launch_pdl(has_pdl_, dim3(1u), dim3(32u), stream_->handle(),
                    si::gpu::k_moe_topk_softmax_m1_warp,
                    static_cast<const float*>(router_logits.native_handle()),
                    tids_mut, tw_mut, p.num_experts, p.top_k, p.norm_topk_prob ? 1u : 0u, ps_ptr,
                    p.ep_start, p.ep_count);
            } else {
                si::gpu::k_moe_topk_softmax<<<p.M, 256u, 0, stream_->handle()>>>(
                    static_cast<const float*>(router_logits.native_handle()),
                    tids_mut, tw_mut, p.M, p.num_experts, p.top_k, p.norm_topk_prob ? 1u : 0u, ps_ptr,
                    p.ep_start, p.ep_count);
            }
        }
        st = check_launch();
        if (!st) return st;
        top_ids = tids_mut;
        top_w   = tw_mut;
    }

    auto uses_q8_1 = [](DType dt, int rad_ty) {
        return dt == DType::MXFP4 || (rad_ty >= RAD_GG_Q4_0 && rad_ty <= RAD_GG_IQ4_XS) || (rad_ty == RAD_GG_IQ3_XXS);
    };
    const int g_rad = si::gpu::dtype_to_rad_ggml(p.gate_dtype);
    const int u_rad = si::gpu::dtype_to_rad_ggml(p.up_dtype);
    const int d_rad = si::gpu::dtype_to_rad_ggml(p.down_dtype);

    static const bool disable_fp4_moe_pre = []() {
        const char* e = std::getenv("SI_DISABLE_NVFP4_MOE");
        return e && e[0] == '1';
    }();
    const uint32_t max_grouped_e = p.preselected_topk ? 4096u : 512u;
    const bool nvfp4_grouped = !p.non_gated && p.gate_dtype == DType::NVFP4 &&
                               p.up_dtype == DType::NVFP4 && p.down_dtype == DType::NVFP4 &&
                               ((p.H & 63u) == 0u) && ((p.FF & 63u) == 0u);
    const bool likely_fp4_moe =
        has_fp4_mma_ && !disable_fp4_moe_pre && !want_shexp && (p.M >= 64u) &&
        (p.num_experts <= max_grouped_e) && ((p.H & 255u) == 0u) && ((p.FF & 63u) == 0u) &&
        (p.non_gated ? (p.up_dtype == DType::MXFP4 && (p.FF & 127u) == 0u)
                     : (p.FF <= 512u && si::gpu::moe_dtype_supports_grouped(p.gate_dtype) &&
                        p.gate_dtype != DType::MXFP4 && p.gate_dtype != DType::NVFP4 &&
                        si::gpu::moe_dtype_supports_grouped(p.up_dtype) &&
                        p.up_dtype != DType::MXFP4 && p.up_dtype != DType::NVFP4 &&
                        si::gpu::moe_dtype_supports_grouped(p.down_dtype) && p.down_dtype != DType::NVFP4));

    ScopedQ8Invalidate inv_moe_out{this, &out};
    RadGgmlQ8_1* x_q8_ptr = nullptr;
    const bool moe_hit_preq = (!likely_fp4_moe &&
        (uses_q8_1(p.gate_dtype, g_rad) || uses_q8_1(p.up_dtype, u_rad) || want_shexp) &&
        (p.H & 31u) == 0u && q8_preq_match(x, p.M * p.H));
    if (moe_hit_preq) {
        x_q8_ptr = static_cast<RadGgmlQ8_1*>(q8_preq_buf_->native_handle());
    } else if (!likely_fp4_moe && (uses_q8_1(p.gate_dtype, g_rad) || uses_q8_1(p.up_dtype, u_rad) || want_shexp) && (p.H & 31u) == 0u) {
        const uint32_t slabs = p.M * (p.H >> 5u);
        const std::size_t q8_b = static_cast<std::size_t>(slabs) * sizeof(RadGgmlQ8_1);
        const std::size_t q8_alloc = (p.M <= 12u)
            ? std::max<std::size_t>(q8_b, static_cast<std::size_t>(12u) * (p.H >> 5u) * sizeof(RadGgmlQ8_1))
            : q8_b;
        if (ensure_dev_buf_opt(q8_act_, q8_b, q8_alloc)) {
            x_q8_ptr = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
            si::gpu::k_quantize_q8_1<<<(slabs + 3u) / 4u, 128u, 0, stream_->handle()>>>(
                static_cast<const float*>(x.native_handle()), x_q8_ptr, slabs);
        }
    }

    static const bool enable_small_dedup_early = []() {
        const char* e = std::getenv("SI_DISABLE_SMALL_DEDUP_MOE");
        return !(e && e[0] == '1');
    }();
    static const uint32_t small_dedup_min_m = []() {
        const char* e = std::getenv("SI_SMALL_DEDUP_MIN_M");
        int v = e ? std::atoi(e) : 4;
        return (v >= 2 && v <= 7) ? static_cast<uint32_t>(v) : 4u;
    }();
    const bool prefer_small_dedup = enable_small_dedup_early && !p.non_gated &&
                                    p.M >= small_dedup_min_m && p.M <= 7u && (p.M * p.top_k) <= 96u;
    const bool can_grouped =
        (p.M >= 8u) && !prefer_small_dedup && (p.num_experts <= max_grouped_e) &&
        ((p.H & 31u) == 0u) && ((p.FF & 31u) == 0u) &&
        (nvfp4_grouped || likely_fp4_moe || x_q8_ptr != nullptr) &&
        (p.non_gated ? (p.up_dtype == DType::MXFP4)
                     : (si::gpu::moe_dtype_supports_grouped(p.gate_dtype) &&
                        p.gate_dtype != DType::MXFP4 &&
                        si::gpu::moe_dtype_supports_grouped(p.up_dtype) &&
                        p.up_dtype != DType::MXFP4)) &&
        si::gpu::moe_dtype_supports_grouped(p.down_dtype);

    if (can_grouped) {
        const uint32_t eff_E = (p.ep_count > 0u) ? p.ep_count : p.num_experts;
        const uint32_t n_pairs = p.M * p.top_k;
        const std::size_t off_bytes = std::max<std::size_t>(
            static_cast<std::size_t>(eff_E + 1u) * sizeof(uint32_t), 512u * sizeof(uint32_t));
        const std::size_t sp_bytes  = static_cast<std::size_t>(n_pairs) * sizeof(int32_t);
        const std::size_t alloc_sp  = (p.M <= 12u)
            ? std::max<std::size_t>(sp_bytes, static_cast<std::size_t>(12u) * p.top_k * sizeof(int32_t))
            : sp_bytes;
        if (Status st = ensure_dev_buf(moe_exp_off_, off_bytes); !st) return st;
        if (Status st = ensure_dev_buf(moe_sorted_pair_, sp_bytes, alloc_sp); !st) return st;
        auto* exp_off_ptr = static_cast<uint32_t*>(moe_exp_off_->native_handle());
        auto* sp_ptr      = static_cast<int32_t*>(moe_sorted_pair_->native_handle());

        if (eff_E > 512u) {
            si::gpu::k_moe_group_by_expert_large<<<1u, 256u, 0, stream_->handle()>>>(
                top_ids, exp_off_ptr, sp_ptr, n_pairs, eff_E);
        } else {
            si::gpu::k_moe_group_by_expert<<<1u, 256u, 0, stream_->handle()>>>(
                top_ids, exp_off_ptr, sp_ptr, n_pairs, eff_E);
        }
        st = check_launch();
        if (!st) return st;

        static const bool disable_fp4_moe = []() {
            const char* e = std::getenv("SI_DISABLE_NVFP4_MOE");
            return e && e[0] == '1';
        }();
        if (nvfp4_grouped) {
            const std::size_t gu_rb = dtype_nbytes(DType::NVFP4, p.H);
            const std::size_t gu_eb = static_cast<std::size_t>(p.FF) * gu_rb;
            const std::size_t dn_rb = dtype_nbytes(DType::NVFP4, p.FF);
            const std::size_t dn_eb = static_cast<std::size_t>(p.H) * dn_rb;
            const uint64_t eff_e = p.preselected_topk ? std::min<uint64_t>(eff_E, 128u) : static_cast<uint64_t>(eff_E);
            if (has_tensor_cores_ && has_int8_mma_ && p.M >= 16u &&
                static_cast<uint64_t>(p.M) * p.top_k >= eff_e * 3u) {
                dim3 grd_gu((p.FF + 63u) / 64u, eff_E, 1u);
                si::gpu::k_moe_grouped_nvfp4_f16_tc_gate_up<<<grd_gu, 256u, 0, stream_->handle()>>>(
                    static_cast<const float*>(x.native_handle()), exp_off_ptr, sp_ptr,
                    static_cast<const uint8_t*>(gate_exps.native_handle()),
                    static_cast<const uint8_t*>(up_exps.native_handle()),
                    act_ptr, p.H, p.FF, p.top_k, gu_rb, gu_eb, p.gelu ? 1u : 0u);
                st = check_launch();
                if (!st) return st;
                if (!p.accumulate_out) {
                    cudaMemsetAsync(out.native_handle(), 0,
                                    static_cast<std::size_t>(p.M) * p.H * sizeof(float),
                                    stream_->handle());
                }
                dim3 grd_dn((p.H + 63u) / 64u, eff_E, 1u);
                si::gpu::k_moe_grouped_nvfp4_f16_tc_down<<<grd_dn, 256u, 0, stream_->handle()>>>(
                    act_ptr, exp_off_ptr, sp_ptr, top_w,
                    static_cast<const uint8_t*>(down_exps.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.H, p.FF, p.top_k, dn_rb, dn_eb);
                return check_launch();
            }
            dim3 grd_gu((p.FF + 3u) / 4u, eff_E, 1u);
            si::gpu::k_moe_grouped_gate_up_act_nvfp4<<<grd_gu, 128u, 0, stream_->handle()>>>(
                static_cast<const float*>(x.native_handle()), exp_off_ptr, sp_ptr,
                static_cast<const uint8_t*>(gate_exps.native_handle()),
                static_cast<const uint8_t*>(up_exps.native_handle()),
                act_ptr, p.H, p.FF, p.top_k, gu_rb, gu_eb, p.gelu ? 1u : 0u);
            st = check_launch();
            if (!st) return st;
            if (!p.accumulate_out) {
                cudaMemsetAsync(out.native_handle(), 0,
                                static_cast<std::size_t>(p.M) * p.H * sizeof(float),
                                stream_->handle());
            }
            dim3 grd_dn((p.H + 3u) / 4u, eff_E, 1u);
            si::gpu::k_moe_grouped_down_scatter_nvfp4<<<grd_dn, 128u, 0, stream_->handle()>>>(
                act_ptr, exp_off_ptr, sp_ptr, top_w,
                static_cast<const uint8_t*>(down_exps.native_handle()),
                static_cast<float*>(out.native_handle()),
                p.H, p.FF, p.top_k, dn_rb, dn_eb);
            return check_launch();
        }

        const bool use_fp4_moe = has_fp4_mma_ && !disable_fp4_moe && (p.M >= 64u) &&
                                 ((p.H & 255u) == 0u) && ((p.FF & 63u) == 0u);

        bool fused_act_fp4 = false;
        uint32_t* fused_a_fp4_ptr = nullptr;
        uint32_t* fused_a_sf_ptr  = nullptr;
        if (p.non_gated) {
            const std::size_t rb = dtype_nbytes(DType::MXFP4, p.H);
            const std::size_t eb = static_cast<std::size_t>(p.FF) * rb;
            if (use_fp4_moe && (p.FF & 127u) == 0u) {
                const std::size_t x_fp4_b = static_cast<std::size_t>(p.M) * (p.H >> 1u);
                const std::size_t x_sf_b  = static_cast<std::size_t>(p.M) * (p.H >> 6u) * sizeof(uint32_t);
                if (Status st = ensure_dev_buf(nvfp4_a_, x_fp4_b); !st) return st;
                if (Status st = ensure_dev_buf(nvfp4_a_sf_, x_sf_b); !st) return st;
                auto* x_fp4_ptr = static_cast<uint32_t*>(nvfp4_a_->native_handle());
                auto* x_sf_ptr  = static_cast<uint32_t*>(nvfp4_a_sf_->native_handle());
                const uint32_t x_blks = p.M * (p.H >> 5u);
                si::gpu::k_f32_to_mxfp4_rowmajor<<<(x_blks + 255u) / 256u, 256u, 0, stream_->handle()>>>(
                    static_cast<const float*>(x.native_handle()), x_fp4_ptr, x_sf_ptr, p.M, p.H);
                dim3 grd((p.FF + 63u) / 64u, eff_E, 1u);
                const uint32_t a_rows = p.M * p.top_k;
                const std::size_t a_fp4_b = (static_cast<std::size_t>(a_rows) * (p.FF >> 1u) + 255u) & ~std::size_t{255u};
                const std::size_t a_sf_b  = (static_cast<std::size_t>(a_rows) * (p.FF >> 6u) * sizeof(uint32_t) + 255u) & ~std::size_t{255u};
                const std::size_t need_act_arena = a_fp4_b + a_sf_b;
                if (Status st = ensure_dev_buf(phase_arena_, need_act_arena, 0u, nullptr, true); !st) return st;
                auto* arena_b   = static_cast<uint8_t*>(phase_arena_->native_handle());
                auto* a_fp4_ptr = reinterpret_cast<uint32_t*>(arena_b);
                auto* a_sf_ptr  = reinterpret_cast<uint32_t*>(arena_b + a_fp4_b);
                si::gpu::k_moe_grouped_mxfp4_mma_up_relu_sqr<<<grd, 256u, 0, stream_->handle()>>>(
                    x_fp4_ptr, x_sf_ptr, exp_off_ptr, sp_ptr,
                    static_cast<const uint8_t*>(up_exps.native_handle()),
                    nullptr, a_fp4_ptr, a_sf_ptr, p.H, p.FF, p.top_k, rb, eb, p.relu_clamp);
                st = check_launch();
                if (!st) return st;
                if (!p.accumulate_out) {
                    cudaMemsetAsync(out.native_handle(), 0,
                                    static_cast<std::size_t>(p.M) * p.H * sizeof(float),
                                    stream_->handle());
                }
                const std::size_t drb = dtype_nbytes(DType::MXFP4, p.FF);
                const std::size_t deb = static_cast<std::size_t>(p.H) * drb;
                dim3 dgrd((p.H + 63u) / 64u, eff_E, 1u);
                si::gpu::k_moe_grouped_mxfp4_mma_down<<<dgrd, 256u, 0, stream_->handle()>>>(
                    a_fp4_ptr, a_sf_ptr, exp_off_ptr, sp_ptr, top_w,
                    static_cast<const uint8_t*>(down_exps.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.H, p.FF, p.top_k, drb, deb);
                return check_launch();
            }
            dim3 grd((p.FF + 3u) / 4u, eff_E, 1u);
            si::gpu::k_moe_grouped_up_relu_sqr_mxfp4<<<grd, 128u, 0, stream_->handle()>>>(
                x_q8_ptr, exp_off_ptr, sp_ptr,
                static_cast<const uint8_t*>(up_exps.native_handle()),
                act_ptr, p.H, p.FF, p.top_k, rb, eb, p.relu_clamp);
        } else {
            bool did_gu = false;
            if (use_fp4_moe) {
                const std::size_t x_fp4_b = static_cast<std::size_t>(p.M) * (p.H >> 1u);
                const std::size_t x_sf_b  = static_cast<std::size_t>(p.M) * (p.H >> 6u) * sizeof(uint32_t);
                if (Status st = ensure_dev_buf(nvfp4_a_, x_fp4_b); !st) return st;
                if (Status st = ensure_dev_buf(nvfp4_a_sf_, x_sf_b); !st) return st;
                auto* x_fp4_ptr = static_cast<uint32_t*>(nvfp4_a_->native_handle());
                auto* x_sf_ptr  = static_cast<uint32_t*>(nvfp4_a_sf_->native_handle());
                const uint32_t x_blks = p.M * (p.H >> 4u);
                si::gpu::k_f32_to_nvfp4_rowmajor<<<(x_blks + 255u) / 256u, 256u, 0, stream_->handle()>>>(
                    static_cast<const float*>(x.native_handle()), x_fp4_ptr, x_sf_ptr, p.M, p.H);
                if (p.FF <= 512u && p.down_dtype != DType::MXFP4 && (p.FF & 63u) == 0u) {
                    const uint32_t a_rows = p.M * p.top_k;
                    const std::size_t a_fp4_b = static_cast<std::size_t>(a_rows) * (p.FF >> 1u);
                    const std::size_t a_sf_b  = static_cast<std::size_t>(a_rows) * (p.FF >> 6u) * sizeof(uint32_t);
                    if (ensure_dev_buf_opt(nvfp4_b_, a_fp4_b) && ensure_dev_buf_opt(nvfp4_b_sf_, a_sf_b)) {
                        fused_a_fp4_ptr = static_cast<uint32_t*>(nvfp4_b_->native_handle());
                        fused_a_sf_ptr  = static_cast<uint32_t*>(nvfp4_b_sf_->native_handle());
                    }
                }
                did_gu = si::gpu::launch_moe_grouped_nvfp4_mma_gate_up(
                    p.gate_dtype, p.up_dtype, stream_->handle(),
                    x_fp4_ptr, x_sf_ptr, exp_off_ptr, sp_ptr,
                    static_cast<const uint8_t*>(gate_exps.native_handle()),
                    static_cast<const uint8_t*>(up_exps.native_handle()),
                    act_ptr, eff_E, p.H, p.FF, p.top_k, p.gelu,
                    fused_a_fp4_ptr, fused_a_sf_ptr);
                if (did_gu && fused_a_fp4_ptr && fused_a_sf_ptr) fused_act_fp4 = true;
            }
            if (!did_gu && has_int8_mma_ && p.M >= 64u) {
                did_gu = si::gpu::launch_moe_grouped_int8_mma_gate_up(
                    p.gate_dtype, p.up_dtype, stream_->handle(),
                    x_q8_ptr, exp_off_ptr, sp_ptr,
                    static_cast<const uint8_t*>(gate_exps.native_handle()),
                    static_cast<const uint8_t*>(up_exps.native_handle()),
                    act_ptr, eff_E, p.H, p.FF, p.top_k, p.gelu);
            }
            if (!did_gu && p.gate_dtype == p.up_dtype) {
                did_gu = si::gpu::launch_moe_grouped_gate_up_act(
                    p.gate_dtype, stream_->handle(), x_q8_ptr, exp_off_ptr, sp_ptr,
                    static_cast<const uint8_t*>(gate_exps.native_handle()),
                    static_cast<const uint8_t*>(up_exps.native_handle()),
                    act_ptr, eff_E, p.H, p.FF, p.top_k, p.gelu);
            }
            if (!did_gu && p.H == 2048u && p.gate_dtype == DType::IQ3_XXS && p.up_dtype == DType::IQ4_XS) {
                const std::size_t g_rb = dtype_nbytes(DType::IQ3_XXS, 2048u);
                const std::size_t g_eb = static_cast<std::size_t>(p.FF) * g_rb;
                const std::size_t u_rb = dtype_nbytes(DType::IQ4_XS, 2048u);
                const std::size_t u_eb = static_cast<std::size_t>(p.FF) * u_rb;
                dim3 grd((p.FF + 7u) / 8u, eff_E, 1u);
                si::gpu::k_moe_grouped_gate_up_mixed_h2048<RAD_GG_IQ3_XXS, RAD_GG_IQ4_XS>
                    <<<grd, 256u, 0, stream_->handle()>>>(
                        x_q8_ptr, exp_off_ptr, sp_ptr,
                        static_cast<const uint8_t*>(gate_exps.native_handle()),
                        static_cast<const uint8_t*>(up_exps.native_handle()),
                        act_ptr, p.FF, p.top_k, g_rb, g_eb, u_rb, u_eb, p.gelu ? 1u : 0u);
                did_gu = true;
            }
            if (!did_gu) {
                if (Status st = ensure_dev_buf(moe_gate_tmp_, act_bytes); !st) return st;
                auto* g_ptr = static_cast<float*>(moe_gate_tmp_->native_handle());
                if (!si::gpu::launch_moe_grouped_single_proj(
                        p.gate_dtype, stream_->handle(), x_q8_ptr, exp_off_ptr, sp_ptr,
                        static_cast<const uint8_t*>(gate_exps.native_handle()),
                        g_ptr, nullptr, eff_E, p.H, p.FF, p.top_k, false, false)) {
                    return Status::unimplemented("cuda grouped MoE unsupported gate dtype");
                }
                st = check_launch();
                if (!st) return st;
                if (!si::gpu::launch_moe_grouped_single_proj(
                        p.up_dtype, stream_->handle(), x_q8_ptr, exp_off_ptr, sp_ptr,
                        static_cast<const uint8_t*>(up_exps.native_handle()),
                        act_ptr, g_ptr, eff_E, p.H, p.FF, p.top_k, true, p.gelu)) {
                    return Status::unimplemented("cuda grouped MoE unsupported up dtype");
                }
            }
        }
        st = check_launch();
        if (!st) return st;

        if (use_fp4_moe && p.FF <= 512u && p.down_dtype != DType::MXFP4) {
            uint32_t* a_fp4_ptr = nullptr;
            uint32_t* a_sf_ptr  = nullptr;
            if (!p.non_gated && fused_act_fp4 && fused_a_fp4_ptr && fused_a_sf_ptr) {
                a_fp4_ptr = fused_a_fp4_ptr;
                a_sf_ptr  = fused_a_sf_ptr;
            } else {
                const uint32_t a_rows = p.M * p.top_k;
                const std::size_t a_fp4_b = static_cast<std::size_t>(a_rows) * (p.FF >> 1u);
                const std::size_t a_sf_b  = static_cast<std::size_t>(a_rows) * (p.FF >> 6u) * sizeof(uint32_t);
                if (Status st = ensure_dev_buf(nvfp4_a_, a_fp4_b); !st) return st;
                if (Status st = ensure_dev_buf(nvfp4_a_sf_, a_sf_b); !st) return st;
                a_fp4_ptr = static_cast<uint32_t*>(nvfp4_a_->native_handle());
                a_sf_ptr  = static_cast<uint32_t*>(nvfp4_a_sf_->native_handle());
                const uint32_t a_blks = a_rows * (p.FF >> 4u);
                si::gpu::k_f32_to_nvfp4_rowmajor<<<(a_blks + 255u) / 256u, 256u, 0, stream_->handle()>>>(
                    act_ptr, a_fp4_ptr, a_sf_ptr, a_rows, p.FF);
            }
            if (!p.accumulate_out) {
                cudaMemsetAsync(out.native_handle(), 0,
                                static_cast<std::size_t>(p.M) * p.H * sizeof(float),
                                stream_->handle());
            }
            if (si::gpu::launch_moe_grouped_nvfp4_mma_down(
                    p.down_dtype, stream_->handle(), a_fp4_ptr, a_sf_ptr, exp_off_ptr, sp_ptr, top_w,
                    static_cast<const uint8_t*>(down_exps.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    eff_E, p.H, p.FF, p.top_k)) {
                return check_launch();
            }
        }

        const uint32_t slabs = p.M * p.top_k * (p.FF >> 5u);
        const std::size_t q8_b = static_cast<std::size_t>(slabs) * sizeof(RadGgmlQ8_1);
        if (Status st = ensure_dev_buf(moe_q8_act_, q8_b); !st) return st;
        auto* act_q8_ptr = static_cast<RadGgmlQ8_1*>(moe_q8_act_->native_handle());
        si::gpu::k_quantize_q8_1<<<(slabs + 3u) / 4u, 128u, 0, stream_->handle()>>>(
            act_ptr, act_q8_ptr, slabs);
        st = check_launch();
        if (!st) return st;

        if (!p.accumulate_out) {
            cudaMemsetAsync(out.native_handle(), 0,
                            static_cast<std::size_t>(p.M) * p.H * sizeof(float),
                            stream_->handle());
        }
        const bool did_imma_dn = (has_int8_mma_ && p.M >= 64u) &&
            si::gpu::launch_moe_grouped_int8_mma_down(
                p.down_dtype, stream_->handle(), act_q8_ptr, exp_off_ptr, sp_ptr, top_w,
                static_cast<const uint8_t*>(down_exps.native_handle()),
                static_cast<float*>(out.native_handle()),
                eff_E, p.H, p.FF, p.top_k);
        if (!did_imma_dn && !si::gpu::launch_moe_grouped_down_scatter(
                p.down_dtype, stream_->handle(), act_q8_ptr, exp_off_ptr, sp_ptr, top_w,
                static_cast<const uint8_t*>(down_exps.native_handle()),
                static_cast<float*>(out.native_handle()),
                eff_E, p.H, p.FF, p.top_k)) {
            return Status::unimplemented("cuda grouped MoE unsupported down dtype");
        }
        st = check_launch();
        if (!st) return st;
        if (!want_shexp) return Status::ok();
    } else {

    RadGgmlQ8_1* act_q8_ptr = nullptr;
    if (uses_q8_1(p.down_dtype, d_rad) && (p.FF & 31u) == 0u) {
        const uint32_t extra_sh = (p.M == 1u && want_shexp && p.shexp_ff == p.FF) ? 1u : 0u;
        const uint32_t slabs = (p.M * p.top_k + extra_sh) * (p.FF >> 5u);
        const std::size_t q8_b = static_cast<std::size_t>(slabs) * sizeof(RadGgmlQ8_1);
        const std::size_t q8_alloc = (p.M <= 12u)
            ? std::max<std::size_t>(q8_b, static_cast<std::size_t>(12u * p.top_k + 1u) * (p.FF >> 5u) * sizeof(RadGgmlQ8_1))
            : q8_b;
        if (ensure_dev_buf_opt(moe_q8_act_, q8_b, q8_alloc)) {
            act_q8_ptr = static_cast<RadGgmlQ8_1*>(moe_q8_act_->native_handle());
        }
    }

    // High-occupancy 1-row/warp M==1 fused MoE (+ optional Q8_0 shared expert):
    // Launch 1: 1-row/warp Routed Gate+Up+Act (+ ShExp Gate+Up+Act + ShScale) -> ActF32 (L2-resident)
    // Launch 2: k_quantize_q8_1 (ActF32 -> ActQ8 in L2)
    // Launch 3: 1-row/warp Routed Down+Reduce (+ ShExp Down+Scale+Add)
    if (p.M == 1u && !p.non_gated && x_q8_ptr && act_q8_ptr &&
        (p.H & 31u) == 0u && (p.FF & 31u) == 0u &&
        si::gpu::moe_supports_q8_down_m1(p.down_dtype)) {
        const bool fuse_sh = want_shexp && (p.shexp_ff == p.FF);
        float* sc_ptr = nullptr;
        if (fuse_sh && ensure_dev_buf_opt(shexp_scale_, 64u)) {
            sc_ptr = static_cast<float*>(shexp_scale_->native_handle());
        }
        const bool use_sh = fuse_sh && (sc_ptr != nullptr);
        const uint32_t total_exps = p.top_k + (use_sh ? 1u : 0u);
        const std::size_t f32_act_b = static_cast<std::size_t>(total_exps) * p.FF * sizeof(float);
        float* m1_act_ptr = ensure_dev_buf_opt(moe_act_, f32_act_b,
                static_cast<std::size_t>(12u * p.top_k + 1u) * p.FF * sizeof(float))
            ? static_cast<float*>(moe_act_->native_handle()) : nullptr;
        if (m1_act_ptr && (!want_shexp || use_sh) &&
            si::gpu::launch_moe_gate_up_f32_shexp_m1(
                p.gate_dtype, p.up_dtype, stream_->handle(),
                static_cast<const float*>(x.native_handle()), x_q8_ptr, top_ids,
                static_cast<const uint8_t*>(gate_exps.native_handle()),
                static_cast<const uint8_t*>(up_exps.native_handle()),
                use_sh ? static_cast<const uint8_t*>(shexp_gate->native_handle()) : nullptr,
                use_sh ? static_cast<const uint8_t*>(shexp_up->native_handle()) : nullptr,
                (use_sh && shexp_gate_inp) ? static_cast<const float*>(shexp_gate_inp->native_handle()) : nullptr,
                m1_act_ptr, sc_ptr, p.H, p.FF, p.top_k, p.gelu, has_pdl_)) {
            const uint32_t q_slabs = total_exps * (p.FF >> 5u);
            si::gpu::si_launch_pdl(has_pdl_, dim3((q_slabs + 3u) >> 2u), dim3(128u), stream_->handle(),
                si::gpu::k_quantize_q8_1, m1_act_ptr, act_q8_ptr, q_slabs);
            st = check_launch();
            if (!st) return st;
            if (si::gpu::launch_moe_down_reduce_shexp_m1(
                    p.down_dtype, stream_->handle(),
                    act_q8_ptr, top_ids, top_w,
                    static_cast<const uint8_t*>(down_exps.native_handle()),
                    use_sh ? static_cast<const uint8_t*>(shexp_down->native_handle()) : nullptr,
                    sc_ptr, static_cast<float*>(out.native_handle()),
                    p.H, p.FF, p.top_k, p.accumulate_out, has_pdl_)) {
                return check_launch();
            }
        }
    }

    // Small-batch (2 <= M <= 6) deduplicated-expert path ON by default (opt-out via SI_DISABLE_SMALL_DEDUP_MOE=1)
    static const bool enable_small_dedup = []() {
        const char* e = std::getenv("SI_DISABLE_SMALL_DEDUP_MOE");
        return !(e && e[0] == '1');
    }();
    bool did_small_dedup = false;
    if (enable_small_dedup && !p.non_gated && p.M >= small_dedup_min_m && p.M <= 6u && (p.M * p.top_k) <= 96u &&
        x_q8_ptr != nullptr && act_q8_ptr != nullptr &&
        (p.H & 31u) == 0u && (p.FF & 31u) == 0u) {
        const uint32_t np = p.M * p.top_k;
        const std::size_t sm_bytes = 512u * sizeof(uint32_t); // UniqEid[96]+UniqOff[97]+UniqPairs[96]+UniqCnt[1]
        if (ensure_dev_buf_opt(moe_exp_off_, sm_bytes)) {
            auto* base = static_cast<uint32_t*>(moe_exp_off_->native_handle());
            int32_t*  u_eid   = reinterpret_cast<int32_t*>(base);
            uint32_t* u_off   = base + 128u;
            int32_t*  u_pairs = reinterpret_cast<int32_t*>(base + 256u);
            uint32_t* u_cnt   = base + 384u;
            si::gpu::k_moe_small_group_uniq<<<1u, 32u, 0, stream_->handle()>>>(
                top_ids, u_eid, u_off, u_pairs, u_cnt, np);
            if (si::gpu::launch_moe_small_gate_up_mixed(
                    p.gate_dtype, p.up_dtype, stream_->handle(),
                    x_q8_ptr, u_eid, u_off, u_pairs, u_cnt,
                    static_cast<const uint8_t*>(gate_exps.native_handle()),
                    static_cast<const uint8_t*>(up_exps.native_handle()),
                    act_ptr, p.M, p.H, p.FF, p.top_k, p.gelu)) {
                st = check_launch();
                if (!st) return st;
                const uint32_t slabs = p.M * p.top_k * (p.FF >> 5u);
                si::gpu::k_quantize_q8_1<<<(slabs + 3u) / 4u, 128u, 0, stream_->handle()>>>(
                    act_ptr, act_q8_ptr, slabs);
                if (!p.accumulate_out) {
                    cudaMemsetAsync(out.native_handle(), 0,
                                    static_cast<std::size_t>(p.M) * p.H * sizeof(float),
                                    stream_->handle());
                }
                if (si::gpu::launch_moe_small_down(
                        p.down_dtype, stream_->handle(), act_q8_ptr,
                        u_eid, u_off, u_pairs, u_cnt, top_w,
                        static_cast<const uint8_t*>(down_exps.native_handle()),
                        static_cast<float*>(out.native_handle()),
                        p.M, p.H, p.FF, p.top_k)) {
                    st = check_launch();
                    if (!st) return st;
                    did_small_dedup = true;
                }
            }
        }
    }
    bool did_fused_mxfp4_up_q8 = false;
    if (did_small_dedup) {
        // Skip duplicate non-grouped fallback!
    } else if (p.non_gated) {
        if (p.up_dtype == DType::MXFP4 && act_q8_ptr &&
            si::gpu::launch_moe_up_relu_sqr_q8_mxfp4(
                stream_->handle(), x_q8_ptr, top_ids,
                static_cast<const uint8_t*>(up_exps.native_handle()),
                act_q8_ptr, p.M, p.H, p.FF, p.top_k, p.relu_clamp)) {
            did_fused_mxfp4_up_q8 = true;
        } else if (!si::gpu::launch_moe_up_relu_sqr(p.up_dtype, stream_->handle(),
                                                    static_cast<const float*>(x.native_handle()), x_q8_ptr,
                                                    top_ids, static_cast<const uint8_t*>(up_exps.native_handle()),
                                                    act_ptr, p.M, p.H, p.FF, p.top_k, p.relu_clamp)) {
            return Status::unimplemented("cuda op_moe_fused_ffn unsupported non-gated up dtype");
        }
    } else if (p.gate_dtype == p.up_dtype) {
        if (!si::gpu::launch_moe_gate_up_act(p.gate_dtype, stream_->handle(),
                                             static_cast<const float*>(x.native_handle()), x_q8_ptr,
                                             top_ids,
                                             static_cast<const uint8_t*>(gate_exps.native_handle()),
                                             static_cast<const uint8_t*>(up_exps.native_handle()),
                                             act_ptr, p.M, p.H, p.FF, p.top_k, p.gelu)) {
            return Status::unimplemented("cuda op_moe_fused_ffn unsupported gate/up dtype");
        }
    } else if (si::gpu::launch_moe_gate_up_act_mixed(p.gate_dtype, p.up_dtype, stream_->handle(),
                                                     static_cast<const float*>(x.native_handle()), x_q8_ptr,
                                                     top_ids,
                                                     static_cast<const uint8_t*>(gate_exps.native_handle()),
                                                     static_cast<const uint8_t*>(up_exps.native_handle()),
                                                     act_ptr, p.M, p.H, p.FF, p.top_k, p.gelu)) {
        // Fused zero-smem mixed-dtype Gate+Up+Activation!
    } else {
        // Mixed-quant MoE layer (e.g. gate=IQ3_XXS, up=IQ4_XS/Q4_K): stays 100% on GPU!
        const std::size_t alloc_gt = (p.M <= 12u)
            ? std::max<std::size_t>(act_bytes, static_cast<std::size_t>(12u) * p.top_k * p.FF * sizeof(float))
            : act_bytes;
        if (Status st = ensure_dev_buf(moe_gate_tmp_, act_bytes, alloc_gt); !st) return st;
        auto* g_ptr = static_cast<float*>(moe_gate_tmp_->native_handle());
        if (!si::gpu::launch_moe_single_proj(p.gate_dtype, stream_->handle(),
                                             static_cast<const float*>(x.native_handle()), x_q8_ptr,
                                             top_ids,
                                             static_cast<const uint8_t*>(gate_exps.native_handle()),
                                             g_ptr, nullptr, p.M, p.H, p.FF, p.top_k, false, false)) {
            return Status::unimplemented("cuda op_moe_fused_ffn unsupported gate dtype");
        }
        st = check_launch();
        if (!st) return st;
        if (!si::gpu::launch_moe_single_proj(p.up_dtype, stream_->handle(),
                                             static_cast<const float*>(x.native_handle()), x_q8_ptr,
                                             top_ids,
                                             static_cast<const uint8_t*>(up_exps.native_handle()),
                                             act_ptr, g_ptr, p.M, p.H, p.FF, p.top_k, true, p.gelu)) {
            return Status::unimplemented("cuda op_moe_fused_ffn unsupported up dtype");
        }
    }
    st = check_launch();
    if (!st) return st;

    if (!did_small_dedup) {
        if (act_q8_ptr && !did_fused_mxfp4_up_q8) {
            const uint32_t slabs = p.M * p.top_k * (p.FF >> 5u);
            si::gpu::k_quantize_q8_1<<<(slabs + 3u) / 4u, 128u, 0, stream_->handle()>>>(
                act_ptr, act_q8_ptr, slabs);
        }

        if (!si::gpu::launch_moe_down_reduce(p.down_dtype, stream_->handle(),
                                             act_ptr, act_q8_ptr, top_ids, top_w,
                                             static_cast<const uint8_t*>(down_exps.native_handle()),
                                             static_cast<float*>(out.native_handle()),
                                             p.M, p.H, p.FF, p.top_k)) {
            return Status::unimplemented("cuda op_moe_fused_ffn unsupported down dtype");
        }
        st = check_launch();
        if (!st) return st;
    }
    } // end else (!can_grouped)

    if (want_shexp && x_q8_ptr) {
        const std::size_t sa_bytes = static_cast<std::size_t>(p.M) * p.shexp_ff * sizeof(float);
        const std::size_t alloc_sa = (p.M <= 12u)
            ? std::max<std::size_t>(sa_bytes, static_cast<std::size_t>(12u) * p.shexp_ff * sizeof(float))
            : sa_bytes;
        if (Status st = ensure_dev_buf(shexp_act_, sa_bytes, alloc_sa); !st) return st;
        if (Status st = ensure_dev_buf(shexp_scale_, 64u); !st) return st;
        auto* sa_ptr = static_cast<float*>(shexp_act_->native_handle());
        auto* sc_ptr = static_cast<float*>(shexp_scale_->native_handle());
        const std::size_t gu_rb = dtype_nbytes(DType::Q8_0, p.H);
        const std::size_t dn_rb = dtype_nbytes(DType::Q8_0, p.shexp_ff);
        if (p.M == 1u) {
            si::gpu::k_shexp_gu_silu_sg_q8_0_m1<<<((p.shexp_ff + 1u) / 2u) + 1u, 64u, 0, stream_->handle()>>>(
                x_q8_ptr, static_cast<const float*>(x.native_handle()),
                static_cast<const uint8_t*>(shexp_gate->native_handle()),
                static_cast<const uint8_t*>(shexp_up->native_handle()),
                shexp_gate_inp ? static_cast<const float*>(shexp_gate_inp->native_handle()) : nullptr,
                sa_ptr, sc_ptr, p.H, p.shexp_ff, gu_rb, p.gelu ? 1u : 0u);
            st = check_launch();
            if (!st) return st;
            si::gpu::k_shexp_down_add_q8_0_m1<<<(p.H + 7u) / 8u, 256u, 0, stream_->handle()>>>(
                sa_ptr, sc_ptr, static_cast<const uint8_t*>(shexp_down->native_handle()),
                static_cast<float*>(out.native_handle()), p.H, p.shexp_ff, dn_rb);
            return check_launch();
        }
        auto launch_sh_mb = [&]<uint32_t MB>() -> Status {
            si::gpu::k_shexp_gu_silu_sg_q8_0_mb<MB><<<((p.shexp_ff + 1u) / 2u) + 1u, 64u, 0, stream_->handle()>>>(
                x_q8_ptr, static_cast<const float*>(x.native_handle()),
                static_cast<const uint8_t*>(shexp_gate->native_handle()),
                static_cast<const uint8_t*>(shexp_up->native_handle()),
                shexp_gate_inp ? static_cast<const float*>(shexp_gate_inp->native_handle()) : nullptr,
                sa_ptr, sc_ptr, p.H, p.shexp_ff, gu_rb, p.gelu ? 1u : 0u);
            Status s1 = check_launch();
            if (!s1) return s1;
            if (p.shexp_ff <= p.H && (p.shexp_ff & 31u) == 0u) {
                const uint32_t sa_slabs = MB * (p.shexp_ff >> 5u);
                const std::size_t sa_q8_b = static_cast<std::size_t>(sa_slabs) * sizeof(RadGgmlQ8_1);
                RadGgmlQ8_1* sa_q8_ptr = (q8_act_ && q8_act_->size_bytes() >= sa_q8_b)
                    ? static_cast<RadGgmlQ8_1*>(q8_act_->native_handle()) : x_q8_ptr;
                if (sa_q8_ptr == static_cast<RadGgmlQ8_1*>(q8_preq_buf_ ? q8_preq_buf_->native_handle() : nullptr)) {
                    q8_preq_invalidate_all();
                }
                si::gpu::k_quantize_q8_1<<<(sa_slabs + 3u) / 4u, 128u, 0, stream_->handle()>>>(
                    sa_ptr, sa_q8_ptr, sa_slabs);
                si::gpu::k_shexp_down_add_q8_0_preq_mb<MB><<<(p.H + 3u) / 4u, 128u, 0, stream_->handle()>>>(
                    sa_q8_ptr, sc_ptr, static_cast<const uint8_t*>(shexp_down->native_handle()),
                    static_cast<float*>(out.native_handle()), p.H, p.shexp_ff, dn_rb);
            } else {
                si::gpu::k_shexp_down_add_q8_0_mb<MB><<<(p.H + 7u) / 8u, 256u, 0, stream_->handle()>>>(
                    sa_ptr, sc_ptr, static_cast<const uint8_t*>(shexp_down->native_handle()),
                    static_cast<float*>(out.native_handle()), p.H, p.shexp_ff, dn_rb);
            }
            return check_launch();
        };
        return dispatch_const_range<2u, 12u>(p.M, launch_sh_mb);
    }
    return Status::ok();
}

Status CudaDevice::op_build_draft_head_1bit(Stream&, const Buffer& lm_head_w, DType w_dtype,
                                uint32_t vocab, uint32_t K,
                                Buffer& out_signs, Buffer& out_scales) {
    if (K != 2048u || vocab == 0u) {
        return Status::unimplemented("cuda 2-bit draft head requires K=2048");
    }
    const int rty = si::gpu::dtype_to_rad_ggml(w_dtype);
    if (rty != RAD_GG_Q8_0 && rty != RAD_GG_Q6_K && rty != RAD_GG_Q5_K &&
        rty != RAD_GG_Q4_K && rty != RAD_GG_Q4_0) {
        return Status::unimplemented("cuda 2-bit draft head unsupported dtype");
    }
    cudaSetDevice(dev_id_);
    const std::size_t rb = dtype_nbytes(w_dtype, K);
    auto launch = [&]<int T>() {
        si::gpu::k_draft_head_2bit_build_ggml<T><<<vocab, 64u, 0, stream_->handle()>>>(
            static_cast<const uint8_t*>(lm_head_w.native_handle()),
            static_cast<uint32_t*>(out_signs.native_handle()),
            static_cast<__half*>(out_scales.native_handle()),
            vocab, K, rb);
    };
    if (rty == RAD_GG_Q8_0)      launch.template operator()<RAD_GG_Q8_0>();
    else if (rty == RAD_GG_Q6_K) launch.template operator()<RAD_GG_Q6_K>();
    else if (rty == RAD_GG_Q5_K) launch.template operator()<RAD_GG_Q5_K>();
    else if (rty == RAD_GG_Q4_K) launch.template operator()<RAD_GG_Q4_K>();
    else                         launch.template operator()<RAD_GG_Q4_0>();
    return check_launch();
}

Status CudaDevice::op_draft_head_1bit_argmax_launch(Stream&, const Buffer& x,
                                        const Buffer& signs, const Buffer& scales,
                                        const Buffer& lm_head_w, DType w_dtype,
                                        uint32_t vocab, uint32_t K) {
    if (K != 2048u || vocab == 0u ||
        !d_argmax_val_ || !d_argmax_idx_ || !d_argmax_out_ || !h_argmax_pinned_) {
        return Status::unimplemented("cuda 2-bit draft head argmax unavailable");
    }
    const int rty = si::gpu::dtype_to_rad_ggml(w_dtype);
    if (rty != RAD_GG_Q8_0 && rty != RAD_GG_Q6_K && rty != RAD_GG_Q5_K &&
        rty != RAD_GG_Q4_K && rty != RAD_GG_Q4_0) {
        return Status::unimplemented("cuda 2-bit draft head argmax unsupported dtype");
    }
    cudaSetDevice(dev_id_);
    constexpr uint32_t kCands = 128u;
    si::gpu::k_draft_head_2bit_screen_k2048<<<kCands, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(x.native_handle()),
        static_cast<const uint32_t*>(signs.native_handle()),
        static_cast<const __half*>(scales.native_handle()),
        d_argmax_idx_, vocab);
    Status st = check_launch();
    if (!st) return st;

    const uint32_t slabs = K >> 5u;
    const std::size_t q8_b = static_cast<std::size_t>(slabs) * sizeof(RadGgmlQ8_1);
    const std::size_t q8_alloc = std::max<std::size_t>(q8_b, static_cast<std::size_t>(12u) * slabs * sizeof(RadGgmlQ8_1));
    if (Status st = ensure_dev_buf(q8_act_, q8_b, q8_alloc); !st) return st;
    auto* x_q8 = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
    si::gpu::k_quantize_q8_1<<<(slabs + 3u) / 4u, 128u, 0, stream_->handle()>>>(
        static_cast<const float*>(x.native_handle()), x_q8, slabs);
    const std::size_t rb = dtype_nbytes(w_dtype, K);
    auto launch_rr = [&]<int T>() {
        si::gpu::k_draft_head_rerank_ggml<T><<<kCands / 4u, 128u, 0, stream_->handle()>>>(
            x_q8, static_cast<const uint8_t*>(lm_head_w.native_handle()),
            d_argmax_idx_, d_argmax_val_, kCands, K, rb);
    };
    if (rty == RAD_GG_Q8_0)      launch_rr.template operator()<RAD_GG_Q8_0>();
    else if (rty == RAD_GG_Q6_K) launch_rr.template operator()<RAD_GG_Q6_K>();
    else if (rty == RAD_GG_Q5_K) launch_rr.template operator()<RAD_GG_Q5_K>();
    else if (rty == RAD_GG_Q4_K) launch_rr.template operator()<RAD_GG_Q4_K>();
    else                         launch_rr.template operator()<RAD_GG_Q4_0>();
    st = check_launch();
    if (!st) return st;

    st = launch_argmax_stage2(kCands);
    if (!st) return st;
    cudaError_t e = cudaMemcpyAsync(h_argmax_pinned_, d_argmax_out_, sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream_->handle());
    return e == cudaSuccess ? Status::ok() : Status::device_error(cuda_err_str(e));
}

StatusOr<int32_t> CudaDevice::op_draft_head_1bit_argmax(Stream& s, const Buffer& x,
                                            const Buffer& signs, const Buffer& scales,
                                            const Buffer& lm_head_w, DType w_dtype,
                                            uint32_t vocab, uint32_t K) {
    Status st = op_draft_head_1bit_argmax_launch(s, x, signs, scales, lm_head_w, w_dtype, vocab, K);
    if (!st) return st;
    st = stream_->synchronize();
    if (!st) return st;
    return *h_argmax_pinned_;
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
CudaDevice::Nvfp4Plan* CudaDevice::get_or_create_nvfp4_plan(uint32_t M_pad, uint32_t N_pad, uint32_t K,
                                    bool c_is_f16,
                                    const void* a_mat, const void* a_sc_ptr,
                                    const void* b_mat, const void* b_sc_ptr,
                                    void* c_mat, std::size_t ws_bytes,
                                    bool can_autotune) {
    const uint64_t key = (c_is_f16 ? (1ULL << 63) : 0ULL) |
                         (static_cast<uint64_t>(M_pad) << 40) |
                         (static_cast<uint64_t>(N_pad) << 20) |
                         static_cast<uint64_t>(K);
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
            const uint64_t akey = (c_is_f16 ? (1ULL << 63) : 0ULL) |
                                  (static_cast<uint64_t>(nvfp4_m_bucket(M_pad)) << 40) |
                                  (static_cast<uint64_t>(N_pad) << 20) |
                                  static_cast<uint64_t>(K);
            if (auto ait = nvfp4_algo_cache_.find(akey); ait != nvfp4_algo_cache_.end()) {
                plan.algo = ait->second;
                plan.valid = true;
            } else {
                cublasLtMatmulPreference_t pref = nullptr;
                if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                    (void)cublasLtMatmulPreferenceSetAttribute(
                        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
                    constexpr int kMaxHeur = 8;
                    cublasLtMatmulHeuristicResult_t heurs[kMaxHeur]{};
                    int found = 0;
                    if (cublasLtMatmulAlgoGetHeuristic(cublaslt_, plan.desc, plan.layA, plan.layB,
                                                       plan.layC, plan.layC, pref, kMaxHeur,
                                                       heurs, &found) == CUBLAS_STATUS_SUCCESS &&
                        found > 0) {
                        int best_idx = 0;
                        static const bool disable_tune = []() {
                            const char* v = std::getenv("SI_DISABLE_NVFP4_AUTOTUNE");
                            return v && v[0] == '1';
                        }();
                        static const bool log_tune = []() {
                            const char* v = std::getenv("SI_PROFILE_NVFP4_TUNE");
                            return v && v[0] == '1';
                        }();
                        // Autotune compute-bound large-M prefill (K > N); DRAM-bound M<=32 uses heurs[0]
                        // to avoid L2-warm single-matrix autotune bias on cold multi-layer DRAM traffic.
                        const bool should_tune = (M_pad >= 128u && N_pad >= 1024u && K > N_pad);
                        if (!disable_tune && can_autotune && found > 1 && should_tune &&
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

} // namespace si::cuda
