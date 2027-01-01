#include "cuda_device.h"
#include "../common/core_gpu_kernels.h"

namespace si::cuda {

using si::gpu::k_add;
using si::gpu::k_silu_mul;
using si::gpu::k_scale_add;
using si::gpu::k_bias_add;
using si::gpu::k_rmsnorm;
using si::gpu::k_add_rmsnorm;
using si::gpu::k_postnorm_add_rmsnorm;
using si::gpu::k_softmax;
using si::gpu::k_rope;
using si::gpu::k_argmax_stage1;
using si::gpu::k_argmax_stage2;
using si::gpu::k_argmax_batch_stage1;
using si::gpu::k_argmax_batch_stage2;
using si::gpu::k_logit_filter_stage1;
using si::gpu::k_logit_filter_stage2;
using si::gpu::k_gemv_f32_tb_1row;
using si::gpu::k_gemv_f32_tb_mb;
using si::gpu::k_gemv_f32_tb;
using si::gpu::k_gemm_f32_tb_tiled;
using si::gpu::k_gemm_f32;

Status CudaDevice::init() {
    cudaError_t e = cudaSetDevice(dev_id_);
    if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));

    cudaDeviceProp prop{};
    if ((e = cudaGetDeviceProperties(&prop, dev_id_)) != cudaSuccess) {
        return Status::device_error(cuda_err_str(e));
    }
    cudaStream_t s = nullptr;
    if ((e = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)) != cudaSuccess) {
        return Status::device_error(cuda_err_str(e));
    }
    stream_ = std::make_unique<CudaStream>(*this, dev_id_, s);

    std::size_t mem_free = 0, mem_total = prop.totalGlobalMem;
    (void)cudaMemGetInfo(&mem_free, &mem_total);

    info_.id = "cuda:" + std::to_string(dev_id_);
    info_.backend_name = "cuda";
    info_.name = prop.name;
    info_.vendor = "NVIDIA";
    info_.arch = "sm_" + std::to_string(prop.major * 10 + prop.minor);
    info_.kind = prop.integrated ? DeviceKind::IntegratedGpu : DeviceKind::DiscreteGpu;
    info_.device_index = static_cast<uint32_t>(dev_id_);
    info_.mem_total_bytes = mem_total;
    info_.mem_avail_bytes = mem_free;
    info_.unified_memory = prop.integrated != 0;
    info_.supports_dmabuf = false;
    info_.coherent_host_group_id = info_.unified_memory ? 1u : 0u;
    info_.compute_units = static_cast<uint32_t>(prop.multiProcessorCount);
    int clock_khz = 0;
    (void)cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev_id_);
    info_.clock_mhz = clock_khz > 0 ? static_cast<uint32_t>(clock_khz / 1000) : 0u;
    info_.supported_ops = OpBit::CoreM0 | OpBit::MoeRoute;
    info_.supported_quants = QuantBit::F32 | QuantBit::F16 | QuantBit::BF16 |
                             QuantBit::FP8_E4M3 | QuantBit::I8 | QuantBit::MXFP4 | QuantBit::MXFP8 |
                             QuantBit::NVFP4 | QuantBit::NVFP4_SPLIT | QuantBit::AllGgml;
    cc_major_ = prop.major;
    cc_minor_ = prop.minor;
    int optin_smem = 0;
    if (cudaDeviceGetAttribute(&optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_id_) == cudaSuccess &&
        optin_smem > 0) {
        max_optin_smem_ = static_cast<std::size_t>(optin_smem);
    } else {
        max_optin_smem_ = prop.sharedMemPerBlock;
    }
    // Optional downward capability clamp for testing Pascal/Volta/Turing/Ampere/B200 fallbacks on newer GPUs.
    if (const char* fcc = std::getenv("SI_CUDA_FORCE_CC"); fcc && fcc[0] != '\0') {
        const int v = std::atoi(fcc);
        const int fm = v / 10;
        const int fn = v % 10;
        if (fm >= 6 && (fm < cc_major_ || (fm == cc_major_ && fn <= cc_minor_))) {
            cc_major_ = fm;
            cc_minor_ = fn;
            if (cc_major_ <= 6) max_optin_smem_ = std::min<std::size_t>(max_optin_smem_, 49152u);
            else if (cc_major_ == 7 && cc_minor_ >= 5) max_optin_smem_ = std::min<std::size_t>(max_optin_smem_, 65536u);
        }
    }
    // sm_60 (P100) has fast 2x-rate FP16; sm_61 (GTX 1050..1080 Ti, P40) has 1/64-rate FP16.
    has_fast_fp16_      = (cc_major_ > 6) || (cc_major_ == 6 && cc_minor_ == 0);
    has_cublas_fp16_tc_ = (cc_major_ >= 7);  // Volta sm_70+ cuBLAS FP16 Tensor Cores
    has_tensor_cores_   = (cc_major_ > 7) || (cc_major_ == 7 && cc_minor_ >= 5);  // Turing sm_75+ WMMA
    has_int8_mma_       = (cc_major_ >= 8);  // Ampere sm_80+ mma.sync / cp.async / BF16 TC
    if (has_tensor_cores_) {
        info_.supported_quants |= QuantBit::W8A8_NATIVE;
    }
    has_fp4_tc_         = (cc_major_ >= 10); // All Blackwell: sm_100/103 (B200/B300) + sm_120/121 (RTX 50xx/GB10)
    // Scale dequant scratch cap with GPU VRAM (16 MiB on 4 GB cards .. 96 MiB on 16+ GB cards).
    max_deq_scratch_bytes_ = std::clamp<std::size_t>(
        static_cast<std::size_t>(mem_total / 128ull),
        16ull * 1024ull * 1024ull,
        96ull * 1024ull * 1024ull);
    if (cublasCreate(&cublas_) == CUBLAS_STATUS_SUCCESS && cublas_) {
        (void)cublasSetStream(cublas_, stream_->handle());
        if (has_cublas_fp16_tc_) {
            (void)cublasSetMathMode(cublas_, CUBLAS_TENSOR_OP_MATH);
        }
        // Pre-warm cuBLAS TF32/FP32 and small/large-K FP16 cubins ONCE at init to eliminate ~40-50ms cold module-load spikes!
        void* dw = nullptr;
        constexpr std::size_t kWarmBytes = 1024u * 1024u * sizeof(uint16_t) + 1024u * 64u * sizeof(uint16_t) + 1024u * 64u * sizeof(float);
        if (cudaMalloc(&dw, kWarmBytes) == cudaSuccess && dw) {
            cudaMemsetAsync(dw, 0, kWarmBytes, stream_->handle());
            auto* wb = static_cast<uint8_t*>(dw);
            auto* wa = wb + 1024u * 1024u * sizeof(uint16_t);
            auto* wc = wa + 1024u * 64u * sizeof(uint16_t);
            const float a1 = 1.0f, b0 = 0.0f;
            const cublasGemmAlgo_t tc_algo = has_cublas_fp16_tc_ ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT;
            (void)cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, 64, &a1,
                               wb, CUDA_R_32F, 64, wa, CUDA_R_32F, 64, &b0, wc, CUDA_R_32F, 64,
                               has_int8_mma_ ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F, tc_algo);
            if (has_fast_fp16_) {
                (void)cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, 256, 64, 256, &a1,
                                   wb, CUDA_R_16F, 256, wa, CUDA_R_16F, 256, &b0, wc, CUDA_R_32F, 256,
                                   CUBLAS_COMPUTE_32F, tc_algo);
                (void)cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, 1024, 32, 1024, &a1,
                                   wb, CUDA_R_16F, 1024, wa, CUDA_R_16F, 1024, &b0, wc, CUDA_R_32F, 1024,
                                   CUBLAS_COMPUTE_32F, tc_algo);
                (void)cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, 1024, &a1,
                                   wb, CUDA_R_16F, 1024, wa, CUDA_R_16F, 1024, &b0, wc, CUDA_R_32F, 64,
                                   CUBLAS_COMPUTE_32F, tc_algo);
            }
            (void)cudaStreamSynchronize(stream_->handle());
            (void)cudaFree(dw);
        }
    } else {
        cublas_ = nullptr;
    }
    if (has_fp4_tc_) {
        if (cublasLtCreate(&cublaslt_) != CUBLAS_STATUS_SUCCESS) {
            cublaslt_ = nullptr;
        }
    }
    int mem_pools = 0;
    (void)cudaDeviceGetAttribute(&mem_pools, cudaDevAttrMemoryPoolsSupported, dev_id_);
    use_mem_pool_ = (mem_pools != 0);
    if (use_mem_pool_) {
        cudaMemPool_t pool = nullptr;
        if (cudaDeviceGetDefaultMemPool(&pool, dev_id_) == cudaSuccess && pool) {
            uint64_t thresh = UINT64_MAX;
            (void)cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &thresh);
        }
    }
    (void)cudaMallocHost(&pinned_h2d_, kPinnedH2DBytes * kH2DRingSlots);
    for (uint32_t i = 0; i < kH2DRingSlots; ++i) {
        (void)cudaEventCreateWithFlags(&h2d_ev_[i], cudaEventDisableTiming);
        h2d_in_flight_[i] = false;
    }
    (void)cudaMallocHost(&pinned_d2h_, kPinnedD2HBytes);
    (void)cudaMalloc(&d_pos_, sizeof(uint32_t));
    (void)cudaMallocHost(&h_pos_pinned_, sizeof(uint32_t) * kH2DRingSlots);
    (void)cudaMalloc(&d_argmax_val_, 16u * 128u * sizeof(float));
    (void)cudaMalloc(&d_argmax_idx_, 16u * 128u * sizeof(int32_t));
    (void)cudaMalloc(&d_argmax_out_, 16u * sizeof(int32_t));
    (void)cudaMalloc(&d_argmax_out_val_, 16u * sizeof(float));
    (void)cudaMallocHost(&h_argmax_pinned_, 16u * sizeof(int32_t));
    (void)cudaMallocHost(&h_argmax_val_pinned_, 16u * sizeof(float));
    (void)cudaMalloc(&d_lf_rows_, 16u * sizeof(LogitFilterRow));
    (void)cudaMallocHost(&h_lf_rows_pinned_, 16u * sizeof(LogitFilterRow));

    num_sms_ = static_cast<uint32_t>(prop.multiProcessorCount);
    if (const char* fsms = std::getenv("SI_CUDA_FORCE_SMS"); fsms && fsms[0] != '\0') {
        const int v = std::atoi(fsms);
        if (v >= 1 && v <= 1024) num_sms_ = static_cast<uint32_t>(v);
    }
    char extra[320];
    has_coop_launch_ = (prop.cooperativeLaunch != 0) && !env_flag_enabled("SI_DISABLE_COOP");
    has_pdl_ = (cc_major_ >= 9) && !env_flag_enabled("SI_CUDA_DISABLE_PDL");
    prewarm_cuda_kernel(reinterpret_cast<const void*>(si::gpu::k_rmsnorm));
    init_gemm_runtime();
    init_moe_gdn_runtime();
    init_attn_runtime();
    std::snprintf(extra, sizeof(extra),
                  "cc=%d.%d sms=%u mem_bus=%dbit smem=%zuKB fp16=%d tc=%d mma80=%d fp4_tc=%d fp4_mma=%d pdl=%d",
                  cc_major_, cc_minor_, num_sms_, prop.memoryBusWidth, max_optin_smem_ / 1024u,
                  has_fast_fp16_ ? 1 : 0, has_tensor_cores_ ? 1 : 0, has_int8_mma_ ? 1 : 0,
                  has_fp4_tc_ ? 1 : 0, has_fp4_mma_ ? 1 : 0, has_pdl_ ? 1 : 0);
    info_.extra_info = extra;
    return Status::ok();
}


CudaDevice::~CudaDevice() {
    cudaSetDevice(dev_id_);
    invalidate_decode_graph();
    for (auto& r : prof_recs_) {
        if (r.s) cudaEventDestroy(r.s);
        if (r.e) cudaEventDestroy(r.e);
    }
    prof_recs_.clear();
    q8_act_.reset();
    q8_preq_buf_.reset();
    q8_preq_invalidate_all();
    moe_rtr_logits_.reset();
    moe_rtr_done_.reset();
    splitk_po_.reset();
    splitk_ml_.reset();
    fa2_splitk_po_.reset();
    fa2_splitk_ml_.reset();
    gdn_conv_out_.reset();
    gdn_c16_ws_.reset();
    moe_top_ids_.reset();
    moe_top_w_.reset();
    moe_gate_tmp_.reset();
    moe_act_.reset();
    moe_q8_act_.reset();
    moe_exp_off_.reset();
    moe_sorted_pair_.reset();
    hc_n_.reset();
    hc_lo_.reset();
    hc_lo_inj_.reset();
    hc_gate_.reset();
    cublas_a_f16_.reset();
    cublas_b_f16_.reset();
    cublas_b_f32_.reset();
    nf2_up_scratch_.reset();
    nvfp4_a_.reset();
    nvfp4_a_sf_.reset();
    nvfp4_a_invalidate();
    nvfp4_b_.reset();
    nvfp4_b_sf_.reset();
    nvfp4_c_pad_.reset();
    cublaslt_ws_.reset();
    for (auto& [k, pl] : nvfp4_plan_cache_) {
        if (pl.layC) cublasLtMatrixLayoutDestroy(pl.layC);
        if (pl.layB) cublasLtMatrixLayoutDestroy(pl.layB);
        if (pl.layA) cublasLtMatrixLayoutDestroy(pl.layA);
        if (pl.desc) cublasLtMatmulDescDestroy(pl.desc);
    }
    nvfp4_plan_cache_.clear();
    nvfp4_algo_cache_.clear();
    phase_arena_.reset();
    shexp_act_.reset();
    shexp_scale_.reset();
    ple_gv_.reset();
    ple_gvn_.reset();
    if (cublaslt_) {
        (void)cublasLtDestroy(cublaslt_);
        cublaslt_ = nullptr;
    }
    if (cublas_) {
        (void)cublasDestroy(cublas_);
        cublas_ = nullptr;
    }
    if (stream_) (void)stream_->synchronize();
    for (uint32_t i = 0; i < kH2DRingSlots; ++i) {
        if (h2d_ev_[i]) cudaEventDestroy(h2d_ev_[i]);
        if (large_h2d_ev_[i]) cudaEventDestroy(large_h2d_ev_[i]);
    }
    if (pinned_h2d_) cudaFreeHost(pinned_h2d_);
    if (large_pinned_h2d_) cudaFreeHost(large_pinned_h2d_);
    if (bg_pinned_h2d_) cudaFreeHost(bg_pinned_h2d_);
    for (uint32_t i = 0; i < 4u; ++i) {
        if (bg_ev_[i]) cudaEventDestroy(bg_ev_[i]);
        if (bg_compute_ev_[i]) cudaEventDestroy(bg_compute_ev_[i]);
    }
    if (bg_sync_ev_) cudaEventDestroy(bg_sync_ev_);
    if (bg_h2d_stream_) cudaStreamDestroy(bg_h2d_stream_);
    if (pinned_d2h_) cudaFreeHost(pinned_d2h_);
    if (d_pos_) cudaFree(d_pos_);
    if (h_pos_pinned_) cudaFreeHost(h_pos_pinned_);
    if (d_argmax_val_) cudaFree(d_argmax_val_);
    if (d_argmax_idx_) cudaFree(d_argmax_idx_);
    if (d_argmax_out_) cudaFree(d_argmax_out_);
    if (d_argmax_out_val_) cudaFree(d_argmax_out_val_);
    if (h_argmax_pinned_) cudaFreeHost(h_argmax_pinned_);
    if (h_argmax_val_pinned_) cudaFreeHost(h_argmax_val_pinned_);
    if (d_lf_rows_) cudaFree(d_lf_rows_);
    if (h_lf_rows_pinned_) cudaFreeHost(h_lf_rows_pinned_);
}


uint64_t CudaDevice::query_free_mem_bytes() const noexcept {
    cudaSetDevice(dev_id_);
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        return static_cast<uint64_t>(free_b);
    }
    return info_.mem_avail_bytes;
}

StatusOr<BufferPtr> CudaDevice::allocate(std::size_t bytes, MemDomain domain) {
    if (capturing_graph_) {
        return Status::device_error("CUDA allocation attempted during decode graph capture");
    }
    if (bytes == 0) bytes = 64;
    cudaSetDevice(dev_id_);
    void* ptr = nullptr;
    bool host_vis = false;
    bool async_alloc = false;
    cudaError_t e = cudaSuccess;
    if (domain == MemDomain::HostPinned) {
        e = cudaMallocHost(&ptr, bytes);
        host_vis = true;
    } else if (domain == MemDomain::UnifiedShared) {
        e = cudaMallocManaged(&ptr, bytes);
        host_vis = true;
    } else if (use_mem_pool_) {
        e = cudaMallocAsync(&ptr, bytes, stream_->handle());
        async_alloc = (e == cudaSuccess);
        if (!async_alloc) {
            e = cudaMalloc(&ptr, bytes);
        }
    } else {
        e = cudaMalloc(&ptr, bytes);
    }
    if (e != cudaSuccess) return Status::out_of_memory(cuda_err_str(e));
    q8_preq_invalidate_ptr(ptr, bytes);
    return BufferPtr(std::make_shared<CudaBuffer>(*this, dev_id_, ptr, bytes, domain, host_vis,
                                                  async_alloc, stream_->handle()));
}

Status CudaDevice::copy_to_device(Buffer& dst, std::size_t dst_offset,
                      const void* src, std::size_t bytes) {
    if (dst_offset + bytes > dst.size_bytes()) return Status::invalid_argument("cuda copy_to_device OOB");
    if (bytes == 0) return Status::ok();
    q8_preq_invalidate(dst);
    cudaSetDevice(dev_id_);
    auto* dst_ptr = static_cast<uint8_t*>(dst.native_handle()) + dst_offset;
    if (pinned_h2d_ && bytes <= kPinnedH2DBytes) {
        const uint32_t slot = h2d_slot_++ & (kH2DRingSlots - 1u);
        if (h2d_in_flight_[slot] && h2d_ev_[slot]) {
            (void)cudaEventSynchronize(h2d_ev_[slot]);
        }
        auto* slot_ptr = static_cast<uint8_t*>(pinned_h2d_) + static_cast<std::size_t>(slot) * kPinnedH2DBytes;
        std::memcpy(slot_ptr, src, bytes);
        cudaError_t e = cudaMemcpyAsync(dst_ptr, slot_ptr, bytes, cudaMemcpyHostToDevice, stream_->handle());
        if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
        if (h2d_ev_[slot]) {
            (void)cudaEventRecord(h2d_ev_[slot], stream_->handle());
            h2d_in_flight_[slot] = true;
            return Status::ok();
        }
        return stream_->synchronize();
    }
    cudaError_t e = cudaMemcpyAsync(dst_ptr, src, bytes, cudaMemcpyHostToDevice, stream_->handle());
    if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
    return stream_->synchronize();
}

Status CudaDevice::copy_to_device_async(Stream&, Buffer& dst, std::size_t dst_offset,
                            const void* src, std::size_t bytes) {
    if (dst_offset + bytes > dst.size_bytes()) return Status::invalid_argument("cuda copy_to_device_async OOB");
    if (bytes == 0) return Status::ok();
    if (bytes <= kPinnedH2DBytes) {
        return copy_to_device(dst, dst_offset, src, bytes);
    }
    if (bytes > kLargePinnedH2DBytes) {
        return copy_to_device(dst, dst_offset, src, bytes);
    }
    cudaSetDevice(dev_id_);
    if (!large_pinned_h2d_) {
        if (cudaMallocHost(&large_pinned_h2d_, static_cast<std::size_t>(kH2DRingSlots) * kLargePinnedH2DBytes) != cudaSuccess) {
            large_pinned_h2d_ = nullptr;
            return copy_to_device(dst, dst_offset, src, bytes);
        }
        for (uint32_t i = 0; i < kH2DRingSlots; ++i) {
            if (cudaEventCreateWithFlags(&large_h2d_ev_[i], cudaEventDisableTiming) != cudaSuccess) {
                large_h2d_ev_[i] = nullptr;
            }
            large_h2d_in_flight_[i] = false;
        }
    }
    q8_preq_invalidate(dst);
    const uint32_t slot = large_h2d_slot_++ & (kH2DRingSlots - 1u);
    if (large_h2d_in_flight_[slot] && large_h2d_ev_[slot]) {
        (void)cudaEventSynchronize(large_h2d_ev_[slot]);
    }
    auto* slot_ptr = static_cast<uint8_t*>(large_pinned_h2d_) + static_cast<std::size_t>(slot) * kLargePinnedH2DBytes;
    std::memcpy(slot_ptr, src, bytes);
    auto* dst_ptr = static_cast<uint8_t*>(dst.native_handle()) + dst_offset;
    cudaError_t e = cudaMemcpyAsync(dst_ptr, slot_ptr, bytes, cudaMemcpyHostToDevice, stream_->handle());
    if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
    if (large_h2d_ev_[slot]) {
        (void)cudaEventRecord(large_h2d_ev_[slot], stream_->handle());
        large_h2d_in_flight_[slot] = true;
        return Status::ok();
    }
    return stream_->synchronize();
}

Status CudaDevice::copy_from_device(void* dst, const Buffer& src, std::size_t src_offset,
                        std::size_t bytes) {
    if (src_offset + bytes > src.size_bytes()) return Status::invalid_argument("cuda copy_from_device OOB");
    if (bytes == 0) return Status::ok();
    cudaSetDevice(dev_id_);
    const auto* src_ptr = static_cast<const uint8_t*>(src.native_handle()) + src_offset;
    if (pinned_d2h_ && bytes <= kPinnedD2HBytes) {
        cudaError_t e = cudaMemcpyAsync(pinned_d2h_, src_ptr, bytes, cudaMemcpyDeviceToHost, stream_->handle());
        if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
        Status st = stream_->synchronize();
        if (!st) return st;
        std::memcpy(dst, pinned_d2h_, bytes);
        return Status::ok();
    }
    cudaError_t e = cudaMemcpyAsync(dst, src_ptr, bytes, cudaMemcpyDeviceToHost, stream_->handle());
    if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
    return stream_->synchronize();
}

Status CudaDevice::copy_from_device_async(Stream&, void* dst, const Buffer& src,
                              std::size_t src_offset, std::size_t bytes) {
    if (src_offset + bytes > src.size_bytes()) return Status::invalid_argument("cuda copy_from_device_async OOB");
    if (bytes == 0) return Status::ok();
    cudaSetDevice(dev_id_);
    const auto* src_ptr = static_cast<const uint8_t*>(src.native_handle()) + src_offset;
    cudaError_t e = cudaMemcpyAsync(dst, src_ptr, bytes, cudaMemcpyDeviceToHost, stream_->handle());
    if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
    return Status::ok();
}

bool CudaDevice::register_host_memory(void* ptr, std::size_t bytes) {
    if (!ptr || bytes == 0) return false;
    cudaSetDevice(dev_id_);
    cudaError_t e = cudaHostRegister(ptr, bytes, cudaHostRegisterDefault);
    if (e == cudaErrorHostMemoryAlreadyRegistered) {
        (void)cudaGetLastError();
        return true;
    }
    if (e != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}

void CudaDevice::unregister_host_memory(void* ptr) {
    if (!ptr) return;
    cudaSetDevice(dev_id_);
    (void)cudaHostUnregister(ptr);
    cudaGetLastError();
}

Status CudaDevice::copy_to_device_bg_async(Buffer& dst, std::size_t dst_offset,
                               const void* src, std::size_t bytes,
                               uint32_t event_slot, bool src_is_pinned) {
    q8_preq_invalidate(dst);
    if (dst_offset + bytes > dst.size_bytes()) return Status::invalid_argument("cuda copy_to_device_bg_async OOB");
    if (bytes == 0) return Status::ok();
    if (!src_is_pinned) {
        return copy_to_device_bg(dst, dst_offset, src, bytes, false);
    }
    std::lock_guard<std::mutex> lk(bg_h2d_mu_);
    cudaSetDevice(dev_id_);
    if (!bg_h2d_stream_) {
        if (cudaStreamCreateWithFlags(&bg_h2d_stream_, cudaStreamNonBlocking) != cudaSuccess) {
            bg_h2d_stream_ = nullptr;
            return copy_to_device(dst, dst_offset, src, bytes);
        }
    }
    const uint32_t sidx = event_slot & 3u;
    if (!bg_ev_[sidx]) {
        (void)cudaEventCreateWithFlags(&bg_ev_[sidx], cudaEventDisableTiming);
    }
    auto* dst_base = static_cast<uint8_t*>(dst.native_handle()) + dst_offset;
    cudaError_t e = cudaMemcpyAsync(dst_base, src, bytes, cudaMemcpyHostToDevice, bg_h2d_stream_);
    if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
    if (bg_ev_[sidx]) {
        (void)cudaEventRecord(bg_ev_[sidx], bg_h2d_stream_);
    }
    return Status::ok();
}

Status CudaDevice::wait_bg_copy_on_stream(Stream&, uint32_t event_slot) {
    const uint32_t sidx = event_slot & 3u;
    if (!bg_ev_[sidx]) return Status::ok();
    cudaSetDevice(dev_id_);
    cudaError_t e = cudaStreamWaitEvent(stream_->handle(), bg_ev_[sidx], 0);
    return (e == cudaSuccess) ? Status::ok() : Status::device_error(cuda_err_str(e));
}

Status CudaDevice::record_compute_event(Stream&, uint32_t event_slot) {
    const uint32_t sidx = event_slot & 3u;
    cudaSetDevice(dev_id_);
    if (!bg_compute_ev_[sidx]) {
        if (cudaEventCreateWithFlags(&bg_compute_ev_[sidx], cudaEventDisableTiming) != cudaSuccess) {
            bg_compute_ev_[sidx] = nullptr;
            return Status::ok();
        }
    }
    cudaError_t e = cudaEventRecord(bg_compute_ev_[sidx], stream_->handle());
    return (e == cudaSuccess) ? Status::ok() : Status::device_error(cuda_err_str(e));
}

Status CudaDevice::wait_compute_event_on_bg(uint32_t event_slot) {
    const uint32_t sidx = event_slot & 3u;
    if (!bg_compute_ev_[sidx]) return Status::ok();
    std::lock_guard<std::mutex> lk(bg_h2d_mu_);
    cudaSetDevice(dev_id_);
    if (!bg_h2d_stream_) {
        if (cudaStreamCreateWithFlags(&bg_h2d_stream_, cudaStreamNonBlocking) != cudaSuccess) {
            bg_h2d_stream_ = nullptr;
            return Status::ok();
        }
    }
    cudaError_t e = cudaStreamWaitEvent(bg_h2d_stream_, bg_compute_ev_[sidx], 0);
    return (e == cudaSuccess) ? Status::ok() : Status::device_error(cuda_err_str(e));
}

Status CudaDevice::wait_compute_event_host(uint32_t event_slot) {
    const uint32_t sidx = event_slot & 3u;
    if (!bg_compute_ev_[sidx]) return stream_->synchronize();
    cudaSetDevice(dev_id_);
    cudaError_t e = cudaEventSynchronize(bg_compute_ev_[sidx]);
    return (e == cudaSuccess) ? Status::ok() : Status::device_error(cuda_err_str(e));
}

Status CudaDevice::copy_to_device_bg(Buffer& dst, std::size_t dst_offset,
                         const void* src, std::size_t bytes,
                         bool src_is_pinned) {
    q8_preq_invalidate(dst);
    if (dst_offset + bytes > dst.size_bytes()) return Status::invalid_argument("cuda copy_to_device_bg OOB");
    if (bytes == 0) return Status::ok();
    std::lock_guard<std::mutex> lk(bg_h2d_mu_);
    cudaSetDevice(dev_id_);
    if (!bg_h2d_stream_) {
        if (cudaStreamCreateWithFlags(&bg_h2d_stream_, cudaStreamNonBlocking) != cudaSuccess) {
            bg_h2d_stream_ = nullptr;
            return copy_to_device(dst, dst_offset, src, bytes);
        }
    }
    if (!bg_sync_ev_) {
        (void)cudaEventCreateWithFlags(&bg_sync_ev_, cudaEventBlockingSync | cudaEventDisableTiming);
    }
    auto sync_bg = [&]() -> cudaError_t {
        if (bg_sync_ev_) {
            cudaError_t er = cudaEventRecord(bg_sync_ev_, bg_h2d_stream_);
            if (er != cudaSuccess) return er;
            return cudaEventSynchronize(bg_sync_ev_);
        }
        return cudaStreamSynchronize(bg_h2d_stream_);
    };
    auto* dst_base = static_cast<uint8_t*>(dst.native_handle()) + dst_offset;
    const auto* src_base = static_cast<const uint8_t*>(src);
    if (src_is_pinned) {
        cudaError_t e = cudaMemcpyAsync(dst_base, src_base, bytes, cudaMemcpyHostToDevice, bg_h2d_stream_);
        if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
        e = sync_bg();
        return (e == cudaSuccess) ? Status::ok() : Status::device_error(cuda_err_str(e));
    }
    if (!bg_pinned_h2d_) {
        if (cudaMallocHost(&bg_pinned_h2d_, kBgPinnedH2DBytes) != cudaSuccess) {
            bg_pinned_h2d_ = nullptr;
        }
    }
    if (bg_pinned_h2d_) {
        std::size_t off = 0u;
        while (off < bytes) {
            const std::size_t chunk = std::min(kBgPinnedH2DBytes, bytes - off);
            std::memcpy(bg_pinned_h2d_, src_base + off, chunk);
            cudaError_t e = cudaMemcpyAsync(dst_base + off, bg_pinned_h2d_, chunk,
                                            cudaMemcpyHostToDevice, bg_h2d_stream_);
            if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
            e = sync_bg();
            if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
            off += chunk;
        }
        return Status::ok();
    }
    cudaError_t e = cudaMemcpyAsync(dst_base, src_base, bytes, cudaMemcpyHostToDevice, bg_h2d_stream_);
    if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
    e = sync_bg();
    return (e == cudaSuccess) ? Status::ok() : Status::device_error(cuda_err_str(e));
}

bool CudaDevice::can_access_peer(const Device& other) const noexcept {
    if (other.info().backend_name != "cuda") return false;
    const auto* peer = dynamic_cast<const CudaDevice*>(&other);
    if (!peer || peer->dev_id_ == dev_id_) return false;
    int can = 0;
    return cudaDeviceCanAccessPeer(&can, dev_id_, peer->dev_id_) == cudaSuccess && can != 0;
}

Status CudaDevice::copy_from_peer(Buffer& dst, std::size_t dst_offset,
                      const Buffer& src, std::size_t src_offset,
                      std::size_t bytes) {
    q8_preq_invalidate(dst);
    const auto* src_cb = dynamic_cast<const CudaBuffer*>(&src);
    if (!src_cb) return Status::invalid_argument("Non-CUDA source buffer in copy_from_peer");
    cudaSetDevice(dev_id_);
    (void)cudaDeviceEnablePeerAccess(src_cb->cuda_dev_id(), 0);
    cudaError_t e = cudaMemcpyPeerAsync(
        static_cast<uint8_t*>(dst.native_handle()) + dst_offset, dev_id_,
        static_cast<const uint8_t*>(src.native_handle()) + src_offset, src_cb->cuda_dev_id(),
        bytes, stream_->handle());
    if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
    return stream_->synchronize();
}

Status CudaDevice::copy_buffer(Stream&, const Buffer& src, std::size_t src_offset,
                   Buffer& dst, std::size_t dst_offset, std::size_t bytes) {
    q8_preq_invalidate(dst);
    if (src_offset + bytes > src.size_bytes() || dst_offset + bytes > dst.size_bytes()) {
        return Status::invalid_argument("cuda copy_buffer OOB");
    }
    if (bytes == 0) return Status::ok();
    cudaSetDevice(dev_id_);
    cudaError_t e = cudaMemcpyAsync(
        static_cast<uint8_t*>(dst.native_handle()) + dst_offset,
        static_cast<const uint8_t*>(src.native_handle()) + src_offset,
        bytes, cudaMemcpyDeviceToDevice, stream_->handle());
    return e == cudaSuccess ? Status::ok() : Status::device_error(cuda_err_str(e));
}

Status CudaDevice::copy_buffer_2d(Stream&,
                      const Buffer& src, std::size_t src_offset, std::size_t src_pitch,
                      Buffer& dst, std::size_t dst_offset, std::size_t dst_pitch,
                      std::size_t width_bytes, std::size_t height) {
    q8_preq_invalidate(dst);
    if (width_bytes == 0u || height == 0u) return Status::ok();
    cudaSetDevice(dev_id_);
    cudaError_t e = cudaMemcpy2DAsync(
        static_cast<uint8_t*>(dst.native_handle()) + dst_offset, dst_pitch,
        static_cast<const uint8_t*>(src.native_handle()) + src_offset, src_pitch,
        width_bytes, height, cudaMemcpyDeviceToDevice, stream_->handle());
    return e == cudaSuccess ? Status::ok() : Status::device_error(cuda_err_str(e));
}

Status CudaDevice::fill_zero(Stream&, Buffer& dst, std::size_t offset, std::size_t bytes) {
    q8_preq_invalidate(dst);
    if (bytes == 0) return Status::ok();
    cudaSetDevice(dev_id_);
    cudaError_t e = cudaMemsetAsync(
        static_cast<uint8_t*>(dst.native_handle()) + offset,
        0, bytes, stream_->handle());
    return e == cudaSuccess ? Status::ok() : Status::device_error(cuda_err_str(e));
}

Status CudaDevice::op_add(Stream&, const Buffer& a, const Buffer& b, Buffer& y, const AddParams& p) {
    if (p.count == 0) return Status::ok();
    q8_preq_invalidate(y);
    cudaSetDevice(dev_id_);
    k_add<<<(p.count + 255u) / 256u, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(a.native_handle()),
        static_cast<const float*>(b.native_handle()),
        static_cast<float*>(y.native_handle()), p.count);
    return check_launch();
}

Status CudaDevice::op_silu_mul(Stream&, const Buffer& gate, const Buffer& up, Buffer& y, const SiluMulParams& p) {
    if (p.count == 0) return Status::ok();
    cudaSetDevice(dev_id_);
    if ((p.count & 31u) == 0u && p.count <= 12u * 32768u) {
        if (RadGgmlQ8_1* y_q8 = q8_preq_prepare(p.count)) {
            const uint32_t count4 = p.count >> 2u;
            si::gpu::si_launch_pdl(has_pdl_ && p.count <= 65536u, dim3((count4 + 255u) / 256u), dim3(256u), stream_->handle(),
                si::gpu::k_silu_mul_q8,
                static_cast<const float*>(gate.native_handle()),
                static_cast<const float*>(up.native_handle()),
                static_cast<float*>(y.native_handle()), y_q8, count4, p.gelu ? 1u : 0u);
            q8_preq_commit(y, p.count);
            return check_launch();
        }
    }
    q8_preq_invalidate(y);
    si::gpu::si_launch_pdl(has_pdl_ && p.count <= 65536u, dim3((p.count + 255u) / 256u), dim3(256u), stream_->handle(),
        k_silu_mul,
        static_cast<const float*>(gate.native_handle()),
        static_cast<const float*>(up.native_handle()),
        static_cast<float*>(y.native_handle()), p.count, p.gelu ? 1u : 0u);
    return check_launch();
}

Status CudaDevice::op_scale_add(Stream&, const Buffer& x, Buffer& y, const ScaleAddParams& p) {
    if (p.count == 0) return Status::ok();
    q8_preq_invalidate(y);
    cudaSetDevice(dev_id_);
    k_scale_add<<<(p.count + 255u) / 256u, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(x.native_handle()),
        static_cast<float*>(y.native_handle()), p.count, p.scale);
    return check_launch();
}

Status CudaDevice::op_bias_add(Stream&, const Buffer& bias, Buffer& y, const BiasAddParams& p) {
    const uint32_t total = p.rows * p.cols;
    if (total == 0) return Status::ok();
    q8_preq_invalidate(y);
    cudaSetDevice(dev_id_);
    k_bias_add<<<(total + 255u) / 256u, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(bias.native_handle()),
        static_cast<float*>(y.native_handle()), total, p.cols);
    return check_launch();
}

Status CudaDevice::op_rmsnorm(Stream&, const Buffer& x, const Buffer& w, Buffer& y, const RmsNormParams& p) {
    if (p.rows == 0 || p.cols == 0) return Status::ok();
    q8_preq_invalidate(y);
    if (p.rows >= 32u && (p.cols & 63u) == 0u && has_fp4_tc_ && has_nvfp4_planar_weights_ &&
        !nvfp4_lt_disabled() && x.native_handle() != y.native_handle() &&
        try_rmsnorm_nvfp4(x, w, y, p)) {
        return check_launch();
    }
    cudaSetDevice(dev_id_);
    const uint32_t blk = (p.cols >= 2048u) ? 512u : 256u;
    RadGgmlQ8_1* y_q8 = nullptr;
    const uint32_t elems = p.rows * p.cols;
    if (p.rows <= 12u && (p.cols & 31u) == 0u) {
        y_q8 = q8_preq_prepare(elems);
    }
    si::gpu::si_launch_pdl(has_pdl_ && p.rows == 1u, dim3(p.rows), dim3(blk), stream_->handle(),
        k_rmsnorm,
        static_cast<const float*>(x.native_handle()),
        static_cast<const float*>(w.native_handle()),
        static_cast<float*>(y.native_handle()), p.rows, p.cols, p.eps, p.add_one ? 1u : 0u,
        0u, 0u, static_cast<uint2*>(nullptr), y_q8);
    if (y_q8) q8_preq_commit(y, elems);
    else q8_preq_invalidate(y);
    return check_launch();
}

Status CudaDevice::op_add_rmsnorm(Stream&, const Buffer& a, const Buffer& b,
                      const Buffer& w, Buffer& h_out, Buffer& y_norm,
                      const RmsNormParams& p) {
    if (p.rows == 0 || p.cols == 0) return Status::ok();
    q8_preq_invalidate(h_out);
    q8_preq_invalidate(y_norm);
    if (p.rows >= 32u && (p.cols & 63u) == 0u && has_fp4_tc_ && has_nvfp4_planar_weights_ &&
        !nvfp4_lt_disabled() && h_out.native_handle() != y_norm.native_handle() &&
        try_add_rmsnorm_nvfp4(a, b, w, h_out, y_norm, p)) {
        return check_launch();
    }
    cudaSetDevice(dev_id_);
    const uint32_t blk = (p.cols >= 2048u) ? 512u : 256u;
    RadGgmlQ8_1* y_q8 = nullptr;
    const uint32_t elems = p.rows * p.cols;
    if (p.rows <= 12u && (p.cols & 31u) == 0u &&
        h_out.native_handle() != y_norm.native_handle()) {
        y_q8 = q8_preq_prepare(elems);
    }
    si::gpu::si_launch_pdl(has_pdl_ && p.rows == 1u, dim3(p.rows), dim3(blk), stream_->handle(),
        k_add_rmsnorm,
        static_cast<const float*>(a.native_handle()),
        static_cast<const float*>(b.native_handle()),
        static_cast<const float*>(w.native_handle()),
        static_cast<float*>(h_out.native_handle()),
        static_cast<float*>(y_norm.native_handle()),
        p.rows, p.cols, p.eps, p.add_one ? 1u : 0u, static_cast<uint2*>(nullptr), y_q8);
    q8_preq_invalidate(h_out);
    if (y_q8) q8_preq_commit(y_norm, elems);
    else q8_preq_invalidate(y_norm);
    return check_launch();
}

Status CudaDevice::op_postnorm_add_rmsnorm(Stream&, const Buffer& a, const Buffer& b,
                               const Buffer& w_post, const Buffer& w_next,
                               Buffer& h_out, Buffer& y_norm,
                               uint32_t rows, uint32_t cols,
                               float post_eps, bool post_add_one,
                               float next_eps, bool next_add_one) {
    if (rows == 0 || cols == 0) return Status::ok();
    if (rows >= 32u && (cols & 63u) == 0u && has_fp4_tc_ && has_nvfp4_planar_weights_ &&
        !nvfp4_lt_disabled() && h_out.native_handle() != y_norm.native_handle()) {
        q8_preq_invalidate(h_out);
        q8_preq_invalidate(y_norm);
        if (try_postnorm_add_rmsnorm_nvfp4(a, b, w_post, w_next, h_out, y_norm,
                                           rows, cols, post_eps, post_add_one, next_eps, next_add_one)) {
            return check_launch();
        }
    }
    cudaSetDevice(dev_id_);
    const uint32_t blk = (cols >= 2048u) ? 512u : 256u;
    RadGgmlQ8_1* y_q8 = nullptr;
    const uint32_t elems = rows * cols;
    if (rows <= 12u && (cols & 31u) == 0u && h_out.native_handle() != y_norm.native_handle()) {
        y_q8 = q8_preq_prepare(elems);
    }
    si::gpu::si_launch_pdl(has_pdl_ && rows == 1u, dim3(rows), dim3(blk), stream_->handle(),
        k_postnorm_add_rmsnorm,
        static_cast<const float*>(a.native_handle()),
        static_cast<const float*>(b.native_handle()),
        static_cast<const float*>(w_post.native_handle()),
        static_cast<const float*>(w_next.native_handle()),
        static_cast<float*>(h_out.native_handle()),
        static_cast<float*>(y_norm.native_handle()),
        rows, cols, post_eps, post_add_one ? 1u : 0u, next_eps, next_add_one ? 1u : 0u,
        static_cast<uint2*>(nullptr), y_q8);
    q8_preq_invalidate(h_out);
    if (y_q8) q8_preq_commit(y_norm, elems);
    else q8_preq_invalidate(y_norm);
    return check_launch();
}

Status CudaDevice::op_softmax(Stream&, const Buffer& x, Buffer& y, const SoftmaxParams& p) {
    if (p.rows == 0 || p.cols == 0) return Status::ok();
    q8_preq_invalidate(y);
    cudaSetDevice(dev_id_);
    k_softmax<<<p.rows, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(x.native_handle()),
        static_cast<float*>(y.native_handle()), p.rows, p.cols);
    return check_launch();
}

Status CudaDevice::op_rope(Stream&, const Buffer& x, Buffer& y, const RopeParams& p) {
    const uint32_t total = p.tokens * p.n_heads * (p.head_dim >> 1);
    if (total == 0) return Status::ok();
    q8_preq_invalidate(y);
    cudaSetDevice(dev_id_);
    k_rope<<<(total + 255u) / 256u, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(x.native_handle()),
        static_cast<float*>(y.native_handle()),
        p.tokens, p.n_heads, p.head_dim, p.pos_offset, p.theta, p.neox_style ? 1u : 0u, p.rope_dim,
        p.rope_proportional ? 1u : 0u);
    return check_launch();
}

Status CudaDevice::begin_decode_graph_capture(uint32_t pos_offset, uint32_t slot) {
    if (prof_ops_) return Status::unimplemented("disabled during SI_PROFILE_CUDA_OPS");
    if (!supports_decode_graph() || slot >= kMaxGraphSlots) return Status::unimplemented("CUDA decode graph unavailable");
    cudaSetDevice(dev_id_);
    if (decode_graph_exec_[slot]) {
        (void)cudaGraphExecDestroy(decode_graph_exec_[slot]);
        decode_graph_exec_[slot] = nullptr;
    }
    Status st = stream_->synchronize();
    if (!st) return st;
    const uint32_t pslot = pos_slot_++ & (kH2DRingSlots - 1u);
    h_pos_pinned_[pslot] = pos_offset;
    cudaError_t e = cudaMemcpyAsync(d_pos_, &h_pos_pinned_[pslot], sizeof(uint32_t),
                                    cudaMemcpyHostToDevice, stream_->handle());
    if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
    q8_preq_invalidate_all();
    const std::size_t pre_q8_b = static_cast<std::size_t>(12u) * 1024u * sizeof(RadGgmlQ8_1);
    ensure_dev_buf_opt(q8_preq_buf_, pre_q8_b);
    ensure_dev_buf_opt(q8_act_, pre_q8_b);
    e = cudaStreamBeginCapture(stream_->handle(), cudaStreamCaptureModeThreadLocal);
    if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
    capturing_graph_ = true;
    return Status::ok();
}

Status CudaDevice::end_decode_graph_capture(uint32_t slot) {
    if (!capturing_graph_ || slot >= kMaxGraphSlots) return Status::invalid_argument("not capturing decode graph");
    cudaSetDevice(dev_id_);
    capturing_graph_ = false;
    q8_preq_invalidate_all();
    cudaGraph_t graph = nullptr;
    cudaError_t e = cudaStreamEndCapture(stream_->handle(), &graph);
    if (e != cudaSuccess || !graph) {
        if (graph) cudaGraphDestroy(graph);
        return Status::device_error(e != cudaSuccess ? cuda_err_str(e) : "empty CUDA graph");
    }
    e = cudaGraphInstantiate(&decode_graph_exec_[slot], graph, 0);
    cudaGraphDestroy(graph);
    if (e != cudaSuccess || !decode_graph_exec_[slot]) {
        decode_graph_exec_[slot] = nullptr;
        return Status::device_error(cuda_err_str(e));
    }
    return Status::ok();
}

Status CudaDevice::launch_decode_graph(uint32_t pos_offset, uint32_t slot) {
    if (slot >= kMaxGraphSlots || !decode_graph_exec_[slot]) return Status::invalid_argument("no captured decode graph");
    q8_preq_invalidate_all();
    cudaSetDevice(dev_id_);
    const uint32_t pslot = pos_slot_++ & (kH2DRingSlots - 1u);
    h_pos_pinned_[pslot] = pos_offset;
    cudaError_t e = cudaMemcpyAsync(d_pos_, &h_pos_pinned_[pslot], sizeof(uint32_t),
                                    cudaMemcpyHostToDevice, stream_->handle());
    if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
    e = cudaGraphLaunch(decode_graph_exec_[slot], stream_->handle());
    return e == cudaSuccess ? Status::ok() : Status::device_error(cuda_err_str(e));
}

void CudaDevice::invalidate_decode_graph(uint32_t slot) noexcept {
    if (capturing_graph_) {
        cudaSetDevice(dev_id_);
        cudaGraph_t g = nullptr;
        (void)cudaStreamEndCapture(stream_->handle(), &g);
        if (g) cudaGraphDestroy(g);
        capturing_graph_ = false;
    }
    if (slot < kMaxGraphSlots) {
        if (decode_graph_exec_[slot]) {
            cudaSetDevice(dev_id_);
            (void)cudaGraphExecDestroy(decode_graph_exec_[slot]);
            decode_graph_exec_[slot] = nullptr;
        }
        return;
    }
    for (uint32_t i = 0u; i < kMaxGraphSlots; ++i) {
        if (decode_graph_exec_[i]) {
            cudaSetDevice(dev_id_);
            (void)cudaGraphExecDestroy(decode_graph_exec_[i]);
            decode_graph_exec_[i] = nullptr;
        }
    }
}

void CudaDevice::trim_prefill_scratch() noexcept {
    if (stream_) (void)stream_->synchronize();
    phase_arena_.reset();
    cublas_a_f16_.reset();
    cublas_b_f16_.reset();
    cublas_b_f32_.reset();
    nf2_up_scratch_.reset();
    nvfp4_a_.reset();
    nvfp4_a_sf_.reset();
    nvfp4_a_invalidate();
    nvfp4_b_.reset();
    nvfp4_b_sf_.reset();
    nvfp4_c_pad_.reset();
    cublaslt_ws_.reset();
    gdn_c16_ws_.reset();
    fa2_splitk_po_.reset();
    fa2_splitk_ml_.reset();
    if (gdn_conv_out_ && gdn_conv_out_->size_bytes() > 1024u * 1024u) gdn_conv_out_.reset();
    if (q8_act_ && q8_act_->size_bytes() > 1024u * 1024u) q8_act_.reset();
    if (moe_q8_act_ && moe_q8_act_->size_bytes() > 1024u * 1024u) moe_q8_act_.reset();
    if (use_mem_pool_) {
        cudaSetDevice(dev_id_);
        if (stream_) (void)stream_->synchronize();
        cudaMemPool_t pool = nullptr;
        if (cudaDeviceGetDefaultMemPool(&pool, dev_id_) == cudaSuccess && pool) {
            (void)cudaMemPoolTrimTo(pool, 0);
        }
    }
}

Status CudaDevice::op_argmax_batch_launch(Stream&, const Buffer& x, uint32_t rows, uint32_t count) {
    if (rows == 0u || rows > 16u || count == 0u ||
        !d_argmax_val_ || !d_argmax_idx_ || !d_argmax_out_ || !d_argmax_out_val_ ||
        !h_argmax_pinned_ || !h_argmax_val_pinned_) {
        return Status::unimplemented("cuda op_argmax_batch_launch unavailable");
    }
    cudaSetDevice(dev_id_);
    const uint32_t blocks = std::min<uint32_t>(128u, (count + 255u) / 256u);
    dim3 grd(blocks, rows);
    k_argmax_batch_stage1<<<grd, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(x.native_handle()), d_argmax_val_, d_argmax_idx_, count);
    Status st = check_launch();
    if (!st) return st;
    k_argmax_batch_stage2<<<dim3(1u, rows), 128u, 0, stream_->handle()>>>(
        d_argmax_val_, d_argmax_idx_, d_argmax_out_, d_argmax_out_val_, blocks);
    st = check_launch();
    if (!st) return st;
    cudaError_t e = cudaMemcpyAsync(h_argmax_pinned_, d_argmax_out_,
                                    static_cast<std::size_t>(rows) * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream_->handle());
    if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
    e = cudaMemcpyAsync(h_argmax_val_pinned_, d_argmax_out_val_,
                        static_cast<std::size_t>(rows) * sizeof(float),
                        cudaMemcpyDeviceToHost, stream_->handle());
    return e == cudaSuccess ? Status::ok() : Status::device_error(cuda_err_str(e));
}

Status CudaDevice::op_argmax_batch_read(Stream&, uint32_t rows, int32_t* out_ids, float* out_vals) {
    if (rows == 0u || rows > 16u || !h_argmax_pinned_ || !h_argmax_val_pinned_) {
        return Status::invalid_argument("cuda op_argmax_batch_read invalid");
    }
    Status st = stream_->synchronize();
    if (!st) return st;
    if (out_ids) std::memcpy(out_ids, h_argmax_pinned_, static_cast<std::size_t>(rows) * sizeof(int32_t));
    if (out_vals) std::memcpy(out_vals, h_argmax_val_pinned_, static_cast<std::size_t>(rows) * sizeof(float));
    return Status::ok();
}

Status CudaDevice::read_argmax_results(Stream&, int32_t* dst, uint32_t rows) {
    if (rows == 0u || rows > 16u || !h_argmax_pinned_) {
        return Status::invalid_argument("cuda read_argmax_results invalid");
    }
    Status st = stream_->synchronize();
    if (!st) return st;
    std::memcpy(dst, h_argmax_pinned_, static_cast<std::size_t>(rows) * sizeof(int32_t));
    return Status::ok();
}

StatusOr<std::vector<int32_t>> CudaDevice::op_argmax_rows(Stream& s, const Buffer& x,
                                              uint32_t rows, uint32_t cols) {
    if (rows == 0u || rows > 16u || cols == 0u || !d_argmax_val_ || !d_argmax_idx_ ||
        !d_argmax_out_ || !h_argmax_pinned_) {
        return Status::unimplemented("cuda op_argmax_rows unavailable");
    }
    Status st = op_argmax_batch_launch(s, x, rows, cols);
    if (!st) return st;
    std::vector<int32_t> out(rows);
    st = read_argmax_results(s, out.data(), rows);
    if (!st) return st;
    return out;
}

Status CudaDevice::op_logit_filter_batch_launch(Stream&, const Buffer& x, uint32_t rows, uint32_t cols,
                                    float inv_temp, float keep_delta, float tail_delta,
                                    float softcap) {
    if (rows == 0u || rows > 16u || cols == 0u || !d_argmax_val_ || !d_lf_rows_) {
        return Status::unimplemented("cuda op_logit_filter_batch unavailable");
    }
    cudaSetDevice(dev_id_);
    const uint32_t blocks = std::min<uint32_t>(64u, (cols + 255u) / 256u);
    dim3 grd(blocks, rows);
    k_logit_filter_stage1<<<grd, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(x.native_handle()), d_argmax_val_, d_lf_rows_, cols, softcap);
    Status st = check_launch();
    if (!st) return st;
    k_logit_filter_stage2<<<grd, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(x.native_handle()), d_argmax_val_, d_lf_rows_,
        cols, blocks, inv_temp, keep_delta, tail_delta, softcap);
    return check_launch();
}

Status CudaDevice::op_logit_filter_batch_read(Stream&, uint32_t rows, LogitFilterRow* out_rows) {
    if (rows == 0u || rows > 16u || !d_lf_rows_ || !h_lf_rows_pinned_ || !out_rows) {
        return Status::invalid_argument("cuda op_logit_filter_batch_read invalid rows");
    }
    cudaSetDevice(dev_id_);
    const std::size_t bytes = static_cast<std::size_t>(rows) * sizeof(LogitFilterRow);
    cudaError_t e = cudaMemcpyAsync(h_lf_rows_pinned_, d_lf_rows_, bytes,
                                    cudaMemcpyDeviceToHost, stream_->handle());
    if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
    Status st = stream_->synchronize();
    if (!st) return st;
    std::memcpy(out_rows, h_lf_rows_pinned_, bytes);
    return Status::ok();
}

StatusOr<int32_t> CudaDevice::op_argmax(Stream& s, const Buffer& x, uint32_t count) {
    return op_argmax_offset(s, x, 0u, count);
}

StatusOr<int32_t> CudaDevice::op_argmax_offset(Stream&, const Buffer& x,
                                   std::size_t elem_offset, uint32_t count) {
    if (count == 0 || !d_argmax_val_ || !d_argmax_idx_ || !d_argmax_out_ || !h_argmax_pinned_) {
        return Status::unimplemented("cuda op_argmax unavailable");
    }
    cudaSetDevice(dev_id_);
    const uint32_t blocks = std::min<uint32_t>(128u, (count + 255u) / 256u);
    k_argmax_stage1<<<blocks, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(x.native_handle()) + elem_offset, d_argmax_val_, d_argmax_idx_, count);
    Status st = check_launch();
    if (!st) return st;
    k_argmax_stage2<<<1u, 128u, 0, stream_->handle()>>>(d_argmax_val_, d_argmax_idx_, d_argmax_out_, blocks);
    st = check_launch();
    if (!st) return st;
    cudaError_t e = cudaMemcpyAsync(h_argmax_pinned_, d_argmax_out_, sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream_->handle());
    if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
    st = stream_->synchronize();
    if (!st) return st;
    return *h_argmax_pinned_;
}

Status CudaDevice::launch_f32_gemm(const Buffer& a, const Buffer& b, Buffer& c, const GemmParams& p) {
    if (p.trans_b && p.N == 1u && p.M >= 2u && (p.K & 3u) == 0u && p.ldc == 0u && p.c_col_offset == 0u) {
        si::gpu::k_gemv_f32_n1_batched<8u><<<p.M, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(a.native_handle()),
            static_cast<const float*>(b.native_handle()),
            static_cast<float*>(c.native_handle()),
            p.M, p.K, p.alpha, p.beta);
        return check_launch();
    }
    if (cublas_ && p.trans_b && p.M >= 16u && !capturing_graph_) {
        const float alpha_v = p.alpha;
        const float beta_v  = p.beta;
        const int ldc_val = static_cast<int>((p.ldc > 0u) ? p.ldc : p.N);
        void* c_dst = static_cast<float*>(c.native_handle()) + p.c_col_offset;
        const cublasStatus_t cb = cublasGemmEx(
            cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(p.N), static_cast<int>(p.M), static_cast<int>(p.K),
            &alpha_v,
            b.native_handle(), CUDA_R_32F, static_cast<int>(p.K),
            a.native_handle(), CUDA_R_32F, static_cast<int>(p.K),
            &beta_v,
            c_dst, CUDA_R_32F, ldc_val,
            has_int8_mma_ ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F,
            has_cublas_fp16_tc_ ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT);
        if (cb == CUBLAS_STATUS_SUCCESS) return Status::ok();
    }
    if ((p.ldc != 0u && p.ldc != p.N) || p.c_col_offset != 0u) {
        return Status::unimplemented("cuda op_gemm strided output unsupported on F32 fallback kernel");
    }
    if (p.trans_b && p.M == 1u && p.N <= 512u && (p.K & 3u) == 0u) {
        si::gpu::si_launch_pdl(has_pdl_, dim3(p.N), dim3(256u), stream_->handle(),
            k_gemv_f32_tb_1row<8u>,
            static_cast<const float*>(a.native_handle()),
            static_cast<const float*>(b.native_handle()),
            static_cast<float*>(c.native_handle()),
            p.N, p.K, p.alpha, p.beta);
        return check_launch();
    }
    if (p.trans_b && p.M >= 2u && p.M <= 12u && (p.K & 3u) == 0u) {
        const uint32_t gx = p.N;
        auto launch_f32_mb = [&]<uint32_t MB>() {
            k_gemv_f32_tb_mb<MB, 8u><<<gx, 256u, 0, stream_->handle()>>>(
                static_cast<const float*>(a.native_handle()),
                static_cast<const float*>(b.native_handle()),
                static_cast<float*>(c.native_handle()),
                p.N, p.K, p.alpha, p.beta);
        };
        dispatch_const_range<2u, 12u>(p.M, launch_f32_mb);
        return check_launch();
    }
    if (p.trans_b && p.M >= 8u && (p.K & 31u) == 0u) {
        const uint32_t gx = (p.N + 31u) / 32u;
        const uint32_t gy = (p.M + 31u) / 32u;
        uint32_t sk = 1u;
        const uint32_t half_sms = std::max<uint32_t>(16u, num_sms_ >> 1u);
        const uint32_t sk_tgt   = std::max<uint32_t>(32u, (num_sms_ * 3u) >> 2u);
        if (p.beta == 0.0f && (gx * gy) < half_sms && p.K >= 1024u) {
            const uint32_t max_sk = std::min<uint32_t>(8u, p.K >> 8);
            sk = std::min<uint32_t>(max_sk, (sk_tgt + gx * gy - 1u) / (gx * gy));
            if (sk > 1u) {
                cudaMemsetAsync(c.native_handle(), 0,
                                static_cast<std::size_t>(p.M) * p.N * sizeof(float),
                                stream_->handle());
            }
        }
        dim3 grd(gx, gy, sk);
        k_gemm_f32_tb_tiled<<<grd, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(a.native_handle()),
            static_cast<const float*>(b.native_handle()),
            static_cast<float*>(c.native_handle()),
            p.M, p.N, p.K, p.alpha, p.beta);
        return check_launch();
    }
    if (p.trans_b && p.M < 16u && (p.K & 3u) == 0u) {
        dim3 grd((p.N + 3u) / 4u, p.M);
        k_gemv_f32_tb<<<grd, 128u, 0, stream_->handle()>>>(
            static_cast<const float*>(a.native_handle()),
            static_cast<const float*>(b.native_handle()),
            static_cast<float*>(c.native_handle()),
            p.M, p.N, p.K, p.alpha, p.beta);
        return check_launch();
    }
    dim3 blk(16, 16);
    dim3 grd((p.N + 15u) / 16u, (p.M + 15u) / 16u);
    k_gemm_f32<<<grd, blk, 0, stream_->handle()>>>(
        static_cast<const float*>(a.native_handle()),
        static_cast<const float*>(b.native_handle()),
        static_cast<float*>(c.native_handle()),
        p.M, p.N, p.K, p.trans_b ? 1u : 0u, p.alpha, p.beta);
    return check_launch();
}

Status CudaDevice::launch_argmax_stage2(uint32_t k_cands) {
    k_argmax_stage2<<<1u, 128u, 0, stream_->handle()>>>(d_argmax_val_, d_argmax_idx_, d_argmax_out_, k_cands);
    return check_launch();
}

namespace {

class CudaBackend final : public Backend {
public:
    std::string name() const override { return "cuda"; }
    std::string version() const override { return SI_VERSION_STRING; }

    Status initialize() override {
        int count = 0;
        cudaError_t e = cudaGetDeviceCount(&count);
        if (e != cudaSuccess || count <= 0) {
            return Status::not_found("No CUDA devices found");
        }
        for (int i = 0; i < count; ++i) {
            auto dev = std::make_unique<CudaDevice>(i);
            if (dev->init()) {
                devices_.push_back(std::move(dev));
            }
        }
        if (devices_.empty()) return Status::not_found("No usable CUDA devices");
        return Status::ok();
    }

    std::vector<Device*> devices() override {
        std::vector<Device*> out;
        out.reserve(devices_.size());
        for (auto& d : devices_) out.push_back(d.get());
        return out;
    }

private:
    std::vector<std::unique_ptr<CudaDevice>> devices_;
};

} // namespace

} // namespace si::cuda

extern "C" {

si::Backend* si_create_backend(uint32_t* out_abi_version) {
    if (out_abi_version) *out_abi_version = SI_HAL_ABI_VERSION;
    return new si::cuda::CudaBackend();
}

void si_destroy_backend(si::Backend* backend) {
    delete backend;
}

} // extern "C"
