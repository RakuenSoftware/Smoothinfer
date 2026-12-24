#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "smoothinfer/hal.h"
#include "../common/attn_gpu_kernels.h"
#include "../common/ggml_gpu_kernels.h"

namespace si::cuda {

namespace {

std::string cuda_err_str(cudaError_t e) {
    return std::string(cudaGetErrorName(e)) + ": " + cudaGetErrorString(e);
}

// ============================================================================
// Native CUDA Kernels (sm_75 .. sm_120 Blackwell)
// ============================================================================

__global__ void k_add(const float* a, const float* b, float* y, uint32_t count) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) y[i] = a[i] + b[i];
}

__global__ void k_silu_mul(const float* gate, const float* up, float* y, uint32_t count, uint32_t use_gelu) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const float g = gate[i];
        float act;
        if (use_gelu) {
            const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
            act = 0.5f * g * (1.0f + tanhf(inner));
        } else {
            act = g / (1.0f + expf(-g));
        }
        y[i] = act * up[i];
    }
}

__global__ void k_scale_add(const float* x, float* y, uint32_t count, float scale) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) y[i] += scale * x[i];
}

__global__ void k_bias_add(const float* bias, float* y, uint32_t total, uint32_t cols) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] += bias[i % cols];
}

__global__ void k_rmsnorm(const float* x, const float* w, float* y,
                          uint32_t rows, uint32_t cols, float eps, uint32_t add_one) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float s_warp[8];
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t base = row * cols;

    float partial = 0.0f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        const float v = x[base + c];
        partial = fmaf(v, v, partial);
    }
    partial += __shfl_down_sync(0xFFFFFFFFu, partial, 16);
    partial += __shfl_down_sync(0xFFFFFFFFu, partial, 8);
    partial += __shfl_down_sync(0xFFFFFFFFu, partial, 4);
    partial += __shfl_down_sync(0xFFFFFFFFu, partial, 2);
    partial += __shfl_down_sync(0xFFFFFFFFu, partial, 1);
    if (lane == 0u) s_warp[warp] = partial;
    __syncthreads();
    float tot = (tid < 8u) ? s_warp[tid] : 0.0f;
    if (warp == 0u) {
        tot += __shfl_down_sync(0xFFFFFFFFu, tot, 4);
        tot += __shfl_down_sync(0xFFFFFFFFu, tot, 2);
        tot += __shfl_down_sync(0xFFFFFFFFu, tot, 1);
        if (lane == 0u) s_warp[0] = rsqrtf(tot / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        const float weight = add_one ? (1.0f + w[c]) : w[c];
        y[base + c] = x[base + c] * inv_rms * weight;
    }
}

__global__ void k_softmax(const float* x, float* y, uint32_t rows, uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float s_buf[256];
    const uint32_t tid = threadIdx.x;
    const uint32_t base = row * cols;

    float lmax = -3.402823466e+38f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        lmax = fmaxf(lmax, x[base + c]);
    }
    s_buf[tid] = lmax;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) s_buf[tid] = fmaxf(s_buf[tid], s_buf[tid + s]);
        __syncthreads();
    }
    const float rmax = s_buf[0];
    __syncthreads();

    float lsum = 0.0f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        lsum += expf(x[base + c] - rmax);
    }
    s_buf[tid] = lsum;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) s_buf[tid] += s_buf[tid + s];
        __syncthreads();
    }
    const float inv_sum = 1.0f / s_buf[0];
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        y[base + c] = expf(x[base + c] - rmax) * inv_sum;
    }
}

__global__ void k_rope(const float* x, float* y, uint32_t tokens, uint32_t n_heads,
                       uint32_t head_dim, uint32_t pos_offset, float theta, uint32_t neox) {
    const uint32_t half = head_dim >> 1;
    const uint32_t total = tokens * n_heads * half;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const uint32_t pair = idx % half;
    const uint32_t head_lin = idx / half;
    const uint32_t tok = head_lin / n_heads;
    const float pos = static_cast<float>(pos_offset + tok);
    const float freq = powf(theta, -2.0f * static_cast<float>(pair) / static_cast<float>(head_dim));
    float sn, cs;
    sincosf(pos * freq, &sn, &cs);

    const uint32_t base = head_lin * head_dim;
    if (neox) {
        const float x0 = x[base + pair];
        const float x1 = x[base + pair + half];
        y[base + pair] = x0 * cs - x1 * sn;
        y[base + pair + half] = x0 * sn + x1 * cs;
    } else {
        const float x0 = x[base + 2 * pair];
        const float x1 = x[base + 2 * pair + 1];
        y[base + 2 * pair] = x0 * cs - x1 * sn;
        y[base + 2 * pair + 1] = x0 * sn + x1 * cs;
    }
}

__global__ void k_gemm_f32(const float* A, const float* B, float* C,
                           uint32_t M, uint32_t N, uint32_t K,
                           uint32_t trans_b, float alpha, float beta) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];

    const uint32_t row = blockIdx.y * 16u + threadIdx.y;
    const uint32_t col = blockIdx.x * 16u + threadIdx.x;
    float acc = 0.0f;

    const uint32_t tiles = (K + 15u) / 16u;
    for (uint32_t t = 0; t < tiles; ++t) {
        const uint32_t ka = t * 16u + threadIdx.x;
        As[threadIdx.y][threadIdx.x] = (row < M && ka < K) ? A[row * K + ka] : 0.0f;

        const uint32_t kb = t * 16u + threadIdx.y;
        if (col < N && kb < K) {
            Bs[threadIdx.y][threadIdx.x] = trans_b ? B[col * K + kb] : B[kb * N + col];
        } else {
            Bs[threadIdx.y][threadIdx.x] = 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t k = 0; k < 16u; ++k) {
            acc = fmaf(As[threadIdx.y][k], Bs[k][threadIdx.x], acc);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        const uint32_t out_idx = row * N + col;
        float val = alpha * acc;
        if (beta != 0.0f) val += beta * C[out_idx];
        C[out_idx] = val;
    }
}

// ============================================================================
// HAL Device / Buffer / Stream implementation
// ============================================================================

class CudaDevice;

class CudaBuffer final : public Buffer {
public:
    CudaBuffer(CudaDevice& dev, int dev_id, void* ptr, std::size_t size, MemDomain dom,
               bool host_visible, bool async_alloc = false, cudaStream_t free_stream = nullptr)
        : dev_(dev), dev_id_(dev_id), ptr_(ptr), size_(size), domain_(dom),
          host_visible_(host_visible), async_alloc_(async_alloc), free_stream_(free_stream) {}

    ~CudaBuffer() override {
        if (!ptr_) return;
        cudaSetDevice(dev_id_);
        if (domain_ == MemDomain::HostPinned) {
            cudaFreeHost(ptr_);
        } else if (async_alloc_) {
            (void)cudaFreeAsync(ptr_, free_stream_);
        } else {
            cudaFree(ptr_);
        }
    }

    Device& device() const noexcept override;
    std::size_t size_bytes() const noexcept override { return size_; }
    MemDomain domain() const noexcept override { return domain_; }
    void* host_ptr() const noexcept override { return host_visible_ ? ptr_ : nullptr; }
    void* native_handle() const noexcept override { return ptr_; }
    int cuda_dev_id() const noexcept { return dev_id_; }

private:
    CudaDevice& dev_;
    int dev_id_ = 0;
    void* ptr_ = nullptr;
    std::size_t size_ = 0;
    MemDomain domain_ = MemDomain::DeviceLocal;
    bool host_visible_ = false;
    bool async_alloc_ = false;
    cudaStream_t free_stream_ = nullptr;
};

class CudaStream final : public Stream {
public:
    CudaStream(CudaDevice& dev, int dev_id, cudaStream_t stream)
        : dev_(dev), dev_id_(dev_id), stream_(stream) {}
    ~CudaStream() override {
        if (stream_) {
            cudaSetDevice(dev_id_);
            cudaStreamDestroy(stream_);
        }
    }
    Device& device() const noexcept override;
    cudaStream_t handle() const noexcept { return stream_; }
    Status synchronize() override {
        cudaSetDevice(dev_id_);
        cudaError_t e = cudaStreamSynchronize(stream_);
        return e == cudaSuccess ? Status::ok() : Status::device_error(cuda_err_str(e));
    }

private:
    CudaDevice& dev_;
    int dev_id_ = 0;
    cudaStream_t stream_ = nullptr;
};

class CudaDevice final : public Device {
public:
    explicit CudaDevice(int dev_id) : dev_id_(dev_id) {}

    Status init() {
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
                                 QuantBit::FP8_E4M3 | QuantBit::MXFP4 | QuantBit::AllGgml;
        has_tensor_cores_ = (prop.major > 7) || (prop.major == 7 && prop.minor >= 5);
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
        (void)cudaMallocHost(&pinned_h2d_, kPinnedH2DBytes);
        (void)cudaMallocHost(&pinned_d2h_, kPinnedD2HBytes);

        char extra[256];
        std::snprintf(extra, sizeof(extra), "cc=%d.%d sms=%d mem_bus=%dbit tc_wmma=%d",
                      prop.major, prop.minor, prop.multiProcessorCount, prop.memoryBusWidth,
                      has_tensor_cores_ ? 1 : 0);
        info_.extra_info = extra;
        return Status::ok();
    }

    ~CudaDevice() override {
        cudaSetDevice(dev_id_);
        q8_act_.reset();
        splitk_po_.reset();
        splitk_ml_.reset();
        if (stream_) (void)stream_->synchronize();
        if (pinned_h2d_) cudaFreeHost(pinned_h2d_);
        if (pinned_d2h_) cudaFreeHost(pinned_d2h_);
    }

    const DeviceInfo& info() const noexcept override { return info_; }
    DeviceInfo& mutable_info() noexcept override { return info_; }

    StatusOr<BufferPtr> allocate(std::size_t bytes, MemDomain domain) override {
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
        return BufferPtr(std::make_shared<CudaBuffer>(*this, dev_id_, ptr, bytes, domain, host_vis,
                                                      async_alloc, stream_->handle()));
    }

    Status copy_to_device(Buffer& dst, std::size_t dst_offset,
                          const void* src, std::size_t bytes) override {
        if (dst_offset + bytes > dst.size_bytes()) return Status::invalid_argument("cuda copy_to_device OOB");
        if (bytes == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        auto* dst_ptr = static_cast<uint8_t*>(dst.native_handle()) + dst_offset;
        if (pinned_h2d_ && bytes <= kPinnedH2DBytes) {
            std::memcpy(pinned_h2d_, src, bytes);
            cudaError_t e = cudaMemcpyAsync(dst_ptr, pinned_h2d_, bytes, cudaMemcpyHostToDevice, stream_->handle());
            if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
            return stream_->synchronize();
        }
        cudaError_t e = cudaMemcpyAsync(dst_ptr, src, bytes, cudaMemcpyHostToDevice, stream_->handle());
        if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
        return stream_->synchronize();
    }

    Status copy_from_device(void* dst, const Buffer& src, std::size_t src_offset,
                            std::size_t bytes) override {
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

    bool can_access_peer(const Device& other) const noexcept override {
        if (other.info().backend_name != "cuda") return false;
        const auto* peer = dynamic_cast<const CudaDevice*>(&other);
        if (!peer || peer->dev_id_ == dev_id_) return false;
        int can = 0;
        return cudaDeviceCanAccessPeer(&can, dev_id_, peer->dev_id_) == cudaSuccess && can != 0;
    }

    Status copy_from_peer(Buffer& dst, std::size_t dst_offset,
                          const Buffer& src, std::size_t src_offset,
                          std::size_t bytes) override {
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

    Status copy_buffer(Stream&, const Buffer& src, std::size_t src_offset,
                       Buffer& dst, std::size_t dst_offset, std::size_t bytes) override {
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

    Stream& default_stream() noexcept override { return *stream_; }
    Status synchronize() override { return stream_->synchronize(); }

    Status check_launch() {
        cudaError_t e = cudaGetLastError();
        return e == cudaSuccess ? Status::ok() : Status::device_error(cuda_err_str(e));
    }

    Status op_add(Stream&, const Buffer& a, const Buffer& b, Buffer& y, const AddParams& p) override {
        if (p.count == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        k_add<<<(p.count + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(a.native_handle()),
            static_cast<const float*>(b.native_handle()),
            static_cast<float*>(y.native_handle()), p.count);
        return check_launch();
    }

    Status op_silu_mul(Stream&, const Buffer& gate, const Buffer& up, Buffer& y, const SiluMulParams& p) override {
        if (p.count == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        k_silu_mul<<<(p.count + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(gate.native_handle()),
            static_cast<const float*>(up.native_handle()),
            static_cast<float*>(y.native_handle()), p.count, p.gelu ? 1u : 0u);
        return check_launch();
    }

    Status op_scale_add(Stream&, const Buffer& x, Buffer& y, const ScaleAddParams& p) override {
        if (p.count == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        k_scale_add<<<(p.count + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()),
            static_cast<float*>(y.native_handle()), p.count, p.scale);
        return check_launch();
    }

    Status op_bias_add(Stream&, const Buffer& bias, Buffer& y, const BiasAddParams& p) override {
        const uint32_t total = p.rows * p.cols;
        if (total == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        k_bias_add<<<(total + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(bias.native_handle()),
            static_cast<float*>(y.native_handle()), total, p.cols);
        return check_launch();
    }

    Status op_rmsnorm(Stream&, const Buffer& x, const Buffer& w, Buffer& y, const RmsNormParams& p) override {
        if (p.rows == 0 || p.cols == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        k_rmsnorm<<<p.rows, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()),
            static_cast<const float*>(w.native_handle()),
            static_cast<float*>(y.native_handle()), p.rows, p.cols, p.eps, p.add_one ? 1u : 0u);
        return check_launch();
    }

    Status op_softmax(Stream&, const Buffer& x, Buffer& y, const SoftmaxParams& p) override {
        if (p.rows == 0 || p.cols == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        k_softmax<<<p.rows, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()),
            static_cast<float*>(y.native_handle()), p.rows, p.cols);
        return check_launch();
    }

    Status op_rope(Stream&, const Buffer& x, Buffer& y, const RopeParams& p) override {
        const uint32_t total = p.tokens * p.n_heads * (p.head_dim >> 1);
        if (total == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        k_rope<<<(total + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()),
            static_cast<float*>(y.native_handle()),
            p.tokens, p.n_heads, p.head_dim, p.pos_offset, p.theta, p.neox_style ? 1u : 0u);
        return check_launch();
    }

    Status op_gemm(Stream&, const Buffer& a, const Buffer& b, Buffer& c, const GemmParams& p) override {
        if (p.M == 0 || p.N == 0 || p.K == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        if (p.b_dtype == DType::F32) {
            dim3 blk(16, 16);
            dim3 grd((p.N + 15u) / 16u, (p.M + 15u) / 16u);
            k_gemm_f32<<<grd, blk, 0, stream_->handle()>>>(
                static_cast<const float*>(a.native_handle()),
                static_cast<const float*>(b.native_handle()),
                static_cast<float*>(c.native_handle()),
                p.M, p.N, p.K, p.trans_b ? 1u : 0u, p.alpha, p.beta);
            return check_launch();
        }
        const auto mma = has_tensor_cores_ ? si::gpu::GpuMmaKind::CudaWmma : si::gpu::GpuMmaKind::None;
        RadGgmlQ8_1* q8_ptr = nullptr;
        if (p.M < 16u && (p.K & 31u) == 0u) {
            const std::size_t q8_bytes = static_cast<std::size_t>(p.M) * (p.K >> 5) * sizeof(RadGgmlQ8_1);
            if (!q8_act_ || q8_act_->size_bytes() < q8_bytes) {
                auto qb = allocate(q8_bytes, MemDomain::DeviceLocal);
                if (qb) q8_act_ = std::move(*qb);
            }
            if (q8_act_) q8_ptr = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
        }
        if (!si::gpu::launch_ggml_gemm(p.b_dtype, stream_->handle(), mma,
                                       static_cast<const float*>(a.native_handle()),
                                       static_cast<const uint8_t*>(b.native_handle()),
                                       static_cast<float*>(c.native_handle()),
                                       p.M, p.N, p.K, p.alpha, p.beta, q8_ptr)) {
            return Status::unimplemented(std::string("cuda op_gemm unsupported b_dtype: ") + dtype_name(p.b_dtype));
        }
        return check_launch();
    }

    Status op_embedding(Stream&, const Buffer& table, const Buffer& token_ids,
                        Buffer& out, const EmbeddingParams& p) override {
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

    Status op_qk_norm_rope(Stream&, Buffer& q, Buffer& k,
                           const Buffer* q_norm_w, const Buffer* k_norm_w,
                           const QkNormRopeParams& p) override {
        if (p.tokens == 0 || p.head_dim == 0 || (p.n_q_heads + p.n_kv_heads) == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        const uint32_t flags = (p.neox_style ? 1u : 0u) | (p.add_one ? 2u : 0u) |
                               (q_norm_w ? 4u : 0u) | (k_norm_w ? 8u : 0u);
        dim3 grd(p.tokens, p.n_q_heads + p.n_kv_heads);
        si::gpu::k_qk_norm_rope<<<grd, 64u, 0, stream_->handle()>>>(
            static_cast<float*>(q.native_handle()),
            static_cast<float*>(k.native_handle()),
            q_norm_w ? static_cast<const float*>(q_norm_w->native_handle()) : nullptr,
            k_norm_w ? static_cast<const float*>(k_norm_w->native_handle()) : nullptr,
            p.tokens, p.n_q_heads, p.n_kv_heads, p.head_dim, p.pos_offset, p.theta, p.eps, flags);
        return check_launch();
    }

    Status op_kv_store(Stream&, const Buffer& k_src, const Buffer& v_src,
                       Buffer& k_dst, Buffer& v_dst, const KvStoreParams& p) override {
        if (p.seq_q == 0 || p.n_kv_heads == 0 || p.head_dim == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        dim3 grd(p.seq_q * p.n_kv_heads, 2u);
        si::gpu::k_kv_store<<<grd, 64u, 0, stream_->handle()>>>(
            static_cast<const float*>(k_src.native_handle()),
            static_cast<const float*>(v_src.native_handle()),
            static_cast<uint32_t*>(k_dst.native_handle()),
            static_cast<uint32_t*>(v_dst.native_handle()),
            p.seq_q, p.n_kv_heads, p.head_dim, p.dst_pos_offset, static_cast<uint32_t>(p.kv_dtype));
        return check_launch();
    }

    Status op_attention(Stream&, const Buffer& q, const Buffer& k, const Buffer& v,
                        Buffer& out, const AttentionParams& p) override {
        if (p.seq_q == 0 || p.seq_kv == 0 || p.n_heads == 0 || p.n_kv_heads == 0 || p.head_dim == 0) {
            return Status::ok();
        }
        const float scale = (p.scale > 0.0f) ? p.scale : (1.0f / std::sqrt(static_cast<float>(p.head_dim)));
        const uint32_t kv_dt = static_cast<uint32_t>(p.kv_dtype);
        cudaSetDevice(dev_id_);

        if (p.seq_q == 1) {
            const uint32_t max_kv = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + 1u) : p.seq_kv;
            const uint32_t min_kv = (p.sliding_window > 0u && max_kv > p.sliding_window)
                                        ? (max_kv - p.sliding_window) : 0u;
            const uint32_t span = (max_kv > min_kv) ? (max_kv - min_kv) : 0u;
            if (span >= 64u) {
                const uint32_t num_splits = std::min<uint32_t>(16u, (span + 31u) / 32u);
                const std::size_t po_bytes = static_cast<std::size_t>(p.n_heads) * num_splits * p.head_dim * sizeof(float);
                const std::size_t ml_bytes = static_cast<std::size_t>(p.n_heads) * num_splits * 2u * sizeof(float);
                if (!splitk_po_ || splitk_po_->size_bytes() < po_bytes) {
                    auto bo = allocate(po_bytes, MemDomain::DeviceLocal);
                    if (!bo) return bo.status();
                    splitk_po_ = std::move(*bo);
                }
                if (!splitk_ml_ || splitk_ml_->size_bytes() < ml_bytes) {
                    auto bm = allocate(ml_bytes, MemDomain::DeviceLocal);
                    if (!bm) return bm.status();
                    splitk_ml_ = std::move(*bm);
                }
                dim3 grd(p.n_heads, num_splits);
                si::gpu::k_attention_splitk<<<grd, 64u, 0, stream_->handle()>>>(
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(splitk_po_->native_handle()),
                    static_cast<float*>(splitk_ml_->native_handle()),
                    min_kv, max_kv, p.n_heads, p.n_kv_heads, p.head_dim, num_splits,
                    scale, p.logit_softcap, kv_dt);
                Status st = check_launch();
                if (!st) return st;
                si::gpu::k_attention_reduce<<<p.n_heads, 64u, 0, stream_->handle()>>>(
                    static_cast<const float*>(splitk_po_->native_handle()),
                    static_cast<const float*>(splitk_ml_->native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.n_heads, p.head_dim, num_splits, kv_dt);
                return check_launch();
            }
        }

        if (p.seq_q >= 8u && p.head_dim <= 256u) {
            dim3 grd((p.seq_q + 3u) / 4u, p.n_heads);
            dim3 blk(32u, 4u);
            si::gpu::k_attention_prefill<<<grd, blk, 0, stream_->handle()>>>(
                static_cast<const float*>(q.native_handle()),
                static_cast<const uint32_t*>(k.native_handle()),
                static_cast<const uint32_t*>(v.native_handle()),
                static_cast<float*>(out.native_handle()),
                p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads, p.head_dim,
                p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
            return check_launch();
        }

        si::gpu::k_attention_quant<<<p.seq_q * p.n_heads, 64u, 0, stream_->handle()>>>(
            static_cast<const float*>(q.native_handle()),
            static_cast<const uint32_t*>(k.native_handle()),
            static_cast<const uint32_t*>(v.native_handle()),
            static_cast<float*>(out.native_handle()),
            p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads, p.head_dim,
            p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
        return check_launch();
    }

private:
    static constexpr std::size_t kPinnedH2DBytes = 64u * 1024u;
    static constexpr std::size_t kPinnedD2HBytes = 1024u * 1024u;
    int dev_id_ = 0;
    bool has_tensor_cores_ = false;
    bool use_mem_pool_ = false;
    void* pinned_h2d_ = nullptr;
    void* pinned_d2h_ = nullptr;
    DeviceInfo info_{};
    std::unique_ptr<CudaStream> stream_;
    BufferPtr q8_act_;
    BufferPtr splitk_po_;
    BufferPtr splitk_ml_;
};

Device& CudaBuffer::device() const noexcept { return dev_; }
Device& CudaStream::device() const noexcept { return dev_; }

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
