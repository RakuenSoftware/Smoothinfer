#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "smoothinfer/hal.h"
#include "../common/attn_gpu_kernels.h"
#include "../common/ggml_gpu_kernels.h"
#include "../common/qwen4_gpu_kernels.h"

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
                       uint32_t head_dim, uint32_t pos_offset, float theta, uint32_t neox,
                       uint32_t rope_dim) {
    const uint32_t rot = (rope_dim > 0u && rope_dim <= head_dim) ? rope_dim : head_dim;
    const uint32_t half = rot >> 1u;
    const uint32_t total = tokens * n_heads * (head_dim >> 1u);
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const uint32_t full_half = head_dim >> 1u;
    const uint32_t pair = idx % full_half;
    const uint32_t head_lin = idx / full_half;
    const uint32_t base = head_lin * head_dim;

    if (pair >= half) {
        const uint32_t d0 = rot + (pair - half) * 2u;
        if (d0 < head_dim) y[base + d0] = x[base + d0];
        if (d0 + 1u < head_dim) y[base + d0 + 1u] = x[base + d0 + 1u];
        return;
    }

    const uint32_t tok = head_lin / n_heads;
    const float pos = static_cast<float>(pos_offset + tok);
    const float freq = powf(theta, -2.0f * static_cast<float>(pair) / static_cast<float>(rot));
    float sn, cs;
    sincosf(pos * freq, &sn, &cs);

    if (neox) {
        const float x0 = x[base + pair];
        const float x1 = x[base + pair + half];
        y[base + pair] = x0 * cs - x1 * sn;
        y[base + pair + half] = x0 * sn + x1 * cs;
    } else {
        const float x0 = x[base + 2u * pair];
        const float x1 = x[base + 2u * pair + 1u];
        y[base + 2u * pair] = x0 * cs - x1 * sn;
        y[base + 2u * pair + 1u] = x0 * sn + x1 * cs;
    }
}

// 2-stage on-device F32 argmax (deterministic: lower index wins ties).
__global__ void __launch_bounds__(256)
k_argmax_stage1(const float* __restrict__ X, float* __restrict__ OutVal, int32_t* __restrict__ OutIdx,
                uint32_t count) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t stride = gridDim.x * 256u;

    float bv = -3.402823466e+38f;
    int32_t bi = 0;
    bool has = false;
    for (uint32_t i = blockIdx.x * 256u + tid; i < count; i += stride) {
        const float v = X[i];
        if (!has || v > bv || (v == bv && static_cast<int32_t>(i) < bi)) {
            bv = v; bi = static_cast<int32_t>(i); has = true;
        }
    }
    if (!has) bi = 0x7fffffff;

    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, sh);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, sh);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0u) { s_v[warp] = bv; s_i[warp] = bi; }
    __syncthreads();
    if (tid == 0u) {
        float gv = s_v[0]; int32_t gi = s_i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (s_v[w] > gv || (s_v[w] == gv && s_i[w] < gi)) { gv = s_v[w]; gi = s_i[w]; }
        }
        OutVal[blockIdx.x] = gv;
        OutIdx[blockIdx.x] = gi;
    }
}

__global__ void __launch_bounds__(128)
k_argmax_stage2(const float* __restrict__ InVal, const int32_t* __restrict__ InIdx,
                int32_t* __restrict__ OutIdx, uint32_t n) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    float bv = (tid < n) ? InVal[tid] : -3.402823466e+38f;
    int32_t bi = (tid < n) ? InIdx[tid] : 0x7fffffff;
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, sh);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, sh);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float s_v[4];
    __shared__ int32_t s_i[4];
    if (lane == 0u) { s_v[warp] = bv; s_i[warp] = bi; }
    __syncthreads();
    if (tid == 0u) {
        float gv = s_v[0]; int32_t gi = s_i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 4u; ++w) {
            if (s_v[w] > gv || (s_v[w] == gv && s_i[w] < gi)) { gv = s_v[w]; gi = s_i[w]; }
        }
        *OutIdx = gi;
    }
}

// 1-block-per-row F32 GEMV for small-N decode (moe_router 256x2048, ssm_beta_alpha 64x2048):
// 8 warps (256 threads) cooperate across K -> 2x faster F32 decode GEMV (0.327ms -> 0.165ms)!
__global__ void __launch_bounds__(256)
k_gemv_f32_tb_1row(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
                   uint32_t N, uint32_t K, float alpha, float beta) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col  = blockIdx.x;
    if (col >= N) return;

    const float4* a4 = reinterpret_cast<const float4*>(A);
    const float4* b4 = reinterpret_cast<const float4*>(B + static_cast<std::size_t>(col) * K);
    const uint32_t k4 = K >> 2u;
    float acc = 0.0f;
    for (uint32_t i = tid; i < k4; i += 256u) {
        const float4 va = a4[i];
        const float4 vb = b4[i];
        acc = fmaf(va.x, vb.x, fmaf(va.y, vb.y, fmaf(va.z, vb.z, fmaf(va.w, vb.w, acc))));
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    __shared__ float s_w[8];
    if (lane == 0u) s_w[warp] = acc;
    __syncthreads();
    if (tid == 0u) {
        const float sum = ((s_w[0] + s_w[1]) + (s_w[2] + s_w[3])) +
                          ((s_w[4] + s_w[5]) + (s_w[6] + s_w[7]));
        float val = alpha * sum;
        if (beta != 0.0f) val += beta * C[col];
        C[col] = val;
    }
}

// High-bandwidth warp-coalesced float4 F32 GEMV for decode / small-M (trans_b=true, K%4==0).
// Eliminates 93.75% thread waste of 16x16 tiled k_gemm_f32 on moe_router, ssm_beta_alpha, shexp_gate!
__global__ void __launch_bounds__(128)
k_gemv_f32_tb(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
              uint32_t M, uint32_t N, uint32_t K, float alpha, float beta) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col = blockIdx.x * 4u + warp;
    const uint32_t m = blockIdx.y;
    if (col >= N || m >= M) return;

    const float4* a4 = reinterpret_cast<const float4*>(A + static_cast<std::size_t>(m) * K);
    const float4* b4 = reinterpret_cast<const float4*>(B + static_cast<std::size_t>(col) * K);
    const uint32_t k4 = K >> 2u;
    float acc = 0.0f;
    for (uint32_t i = lane; i < k4; i += 32u) {
        const float4 va = a4[i];
        const float4 vb = b4[i];
        acc = fmaf(va.x, vb.x, fmaf(va.y, vb.y, fmaf(va.z, vb.z, fmaf(va.w, vb.w, acc))));
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0u) {
        const std::size_t oi = static_cast<std::size_t>(m) * N + col;
        float val = alpha * acc;
        if (beta != 0.0f) val += beta * C[oi];
        C[oi] = val;
    }
}

// Coalesced 32x32 FP32 GEMM (trans_b=true, K%32==0) with float4 loads + optional Split-K (gridDim.z)!
// Eliminates uncoalesced K-strided B reads in k_gemm_f32 for moe_router (256x2048) & gdn_in_ba (64x2048).
__global__ void __launch_bounds__(256)
k_gemm_f32_tb_tiled(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
                    uint32_t M, uint32_t N, uint32_t K, float alpha, float beta) {
    const uint32_t tid = threadIdx.x;
    const uint32_t ty  = tid >> 4u;    // 0..15 -> 2 M rows per thread (ty, ty+16)
    const uint32_t tx  = tid & 15u;    // 0..15 -> 2 N cols per thread (tx, tx+16)
    const uint32_t n0  = blockIdx.x * 32u;
    const uint32_t m0  = blockIdx.y * 32u;

    const uint32_t total_t = K >> 5u;  // 32-elem K tiles
    const uint32_t sk = gridDim.z;
    const uint32_t kz = blockIdx.z;
    const uint32_t t_beg = (total_t * kz) / sk;
    const uint32_t t_end = (total_t * (kz + 1u)) / sk;

    __shared__ float As[32][33];
    __shared__ float Bs[32][33];

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;

    const uint32_t load_r = tid >> 3u;       // 0..31 row
    const uint32_t load_c = (tid & 7u) << 2u; // 0..28 col (float4)

    for (uint32_t t = t_beg; t < t_end; ++t) {
        const uint32_t k0 = t << 5u;
        const uint32_t gm = m0 + load_r;
        if (gm < M) {
            const float4 va = *reinterpret_cast<const float4*>(A + static_cast<std::size_t>(gm) * K + k0 + load_c);
            As[load_r][load_c + 0u] = va.x;
            As[load_r][load_c + 1u] = va.y;
            As[load_r][load_c + 2u] = va.z;
            As[load_r][load_c + 3u] = va.w;
        } else {
            As[load_r][load_c + 0u] = 0.0f;
            As[load_r][load_c + 1u] = 0.0f;
            As[load_r][load_c + 2u] = 0.0f;
            As[load_r][load_c + 3u] = 0.0f;
        }

        const uint32_t gn = n0 + load_r;
        if (gn < N) {
            const float4 vb = *reinterpret_cast<const float4*>(B + static_cast<std::size_t>(gn) * K + k0 + load_c);
            Bs[load_r][load_c + 0u] = vb.x;
            Bs[load_r][load_c + 1u] = vb.y;
            Bs[load_r][load_c + 2u] = vb.z;
            Bs[load_r][load_c + 3u] = vb.w;
        } else {
            Bs[load_r][load_c + 0u] = 0.0f;
            Bs[load_r][load_c + 1u] = 0.0f;
            Bs[load_r][load_c + 2u] = 0.0f;
            Bs[load_r][load_c + 3u] = 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t k = 0u; k < 32u; ++k) {
            const float a0 = As[ty][k];
            const float a1 = As[ty + 16u][k];
            const float b0 = Bs[tx][k];
            const float b1 = Bs[tx + 16u][k];
            c00 = fmaf(a0, b0, c00);
            c01 = fmaf(a0, b1, c01);
            c10 = fmaf(a1, b0, c10);
            c11 = fmaf(a1, b1, c11);
        }
        __syncthreads();
    }

    auto store_c = [&](uint32_t r, uint32_t c, float acc) {
        const uint32_t gm = m0 + r;
        const uint32_t gn = n0 + c;
        if (gm < M && gn < N) {
            const std::size_t oi = static_cast<std::size_t>(gm) * N + gn;
            const float val = alpha * acc;
            if (sk > 1u) {
                atomicAdd(&C[oi], val);
            } else {
                C[oi] = (beta != 0.0f) ? (val + beta * C[oi]) : val;
            }
        }
    };
    store_c(ty,       tx,       c00);
    store_c(ty,       tx + 16u, c01);
    store_c(ty + 16u, tx,       c10);
    store_c(ty + 16u, tx + 16u, c11);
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
        has_int8_mma_ = (prop.major >= 8);
        has_fp4_tc_ = (prop.major >= 12);
        if (cublasCreate(&cublas_) == CUBLAS_STATUS_SUCCESS && cublas_) {
            (void)cublasSetStream(cublas_, stream_->handle());
            (void)cublasSetMathMode(cublas_, CUBLAS_TENSOR_OP_MATH);
        } else {
            cublas_ = nullptr;
        }
        if (has_fp4_tc_) {
            if (cublasLtCreate(&cublaslt_) != CUBLAS_STATUS_SUCCESS) {
                cublaslt_ = nullptr;
            }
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
        (void)cudaMalloc(&d_argmax_val_, 128u * sizeof(float));
        (void)cudaMalloc(&d_argmax_idx_, 128u * sizeof(int32_t));
        (void)cudaMalloc(&d_argmax_out_, sizeof(int32_t));
        (void)cudaMallocHost(&h_argmax_pinned_, sizeof(int32_t));

        char extra[256];
        std::snprintf(extra, sizeof(extra), "cc=%d.%d sms=%d mem_bus=%dbit tc_wmma=%d",
                      prop.major, prop.minor, prop.multiProcessorCount, prop.memoryBusWidth,
                      has_tensor_cores_ ? 1 : 0);
        info_.extra_info = extra;
        num_sms_ = static_cast<uint32_t>(prop.multiProcessorCount);
        const char* dis_coop = std::getenv("SI_DISABLE_COOP");
        has_coop_launch_ = (prop.cooperativeLaunch != 0) && !(dis_coop && dis_coop[0] == '1');
        if (has_coop_launch_ && num_sms_ > 0u) {
            gdn_coop_grd_ = si::gpu::coop_grid_size(reinterpret_cast<const void*>(si::gpu::k_gdn_m1_coop), 128u, num_sms_, 2u);
        }
        return Status::ok();
    }

    ~CudaDevice() override {
        cudaSetDevice(dev_id_);
        invalidate_decode_graph();
        for (auto& r : prof_recs_) {
            if (r.s) cudaEventDestroy(r.s);
            if (r.e) cudaEventDestroy(r.e);
        }
        prof_recs_.clear();
        q8_act_.reset();
        splitk_po_.reset();
        splitk_ml_.reset();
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
        nvfp4_a_.reset();
        nvfp4_a_sf_.reset();
        nvfp4_b_.reset();
        nvfp4_b_sf_.reset();
        nvfp4_c_pad_.reset();
        cublaslt_ws_.reset();
        nvfp4_algo_cache_.clear();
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
        if (pinned_d2h_) cudaFreeHost(pinned_d2h_);
        if (d_pos_) cudaFree(d_pos_);
        if (h_pos_pinned_) cudaFreeHost(h_pos_pinned_);
        if (d_argmax_val_) cudaFree(d_argmax_val_);
        if (d_argmax_idx_) cudaFree(d_argmax_idx_);
        if (d_argmax_out_) cudaFree(d_argmax_out_);
        if (h_argmax_pinned_) cudaFreeHost(h_argmax_pinned_);
    }

    const DeviceInfo& info() const noexcept override { return info_; }
    DeviceInfo& mutable_info() noexcept override { return info_; }
    uint64_t query_free_mem_bytes() const noexcept override {
        cudaSetDevice(dev_id_);
        std::size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            return static_cast<uint64_t>(free_b);
        }
        return info_.mem_avail_bytes;
    }

    StatusOr<BufferPtr> allocate(std::size_t bytes, MemDomain domain) override {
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

    Status copy_to_device_async(Stream&, Buffer& dst, std::size_t dst_offset,
                                const void* src, std::size_t bytes) override {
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

    Status fill_zero(Stream&, Buffer& dst, std::size_t offset, std::size_t bytes) override {
        if (bytes == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        cudaError_t e = cudaMemsetAsync(
            static_cast<uint8_t*>(dst.native_handle()) + offset,
            0, bytes, stream_->handle());
        return e == cudaSuccess ? Status::ok() : Status::device_error(cuda_err_str(e));
    }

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
            p.tokens, p.n_heads, p.head_dim, p.pos_offset, p.theta, p.neox_style ? 1u : 0u, p.rope_dim);
        return check_launch();
    }

    struct ProfRec { int tag; cudaEvent_t s; cudaEvent_t e; };
    struct ScopedEv {
        CudaDevice& d;
        uint32_t idx;
        bool active;
        ScopedEv(CudaDevice& dev, int tag, bool want) : d(dev), idx(0u), active(false) {
            if (!dev.prof_ops_ || !want || dev.capturing_graph_) return;
            if (dev.prof_recs_.empty()) {
                dev.prof_recs_.resize(kMaxProfRecs);
                for (auto& r : dev.prof_recs_) {
                    cudaEventCreate(&r.s);
                    cudaEventCreate(&r.e);
                }
            }
            if (dev.prof_count_ >= kMaxProfRecs) return;
            idx = dev.prof_count_++;
            dev.prof_recs_[idx].tag = tag;
            cudaEventRecord(dev.prof_recs_[idx].s, dev.stream_->handle());
            active = true;
        }
        ~ScopedEv() {
            if (active) cudaEventRecord(d.prof_recs_[idx].e, d.stream_->handle());
        }
    };

    void prof_flush() {
        if (!prof_ops_ || prof_count_ == 0u) return;
        cudaStreamSynchronize(stream_->handle());
        double ms[8]{};
        uint32_t cnt[8]{};
        for (uint32_t i = 0u; i < prof_count_; ++i) {
            float dt = 0.0f;
            cudaEventElapsedTime(&dt, prof_recs_[i].s, prof_recs_[i].e);
            const int t = prof_recs_[i].tag;
            if (t >= 0 && t < 8) { ms[t] += dt; cnt[t]++; }
        }
        prof_count_ = 0u;
        ++prof_tokens_;
        if (prof_tokens_ <= 4u || (prof_tokens_ % 16u) == 0u) {
            double tot = 0.0;
            for (int i = 0; i < 8; ++i) tot += ms[i];
            std::fprintf(stderr,
                "[cuda-ops tok=%u] sum=%.3fms (%.1f tok/s) | hc=%.3f(%u) q8=%.3f(%u) q5=%.3f(%u) f32=%.3f(%u) moe=%.3f(%u) lm=%.3f(%u) gdn=%.3f(%u) attn=%.3f(%u)\n",
                prof_tokens_, tot, tot > 0.0 ? 1000.0 / tot : 0.0,
                ms[0], cnt[0], ms[1], cnt[1], ms[2], cnt[2], ms[3], cnt[3],
                ms[4], cnt[4], ms[5], cnt[5], ms[6], cnt[6], ms[7], cnt[7]);
        }
    }

    Status op_gemm(Stream&, const Buffer& a, const Buffer& b, Buffer& c, const GemmParams& p) override {
        if (p.M == 0 || p.N == 0 || p.K == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        const int prof_tag = (p.N >= 100000u) ? 5
                           : (p.b_dtype == DType::F32) ? 3
                           : (p.b_dtype == DType::Q5_K) ? 2
                           : 1;
        struct FlushOnExit {
            CudaDevice* d;
            bool do_flush;
            ~FlushOnExit() { if (do_flush) d->prof_flush(); }
        } flush_guard{this, prof_ops_ && p.N >= 100000u && p.M == 1u && !capturing_graph_};
        ScopedEv ev_guard(*this, prof_tag, p.M == 1u);
        if (p.b_dtype == DType::F32) {
            if (cublas_ && p.trans_b && p.M >= 16u && !capturing_graph_) {
                const float alpha_v = p.alpha;
                const float beta_v  = p.beta;
                const cublasStatus_t cb = cublasGemmEx(
                    cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                    static_cast<int>(p.N), static_cast<int>(p.M), static_cast<int>(p.K),
                    &alpha_v,
                    b.native_handle(), CUDA_R_32F, static_cast<int>(p.K),
                    a.native_handle(), CUDA_R_32F, static_cast<int>(p.K),
                    &beta_v,
                    c.native_handle(), CUDA_R_32F, static_cast<int>(p.N),
                    has_int8_mma_ ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (cb == CUBLAS_STATUS_SUCCESS) return Status::ok();
            }
            if (p.trans_b && p.M == 1u && p.N <= 512u && (p.K & 3u) == 0u) {
                k_gemv_f32_tb_1row<<<p.N, 256u, 0, stream_->handle()>>>(
                    static_cast<const float*>(a.native_handle()),
                    static_cast<const float*>(b.native_handle()),
                    static_cast<float*>(c.native_handle()),
                    p.N, p.K, p.alpha, p.beta);
                return check_launch();
            }
            if (p.trans_b && p.M < 8u && (p.K & 3u) == 0u) {
                dim3 grd((p.N + 3u) / 4u, p.M);
                k_gemv_f32_tb<<<grd, 128u, 0, stream_->handle()>>>(
                    static_cast<const float*>(a.native_handle()),
                    static_cast<const float*>(b.native_handle()),
                    static_cast<float*>(c.native_handle()),
                    p.M, p.N, p.K, p.alpha, p.beta);
                return check_launch();
            }
            if (p.trans_b && p.M >= 8u && (p.K & 31u) == 0u) {
                const uint32_t gx = (p.N + 31u) / 32u;
                const uint32_t gy = (p.M + 31u) / 32u;
                uint32_t sk = 1u;
                if (p.beta == 0.0f && (gx * gy) < 42u && p.K >= 1024u) {
                    const uint32_t max_sk = std::min<uint32_t>(8u, p.K >> 8);
                    sk = std::min<uint32_t>(max_sk, (64u + gx * gy - 1u) / (gx * gy));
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
            p.M >= 64u && p.N >= 256u && (p.K & 63u) == 0u) {
            const uint32_t M_pad = (p.M + 15u) & ~15u;
            const uint32_t N_pad = (p.N + 15u) & ~15u;
            const bool need_pad  = (M_pad != p.M || N_pad != p.N);
            const std::size_t a_fp4_b = (static_cast<std::size_t>(M_pad) * p.K) >> 1u;
            const std::size_t b_fp4_b = (static_cast<std::size_t>(N_pad) * p.K) >> 1u;
            const std::size_t a_sf_b  = si::gpu::nvfp4_sf_bytes(M_pad, p.K);
            const std::size_t b_sf_b  = si::gpu::nvfp4_sf_bytes(N_pad, p.K);
            constexpr std::size_t kWsBytes = 8ull * 1024ull * 1024ull;
            if (!nvfp4_a_ || nvfp4_a_->size_bytes() < a_fp4_b) {
                auto x = allocate(a_fp4_b, MemDomain::DeviceLocal);
                if (x) nvfp4_a_ = std::move(*x);
            }
            if (!nvfp4_a_sf_ || nvfp4_a_sf_->size_bytes() < a_sf_b) {
                auto x = allocate(a_sf_b, MemDomain::DeviceLocal);
                if (x) nvfp4_a_sf_ = std::move(*x);
            }
            if (!nvfp4_b_ || nvfp4_b_->size_bytes() < b_fp4_b) {
                auto x = allocate(b_fp4_b, MemDomain::DeviceLocal);
                if (x) nvfp4_b_ = std::move(*x);
            }
            if (!nvfp4_b_sf_ || nvfp4_b_sf_->size_bytes() < b_sf_b) {
                auto x = allocate(b_sf_b, MemDomain::DeviceLocal);
                if (x) nvfp4_b_sf_ = std::move(*x);
            }
            if (!cublaslt_ws_) {
                auto x = allocate(kWsBytes, MemDomain::DeviceLocal);
                if (x) cublaslt_ws_ = std::move(*x);
            }
            if (need_pad) {
                const std::size_t c_pad_b = static_cast<std::size_t>(M_pad) * N_pad * sizeof(float);
                if (!nvfp4_c_pad_ || nvfp4_c_pad_->size_bytes() < c_pad_b) {
                    auto x = allocate(c_pad_b, MemDomain::DeviceLocal);
                    if (x) nvfp4_c_pad_ = std::move(*x);
                }
            }
            if (nvfp4_a_ && nvfp4_a_sf_ && nvfp4_b_ && nvfp4_b_sf_ && cublaslt_ws_ &&
                (!need_pad || nvfp4_c_pad_) &&
                si::gpu::launch_dequant_to_nvfp4(
                    p.b_dtype, stream_->handle(),
                    static_cast<const uint8_t*>(b.native_handle()),
                    static_cast<uint8_t*>(nvfp4_b_->native_handle()),
                    static_cast<uint8_t*>(nvfp4_b_sf_->native_handle()), p.N, N_pad, p.K)) {
                const std::size_t a_blks = si::gpu::nvfp4_sf_bytes(M_pad, p.K);
                si::gpu::k_f32_to_nvfp4_swizzled<<<static_cast<uint32_t>((a_blks + 255u) / 256u), 256u, 0, stream_->handle()>>>(
                    static_cast<const float*>(a.native_handle()),
                    static_cast<uint8_t*>(nvfp4_a_->native_handle()),
                    static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), p.M, M_pad, p.K);

                cublasLtMatmulDesc_t desc = nullptr;
                cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
                bool ok_lt = false;
                if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
                    const cublasOperation_t opA = CUBLAS_OP_T;
                    const cublasOperation_t opB = CUBLAS_OP_N;
                    const cublasLtMatmulMatrixScale_t sc_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
                    const void* a_sc_ptr = nvfp4_b_sf_->native_handle();
                    const void* b_sc_ptr = nvfp4_a_sf_->native_handle();
                    (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
                    (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
                    (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sc_mode, sizeof(sc_mode));
                    (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sc_mode, sizeof(sc_mode));
                    (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc_ptr, sizeof(a_sc_ptr));
                    (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sc_ptr, sizeof(b_sc_ptr));

                    if (cublasLtMatrixLayoutCreate(&layA, CUDA_R_4F_E2M1, p.K,   N_pad, p.K)   == CUBLAS_STATUS_SUCCESS &&
                        cublasLtMatrixLayoutCreate(&layB, CUDA_R_4F_E2M1, p.K,   M_pad, p.K)   == CUBLAS_STATUS_SUCCESS &&
                        cublasLtMatrixLayoutCreate(&layC, CUDA_R_32F,     N_pad, M_pad, N_pad) == CUBLAS_STATUS_SUCCESS) {
                        const uint64_t key = (static_cast<uint64_t>(M_pad) << 40) |
                                             (static_cast<uint64_t>(N_pad) << 20) |
                                             static_cast<uint64_t>(p.K);
                        auto it = nvfp4_algo_cache_.find(key);
                        bool have_algo = (it != nvfp4_algo_cache_.end());
                        cublasLtMatmulAlgo_t algo{};
                        if (have_algo) {
                            algo = it->second;
                        } else {
                            cublasLtMatmulPreference_t pref = nullptr;
                            if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                                (void)cublasLtMatmulPreferenceSetAttribute(
                                    pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &kWsBytes, sizeof(kWsBytes));
                                cublasLtMatmulHeuristicResult_t heur{};
                                int found = 0;
                                if (cublasLtMatmulAlgoGetHeuristic(cublaslt_, desc, layA, layB, layC, layC,
                                                                   pref, 1, &heur, &found) == CUBLAS_STATUS_SUCCESS &&
                                    found > 0) {
                                    algo = heur.algo;
                                    nvfp4_algo_cache_.emplace(key, algo);
                                    have_algo = true;
                                }
                                cublasLtMatmulPreferenceDestroy(pref);
                            }
                        }
                        if (have_algo) {
                            const float alpha_v = p.alpha;
                            const float beta_v  = need_pad ? 0.0f : p.beta;
                            void* c_dst = need_pad ? nvfp4_c_pad_->native_handle() : c.native_handle();
                            if (cublasLtMatmul(cublaslt_, desc, &alpha_v,
                                               nvfp4_b_->native_handle(), layA,
                                               nvfp4_a_->native_handle(), layB,
                                               &beta_v,
                                               c_dst, layC, c_dst, layC,
                                               &algo, cublaslt_ws_->native_handle(), kWsBytes,
                                               stream_->handle()) == CUBLAS_STATUS_SUCCESS) {
                                if (need_pad) {
                                    const std::size_t out_n = static_cast<std::size_t>(p.M) * p.N;
                                    si::gpu::k_copy_unpad_f32<<<static_cast<uint32_t>((out_n + 255u) / 256u), 256u, 0, stream_->handle()>>>(
                                        static_cast<const float*>(c_dst),
                                        static_cast<float*>(c.native_handle()),
                                        p.M, p.N, N_pad, p.beta);
                                }
                                ok_lt = true;
                            }
                        }
                    }
                }
                if (layC) cublasLtMatrixLayoutDestroy(layC);
                if (layB) cublasLtMatrixLayoutDestroy(layB);
                if (layA) cublasLtMatrixLayoutDestroy(layA);
                if (desc) cublasLtMatmulDescDestroy(desc);
                if (ok_lt) return check_launch();
            }
        }
#endif

        // Ultra-fast cuBLAS Tensor Core FP16 path for quantized/low-precision prefill GEMMs (M >= 32):
        // Dequantizes B into a small reusable FP16 scratch buffer (~800 GB/s) and runs cuBLAS sm_120
        // pipelined Tensor Core GEMM (~95+ TFLOPs, 6-8x faster than non-pipelined custom WMMA!).
        if (cublas_ && has_tensor_cores_ && p.trans_b && p.M >= 32u && !capturing_graph_) {
            const std::size_t a_f16_bytes = static_cast<std::size_t>(p.M) * p.K * sizeof(half);
            const std::size_t b_f16_bytes = static_cast<std::size_t>(p.N) * p.K * sizeof(half);
            constexpr std::size_t kMaxCublasDeqBytes = 96ull * 1024ull * 1024ull;
            const bool direct_f16 = (p.b_dtype == DType::F16);
            if (direct_f16 || b_f16_bytes <= kMaxCublasDeqBytes) {
                if (!cublas_a_f16_ || cublas_a_f16_->size_bytes() < a_f16_bytes) {
                    auto ab = allocate(a_f16_bytes, MemDomain::DeviceLocal);
                    if (ab) cublas_a_f16_ = std::move(*ab);
                }
                bool b_ready = direct_f16;
                const void* b_f16_ptr = direct_f16 ? b.native_handle() : nullptr;
                if (!direct_f16 && cublas_a_f16_) {
                    if (!cublas_b_f16_ || cublas_b_f16_->size_bytes() < b_f16_bytes) {
                        auto bb = allocate(b_f16_bytes, MemDomain::DeviceLocal);
                        if (bb) cublas_b_f16_ = std::move(*bb);
                    }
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
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    if (cb == CUBLAS_STATUS_SUCCESS) return check_launch();
                }
            }
        }

        const auto mma = has_tensor_cores_ ? si::gpu::GpuMmaKind::CudaWmma : si::gpu::GpuMmaKind::None;
        const bool want_q8_int8_mma = (p.b_dtype == DType::Q8_0 && has_int8_mma_ && p.M >= 8u && (p.K & 63u) == 0u);
        RadGgmlQ8_1* q8_ptr = nullptr;
        if ((p.M < 16u || want_q8_int8_mma) && (p.K & 31u) == 0u) {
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
                                       p.M, p.N, p.K, p.alpha, p.beta, q8_ptr, has_int8_mma_)) {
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
            p.tokens, p.n_q_heads, p.n_kv_heads, p.head_dim, p.pos_offset, p.theta, p.eps, flags,
            p.rope_dim, capturing_graph_ ? d_pos_ : nullptr);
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
            p.seq_q, p.n_kv_heads, p.head_dim, p.dst_pos_offset, static_cast<uint32_t>(p.kv_dtype),
            capturing_graph_ ? d_pos_ : nullptr);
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
        ScopedEv ev_guard(*this, 7, p.seq_q == 1u);

        if (p.seq_q == 1) {
            // Pre-warm split-K scratch for up to 16 splits on first decode step so graph capture never allocates!
            const std::size_t max_po_bytes = static_cast<std::size_t>(p.n_heads) * 16u * p.head_dim * sizeof(float);
            const std::size_t max_ml_bytes = static_cast<std::size_t>(p.n_heads) * 16u * 2u * sizeof(float);
            if (!splitk_po_ || splitk_po_->size_bytes() < max_po_bytes) {
                auto bo = allocate(max_po_bytes, MemDomain::DeviceLocal);
                if (!bo) return bo.status();
                splitk_po_ = std::move(*bo);
            }
            if (!splitk_ml_ || splitk_ml_->size_bytes() < max_ml_bytes) {
                auto bm = allocate(max_ml_bytes, MemDomain::DeviceLocal);
                if (!bm) return bm.status();
                splitk_ml_ = std::move(*bm);
            }

            const uint32_t max_kv = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + 1u) : p.seq_kv;
            const uint32_t min_kv = (p.sliding_window > 0u && max_kv > p.sliding_window)
                                        ? (max_kv - p.sliding_window) : 0u;
            const uint32_t span = (max_kv > min_kv) ? (max_kv - min_kv) : 0u;
            if (capturing_graph_ || span >= 64u) {
                const uint32_t num_splits = capturing_graph_ ? 8u : std::min<uint32_t>(16u, (span + 31u) / 32u);
                dim3 grd(p.n_heads, num_splits);
                si::gpu::k_attention_splitk<<<grd, 64u, 0, stream_->handle()>>>(
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(splitk_po_->native_handle()),
                    static_cast<float*>(splitk_ml_->native_handle()),
                    min_kv, max_kv, p.n_heads, p.n_kv_heads, p.head_dim, num_splits,
                    scale, p.logit_softcap, kv_dt, p.sliding_window,
                    capturing_graph_ ? d_pos_ : nullptr);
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

        if (has_tensor_cores_ && p.seq_q >= 4u &&
            (kv_dt == 0u || kv_dt == 1u || kv_dt == 2u || kv_dt == 5u) &&
            (p.head_dim == 64u || p.head_dim == 128u || p.head_dim == 256u)) {
            dim3 grd((p.seq_q + 31u) / 32u, p.n_heads);
            if (p.head_dim == 64u) {
                si::gpu::k_attention_prefill_wmma<64u><<<grd, 256u, 0, stream_->handle()>>>(
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                    p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
            } else if (p.head_dim == 128u) {
                si::gpu::k_attention_prefill_wmma<128u><<<grd, 256u, 0, stream_->handle()>>>(
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                    p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
            } else {
                si::gpu::k_attention_prefill_wmma<256u><<<grd, 256u, 0, stream_->handle()>>>(
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                    p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
            }
            return check_launch();
        }

        if (p.seq_q >= 2u && p.head_dim <= 256u) {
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

    Status op_hc_enter(Stream&, const Buffer& x, Buffer& h, const HcParams& p) override {
        const uint32_t total = p.tokens * p.hc_count * p.hidden_dim;
        if (total == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        si::gpu::k_hc_enter<<<(total + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()),
            static_cast<float*>(h.native_handle()),
            p.tokens, p.hidden_dim, p.hc_count);
        return check_launch();
    }

    Status op_hc_norm(Stream&, const Buffer& h, const Buffer& w, Buffer& n_out, const HcParams& p) override {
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

    Status op_hc_split_gate(Stream&, const Buffer& lo_inj, Buffer& lo, Buffer* inj, const HcParams& p) override {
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

    Status op_hc_mix(Stream&, const Buffer& n_in, const Buffer& gate, Buffer& x_out, const HcParams& p) override {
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

    Status op_hc_write(Stream&, const Buffer& y, const Buffer& inj, Buffer& h, const HcParams& p) override {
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

    Status op_hc_static_read(Stream&, const Buffer& h_streams,
                             const Buffer& w_read, const Buffer& norm_w,
                             Buffer& x_out, const HcParams& p) override {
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

    Status op_hc_static_write(Stream&, Buffer& h_streams,
                              const Buffer& mix_w, const Buffer& w_write,
                              const Buffer& y, const HcParams& p) override {
        const uint32_t total = p.tokens * p.hidden_dim;
        if (total == 0 || p.hc_count == 0 || p.hc_count > 8u) return Status::ok();
        cudaSetDevice(dev_id_);
        si::gpu::k_hc_static_write<<<(total + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<float*>(h_streams.native_handle()),
            static_cast<const float*>(mix_w.native_handle()),
            static_cast<const float*>(w_write.native_handle()),
            static_cast<const float*>(y.native_handle()),
            p.tokens, p.hidden_dim, p.hc_count);
        return check_launch();
    }

    Status op_relu_clamp_sqr(Stream&, const Buffer& x, Buffer& y, uint32_t count, float cap) override {
        if (count == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        si::gpu::k_relu_clamp_sqr<<<(count + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()),
            static_cast<float*>(y.native_handle()),
            count, cap);
        return check_launch();
    }

    Status op_hc_read_fused(Stream& s, Buffer& h,
                            const Buffer* prev_y, const Buffer* prev_inj,
                            const Buffer& w_norm, const Buffer& w_down_inj, const Buffer& w_up,
                            Buffer& x_out, Buffer& inj_out, const HcParams& p) override {
        if (p.tokens == 0u || p.hc_count == 0u || p.hidden_dim == 0u ||
            p.low_rank == 0u || (p.hidden_dim & 31u) != 0u) {
            return Status::unimplemented("cuda op_hc_read_fused invalid dims");
        }
        ScopedEv ev_guard(*this, 0, p.tokens == 1u);
        if (p.tokens > 1u) {
            cudaSetDevice(dev_id_);
            const uint32_t hn = p.hc_count * p.hidden_dim;
            const uint32_t out_cols = p.low_rank + p.hc_count;
            const bool use_preq_int8 = (p.down_inj_dtype == DType::Q8_0 && has_int8_mma_ &&
                                        p.tokens >= 8u && p.tokens < 32u && (hn & 63u) == 0u);
            const std::size_t n_bytes  = static_cast<std::size_t>(p.tokens) * hn * sizeof(float);
            const std::size_t li_bytes = static_cast<std::size_t>(p.tokens) * out_cols * sizeof(float);
            const std::size_t lo_bytes = static_cast<std::size_t>(p.tokens) * p.low_rank * sizeof(float);
            if (!hc_n_ || hc_n_->size_bytes() < n_bytes) {
                auto b = allocate(n_bytes, MemDomain::DeviceLocal);
                if (!b) return b.status();
                hc_n_ = std::move(*b);
            }
            if (!hc_lo_inj_ || hc_lo_inj_->size_bytes() < li_bytes) {
                auto b = allocate(li_bytes, MemDomain::DeviceLocal);
                if (!b) return b.status();
                hc_lo_inj_ = std::move(*b);
            }
            if (!hc_lo_ || hc_lo_->size_bytes() < lo_bytes) {
                auto b = allocate(lo_bytes, MemDomain::DeviceLocal);
                if (!b) return b.status();
                hc_lo_ = std::move(*b);
            }
            if (!hc_gate_ || hc_gate_->size_bytes() < n_bytes) {
                auto b = allocate(n_bytes, MemDomain::DeviceLocal);
                if (!b) return b.status();
                hc_gate_ = std::move(*b);
            }
            RadGgmlQ8_1* n_q8 = nullptr;
            if (use_preq_int8) {
                const std::size_t q8_bytes = static_cast<std::size_t>(p.tokens) * (hn >> 5u) * sizeof(RadGgmlQ8_1);
                if (!q8_act_ || q8_act_->size_bytes() < q8_bytes) {
                    auto b = allocate(q8_bytes, MemDomain::DeviceLocal);
                    if (!b) return b.status();
                    q8_act_ = std::move(*b);
                }
                n_q8 = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
            }

            si::gpu::k_hc_write_norm_q8_1_batched<<<p.tokens * p.hc_count, 256u, 0, stream_->handle()>>>(
                static_cast<float*>(h.native_handle()),
                prev_y ? static_cast<const float*>(prev_y->native_handle()) : nullptr,
                prev_inj ? static_cast<const float*>(prev_inj->native_handle()) : nullptr,
                static_cast<const float*>(w_norm.native_handle()),
                static_cast<float*>(hc_n_->native_handle()),
                n_q8, p.tokens, p.hidden_dim, p.hc_count, p.eps, p.add_one ? 1u : 0u);
            Status st = check_launch();
            if (!st) return st;

            if (use_preq_int8 && n_q8) {
                const std::size_t down_rb = dtype_nbytes(DType::Q8_0, hn);
                si::gpu::launch_q8_0_int8_mma_preq(
                    stream_->handle(), n_q8,
                    static_cast<const uint8_t*>(w_down_inj.native_handle()),
                    static_cast<float*>(hc_lo_inj_->native_handle()),
                    p.tokens, out_cols, hn, down_rb, 1.0f, 0.0f);
                st = check_launch();
                if (!st) return st;
            } else {
                st = op_gemm(s, *hc_n_, w_down_inj, *hc_lo_inj_,
                             {.M = p.tokens, .N = out_cols, .K = hn, .trans_b = true, .b_dtype = p.down_inj_dtype});
                if (!st) return st;
            }

            st = op_hc_split_gate(s, *hc_lo_inj_, *hc_lo_, &inj_out, p);
            if (!st) return st;
            st = op_gemm(s, *hc_lo_, w_up, *hc_gate_,
                         {.M = p.tokens, .N = hn, .K = p.low_rank, .trans_b = true, .b_dtype = p.up_dtype});
            if (!st) return st;
            return op_hc_mix(s, *hc_n_, *hc_gate_, x_out, p);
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
        if (!hc_n_ || hc_n_->size_bytes() < n_bytes) {
            auto b = allocate(n_bytes, MemDomain::DeviceLocal);
            if (!b) return b.status();
            hc_n_ = std::move(*b);
        }
        if (!q8_act_ || q8_act_->size_bytes() < q8_bytes) {
            auto b = allocate(q8_bytes, MemDomain::DeviceLocal);
            if (!b) return b.status();
            q8_act_ = std::move(*b);
        }
        if (!hc_lo_ || hc_lo_->size_bytes() < lo_bytes) {
            auto b = allocate(lo_bytes, MemDomain::DeviceLocal);
            if (!b) return b.status();
            hc_lo_ = std::move(*b);
        }

        auto* n_ptr  = static_cast<float*>(hc_n_->native_handle());
        auto* n_q8   = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
        auto* lo_ptr = static_cast<float*>(hc_lo_->native_handle());

        // 1. Optional prev hc_write + grouped RMSNorm + Q8_1 quantize (1024-thread 2.4x faster path!)
        if (p.hidden_dim <= 2048u && (p.hidden_dim & 31u) == 0u) {
            si::gpu::k_hc_write_norm_q8_1_m1_1024<<<p.hc_count, 1024u, 0, stream_->handle()>>>(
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

        // 2. hc_down_inject (Q8_0) + silu/2*sigmoid split (8 warps/row = 24% faster on RTX 5080!)
        const uint32_t out_cols = p.low_rank + p.hc_count;
        const std::size_t down_rb = dtype_nbytes(DType::Q8_0, hn);
        si::gpu::k_hc_down_inj_split_q8_0_m1_256<<<out_cols, 256u, 0, stream_->handle()>>>(
            n_q8, static_cast<const uint8_t*>(w_down_inj.native_handle()),
            lo_ptr, static_cast<float*>(inj_out.native_handle()),
            p.low_rank, p.hc_count, hn, down_rb);
        st = check_launch();
        if (!st) return st;

        // 3. Shared-mem Lo Q8_1 quantize + hc_up (Q8_0) + sigmoid*N stream average in 1 launch
        if (p.hc_count == 4u && p.low_rank == 256u) {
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

    Status op_q_gate_split(Stream&, const Buffer& qg, Buffer& q, Buffer& gate, const QGateSplitParams& p) override {
        const uint32_t total = p.tokens * p.n_heads * p.head_dim;
        if (total == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        si::gpu::k_q_gate_split<<<(total + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(qg.native_handle()),
            static_cast<float*>(q.native_handle()),
            static_cast<float*>(gate.native_handle()),
            p.tokens, p.n_heads, p.head_dim);
        return check_launch();
    }

    Status op_sigmoid_mul(Stream&, const Buffer& gate, Buffer& y, const SigmoidMulParams& p) override {
        const uint32_t total = p.rows * p.cols;
        if (total == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        si::gpu::k_sigmoid_mul<<<(total + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(gate.native_handle()),
            static_cast<float*>(y.native_handle()),
            p.rows, p.cols, p.scalar_gate ? 1u : 0u);
        return check_launch();
    }

    Status op_gdn_step(Stream&,
                       const Buffer& qkvz, const Buffer* z_sep,
                       const Buffer& ba, const Buffer* alpha_sep,
                       const Buffer& conv_w, const Buffer* a_log,
                       const Buffer* dt_bias, const Buffer* norm_w,
                       Buffer& conv_state, Buffer& ssm_state,
                       Buffer& out, const GdnGpuParams& p) override {
        if (p.seq_len == 0 || p.n_v_heads == 0 || p.conv_dim == 0) return Status::ok();
        if (p.head_k_dim > 256u || p.head_v_dim > 256u) {
            return Status::unimplemented("cuda op_gdn_step head_dim > 256");
        }
        cudaSetDevice(dev_id_);
        ScopedEv ev_guard(*this, 6, p.seq_len == 1u);
        const std::size_t co_bytes = static_cast<std::size_t>(p.seq_len) * p.conv_dim * sizeof(float);
        if (!gdn_conv_out_ || gdn_conv_out_->size_bytes() < co_bytes) {
            auto b = allocate(co_bytes, MemDomain::DeviceLocal);
            if (!b) return b.status();
            gdn_conv_out_ = std::move(*b);
        }
        auto* co_ptr = static_cast<float*>(gdn_conv_out_->native_handle());

        // Cooperative single-launch M==1 GDN mega-kernel (conv1d + l2norm + 4-way split recurrence + rmsnorm_gate):
        const uint32_t R_coop = std::max<uint32_t>(1u, p.householder_count);
        if (has_coop_launch_ && gdn_coop_grd_ >= 4u && p.seq_len == 1u && R_coop == 1u &&
            p.head_k_dim == 128u && (p.head_v_dim & 31u) == 0u && p.head_v_dim <= 128u) {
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
            void* args[] = {
                &qkvz_p, &qkvz_s, &zsep_p, &ba_p, &ba_s, &asep_p,
                &cw_p, &alog_p, &dtb_p, &nw_p, &cstate_p, &co_ptr, &sstate_p, &out_p,
                &cdim, &cwk, &nkh, &nvh, &hvd, &neps, &aneg, &sgate, &tv, &dmin, &gbn
            };
            cudaError_t ce = cudaLaunchCooperativeKernel(
                reinterpret_cast<const void*>(si::gpu::k_gdn_m1_coop),
                dim3(gdn_coop_grd_), dim3(128u), args, 0, stream_->handle());
            if (ce == cudaSuccess) return Status::ok();
        }
        Status st = Status::ok();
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

        const uint32_t R = (p.householder_count > 0u) ? p.householder_count : 1u;
        dim3 norm_grd(p.seq_len, (1u + R) * p.n_k_heads);
        si::gpu::k_gdn_l2norm_qk<<<norm_grd, 64u, 0, stream_->handle()>>>(
            co_ptr, p.seq_len, p.conv_dim, p.n_k_heads, p.head_k_dim, R);
        st = check_launch();
        if (!st) return st;

        if (p.seq_len >= 8u && p.head_k_dim == 128u && (p.head_v_dim == 128u || p.head_v_dim == 64u)) {
            static const bool disable_gdn_c16 = []() {
                const char* e = std::getenv("SI_DISABLE_GDN_C16");
                return e && e[0] == '1';
            }();
            if (!disable_gdn_c16 && has_int8_mma_ && R == 1u && p.seq_len >= 16u) {
                const uint32_t n_chunks = (p.seq_len + 15u) >> 4u;
                const std::size_t n_blk = static_cast<std::size_t>(p.n_v_heads) * n_chunks;
                const std::size_t sz_w    = n_blk * 2048u * sizeof(__half);
                const std::size_t sz_u0   = n_blk * 16u * p.head_v_dim * sizeof(__half);
                const std::size_t sz_qd   = n_blk * 2048u * sizeof(__half);
                const std::size_t sz_kd   = n_blk * 2048u * sizeof(__half);
                const std::size_t sz_mqk  = n_blk * 256u * sizeof(__half);
                const std::size_t sz_gend = n_blk * sizeof(float);
                const std::size_t ws_bytes = sz_w + sz_u0 + sz_qd + sz_kd + sz_mqk + sz_gend + 256u;
                if (!gdn_c16_ws_ || gdn_c16_ws_->size_bytes() < ws_bytes) {
                    auto b = allocate(ws_bytes, MemDomain::DeviceLocal);
                    if (b) gdn_c16_ws_ = std::move(*b);
                }
                if (gdn_c16_ws_) {
                    auto* base = static_cast<uint8_t*>(gdn_c16_ws_->native_handle());
                    auto* d_w    = reinterpret_cast<__half*>(base);
                    auto* d_u0   = reinterpret_cast<__half*>(base + sz_w);
                    auto* d_qd   = reinterpret_cast<__half*>(base + sz_w + sz_u0);
                    auto* d_kd   = reinterpret_cast<__half*>(base + sz_w + sz_u0 + sz_qd);
                    auto* d_mqk  = reinterpret_cast<__half*>(base + sz_w + sz_u0 + sz_qd + sz_kd);
                    auto* d_gend = reinterpret_cast<float*>(base + ((sz_w + sz_u0 + sz_qd + sz_kd + sz_mqk + 15u) & ~std::size_t{15u}));
                    si::gpu::k_gdn_chunk16_prep<<<dim3(p.n_v_heads, n_chunks), 128u, 0, stream_->handle()>>>(
                        co_ptr,
                        static_cast<const float*>(ba.native_handle()), p.ba_stride,
                        alpha_sep ? static_cast<const float*>(alpha_sep->native_handle()) : nullptr,
                        a_log ? static_cast<const float*>(a_log->native_handle()) : nullptr,
                        dt_bias ? static_cast<const float*>(dt_bias->native_handle()) : nullptr,
                        d_w, d_u0, d_qd, d_kd, d_mqk, d_gend,
                        p.seq_len, p.conv_dim, p.n_k_heads, p.n_v_heads, p.head_v_dim,
                        p.a_is_neg_exp ? 1u : 0u, p.tiled_v_heads ? 1u : 0u, p.decay_min);
                    st = check_launch();
                    if (!st) return st;
                    si::gpu::k_gdn_chunk16_recurrence<<<dim3(p.n_v_heads, p.head_v_dim >> 4u), 128u, 0, stream_->handle()>>>(
                        d_w, d_u0, d_qd, d_kd, d_mqk, d_gend,
                        static_cast<float*>(ssm_state.native_handle()),
                        static_cast<float*>(out.native_handle()),
                        p.seq_len, p.n_v_heads, p.head_v_dim);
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
            }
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

    Status op_ple_gate_conv_add(Stream&,
                                const Buffer& k_proj, const Buffer& v_proj,
                                const Buffer& w_norm_key, const Buffer& w_norm_query,
                                const Buffer& w_norm_conv, const Buffer& w_conv1d,
                                Buffer& conv_hist, Buffer& h_stream,
                                const PleGpuParams& p) override {
        if (p.seq_len == 0 || p.hidden_dim == 0 || p.hc_count == 0) return Status::ok();
        const uint32_t hlen = (p.conv_width > 1u) ? (p.conv_width - 1u) * p.dilation : 0u;
        if (hlen > 32u) return Status::unimplemented("cuda op_ple_gate_conv_add hist_len > 32");
        cudaSetDevice(dev_id_);
        const uint32_t hn = p.hc_count * p.hidden_dim;
        const std::size_t buf_bytes = static_cast<std::size_t>(p.seq_len) * hn * sizeof(float);
        if (!ple_gv_ || ple_gv_->size_bytes() < buf_bytes) {
            auto b = allocate(buf_bytes, MemDomain::DeviceLocal);
            if (!b) return b.status();
            ple_gv_ = std::move(*b);
        }
        if (!ple_gvn_ || ple_gvn_->size_bytes() < buf_bytes) {
            auto b = allocate(buf_bytes, MemDomain::DeviceLocal);
            if (!b) return b.status();
            ple_gvn_ = std::move(*b);
        }
        auto* gv_ptr  = static_cast<float*>(ple_gv_->native_handle());
        auto* gvn_ptr = static_cast<float*>(ple_gvn_->native_handle());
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

    Status op_moe_fused_ffn(Stream&,
                            const Buffer& x, const Buffer& router_logits,
                            const Buffer& gate_exps, const Buffer& up_exps,
                            const Buffer& down_exps, Buffer& out,
                            const MoeFusedParams& p,
                            const Buffer* shexp_gate = nullptr,
                            const Buffer* shexp_up = nullptr,
                            const Buffer* shexp_down = nullptr,
                            const Buffer* shexp_gate_inp = nullptr,
                            const Buffer* router_bias = nullptr) override {
        if (p.M == 0 || p.H == 0 || p.FF == 0 || p.num_experts == 0 || p.top_k == 0) return Status::ok();
        ScopedEv ev_guard(*this, 4, p.M == 1u);
        if (!p.preselected_topk && p.num_experts > 512u) {
            return Status::unimplemented("cuda op_moe_fused_ffn num_experts > 512");
        }
        if (p.preselected_topk && router_bias == nullptr) {
            return Status::invalid_argument("cuda op_moe_fused_ffn preselected_topk requires top_weights in router_bias");
        }
        const bool want_shexp = (shexp_gate != nullptr && shexp_up != nullptr &&
                                 shexp_down != nullptr && p.shexp_ff > 0u);
        if (want_shexp) {
            if (p.M != 1u || p.shexp_dtype != DType::Q8_0 || p.shexp_ff > 1024u ||
                (p.shexp_ff & 31u) != 0u || (p.H & 31u) != 0u) {
                return Status::unimplemented("cuda op_moe_fused_ffn fused shexp requires M==1, Q8_0, sff<=1024");
            }
        }
        cudaSetDevice(dev_id_);

        const std::size_t act_bytes = static_cast<std::size_t>(p.M) * p.top_k * p.FF * sizeof(float);
        if (!moe_act_ || moe_act_->size_bytes() < act_bytes) {
            auto b = allocate(act_bytes, MemDomain::DeviceLocal);
            if (!b) return b.status();
            moe_act_ = std::move(*b);
        }
        auto* act_ptr = static_cast<float*>(moe_act_->native_handle());

        const int32_t* top_ids = nullptr;
        const float* top_w = nullptr;
        Status st = Status::ok();
        if (p.preselected_topk) {
            top_ids = static_cast<const int32_t*>(router_logits.native_handle());
            top_w   = static_cast<const float*>(router_bias->native_handle());
        } else {
            const std::size_t ids_bytes = static_cast<std::size_t>(p.M) * p.top_k * sizeof(int32_t);
            const std::size_t w_bytes   = static_cast<std::size_t>(p.M) * p.top_k * sizeof(float);
            if (!moe_top_ids_ || moe_top_ids_->size_bytes() < ids_bytes) {
                auto b = allocate(ids_bytes, MemDomain::DeviceLocal);
                if (!b) return b.status();
                moe_top_ids_ = std::move(*b);
            }
            if (!moe_top_w_ || moe_top_w_->size_bytes() < w_bytes) {
                auto b = allocate(w_bytes, MemDomain::DeviceLocal);
                if (!b) return b.status();
                moe_top_w_ = std::move(*b);
            }
            auto* tids_mut = static_cast<int32_t*>(moe_top_ids_->native_handle());
            auto* tw_mut   = static_cast<float*>(moe_top_w_->native_handle());
            if (p.sigmoid_gating) {
                si::gpu::k_moe_topk_sigmoid<<<p.M, 256u, 0, stream_->handle()>>>(
                    static_cast<const float*>(router_logits.native_handle()),
                    router_bias ? static_cast<const float*>(router_bias->native_handle()) : nullptr,
                    tids_mut, tw_mut, p.M, p.num_experts, p.top_k,
                    p.norm_topk_prob ? 1u : 0u, p.router_bias_on_logits ? 1u : 0u, p.weights_scale);
            } else if (p.M == 1u && p.num_experts <= 256u) {
                si::gpu::k_moe_topk_softmax_m1_warp<<<1u, 32u, 0, stream_->handle()>>>(
                    static_cast<const float*>(router_logits.native_handle()),
                    tids_mut, tw_mut, p.num_experts, p.top_k, p.norm_topk_prob ? 1u : 0u);
            } else {
                si::gpu::k_moe_topk_softmax<<<p.M, 256u, 0, stream_->handle()>>>(
                    static_cast<const float*>(router_logits.native_handle()),
                    tids_mut, tw_mut, p.M, p.num_experts, p.top_k, p.norm_topk_prob ? 1u : 0u);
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

        RadGgmlQ8_1* x_q8_ptr = nullptr;
        if ((uses_q8_1(p.gate_dtype, g_rad) || uses_q8_1(p.up_dtype, u_rad) || want_shexp) && (p.H & 31u) == 0u) {
            const uint32_t slabs = p.M * (p.H >> 5u);
            const std::size_t q8_b = static_cast<std::size_t>(slabs) * sizeof(RadGgmlQ8_1);
            if (!q8_act_ || q8_act_->size_bytes() < q8_b) {
                auto b = allocate(q8_b, MemDomain::DeviceLocal);
                if (b) q8_act_ = std::move(*b);
            }
            if (q8_act_) {
                x_q8_ptr = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
                si::gpu::k_quantize_q8_1<<<(slabs + 3u) / 4u, 128u, 0, stream_->handle()>>>(
                    static_cast<const float*>(x.native_handle()), x_q8_ptr, slabs);
            }
        }

        const bool can_grouped =
            (p.M >= 8u) && !want_shexp && (p.num_experts <= 512u) &&
            ((p.H & 31u) == 0u) && ((p.FF & 31u) == 0u) &&
            (x_q8_ptr != nullptr) &&
            (p.non_gated ? (p.up_dtype == DType::MXFP4)
                         : (si::gpu::moe_dtype_supports_grouped(p.gate_dtype) &&
                            p.gate_dtype != DType::MXFP4 &&
                            si::gpu::moe_dtype_supports_grouped(p.up_dtype) &&
                            p.up_dtype != DType::MXFP4)) &&
            si::gpu::moe_dtype_supports_grouped(p.down_dtype);

        if (can_grouped) {
            const uint32_t n_pairs = p.M * p.top_k;
            const std::size_t off_bytes = static_cast<std::size_t>(p.num_experts + 1u) * sizeof(uint32_t);
            const std::size_t sp_bytes  = static_cast<std::size_t>(n_pairs) * sizeof(int32_t);
            if (!moe_exp_off_ || moe_exp_off_->size_bytes() < off_bytes) {
                auto b = allocate(off_bytes, MemDomain::DeviceLocal);
                if (!b) return b.status();
                moe_exp_off_ = std::move(*b);
            }
            if (!moe_sorted_pair_ || moe_sorted_pair_->size_bytes() < sp_bytes) {
                auto b = allocate(sp_bytes, MemDomain::DeviceLocal);
                if (!b) return b.status();
                moe_sorted_pair_ = std::move(*b);
            }
            auto* exp_off_ptr = static_cast<uint32_t*>(moe_exp_off_->native_handle());
            auto* sp_ptr      = static_cast<int32_t*>(moe_sorted_pair_->native_handle());

            si::gpu::k_moe_group_by_expert<<<1u, 256u, 0, stream_->handle()>>>(
                top_ids, exp_off_ptr, sp_ptr, n_pairs, p.num_experts);
            st = check_launch();
            if (!st) return st;

            static const bool disable_fp4_moe = []() {
                const char* e = std::getenv("SI_DISABLE_NVFP4_MOE");
                return e && e[0] == '1';
            }();
            const bool use_fp4_moe = has_fp4_mma_ && !disable_fp4_moe && (p.M >= 64u) &&
                                     ((p.H & 255u) == 0u) && ((p.FF & 63u) == 0u);

            if (p.non_gated) {
                const std::size_t rb = dtype_nbytes(DType::MXFP4, p.H);
                const std::size_t eb = static_cast<std::size_t>(p.FF) * rb;
                if (use_fp4_moe && (p.FF & 127u) == 0u) {
                    const std::size_t x_fp4_b = static_cast<std::size_t>(p.M) * (p.H >> 1u);
                    const std::size_t x_sf_b  = static_cast<std::size_t>(p.M) * (p.H >> 6u) * sizeof(uint32_t);
                    if (!nvfp4_a_ || nvfp4_a_->size_bytes() < x_fp4_b) {
                        auto b = allocate(x_fp4_b, MemDomain::DeviceLocal);
                        if (!b) return b.status();
                        nvfp4_a_ = std::move(*b);
                    }
                    if (!nvfp4_a_sf_ || nvfp4_a_sf_->size_bytes() < x_sf_b) {
                        auto b = allocate(x_sf_b, MemDomain::DeviceLocal);
                        if (!b) return b.status();
                        nvfp4_a_sf_ = std::move(*b);
                    }
                    auto* x_fp4_ptr = static_cast<uint32_t*>(nvfp4_a_->native_handle());
                    auto* x_sf_ptr  = static_cast<uint32_t*>(nvfp4_a_sf_->native_handle());
                    const uint32_t x_blks = p.M * (p.H >> 5u);
                    si::gpu::k_f32_to_mxfp4_rowmajor<<<(x_blks + 255u) / 256u, 256u, 0, stream_->handle()>>>(
                        static_cast<const float*>(x.native_handle()), x_fp4_ptr, x_sf_ptr, p.M, p.H);
                    dim3 grd((p.FF + 63u) / 64u, p.num_experts, 1u);
                    si::gpu::k_moe_grouped_mxfp4_mma_up_relu_sqr<<<grd, 256u, 0, stream_->handle()>>>(
                        x_fp4_ptr, x_sf_ptr, exp_off_ptr, sp_ptr,
                        static_cast<const uint8_t*>(up_exps.native_handle()),
                        act_ptr, p.H, p.FF, p.top_k, rb, eb, p.relu_clamp);
                    st = check_launch();
                    if (!st) return st;

                    const uint32_t a_rows = p.M * p.top_k;
                    const std::size_t a_fp4_b = static_cast<std::size_t>(a_rows) * (p.FF >> 1u);
                    const std::size_t a_sf_b  = static_cast<std::size_t>(a_rows) * (p.FF >> 6u) * sizeof(uint32_t);
                    if (!nvfp4_a_ || nvfp4_a_->size_bytes() < a_fp4_b) {
                        auto b = allocate(a_fp4_b, MemDomain::DeviceLocal);
                        if (!b) return b.status();
                        nvfp4_a_ = std::move(*b);
                    }
                    if (!nvfp4_a_sf_ || nvfp4_a_sf_->size_bytes() < a_sf_b) {
                        auto b = allocate(a_sf_b, MemDomain::DeviceLocal);
                        if (!b) return b.status();
                        nvfp4_a_sf_ = std::move(*b);
                    }
                    auto* a_fp4_ptr = static_cast<uint32_t*>(nvfp4_a_->native_handle());
                    auto* a_sf_ptr  = static_cast<uint32_t*>(nvfp4_a_sf_->native_handle());
                    const uint32_t a_blks = a_rows * (p.FF >> 5u);
                    si::gpu::k_f32_to_mxfp4_rowmajor<<<(a_blks + 255u) / 256u, 256u, 0, stream_->handle()>>>(
                        act_ptr, a_fp4_ptr, a_sf_ptr, a_rows, p.FF);
                    cudaMemsetAsync(out.native_handle(), 0,
                                    static_cast<std::size_t>(p.M) * p.H * sizeof(float),
                                    stream_->handle());
                    const std::size_t drb = dtype_nbytes(DType::MXFP4, p.FF);
                    const std::size_t deb = static_cast<std::size_t>(p.H) * drb;
                    dim3 dgrd((p.H + 63u) / 64u, p.num_experts, 1u);
                    si::gpu::k_moe_grouped_mxfp4_mma_down<<<dgrd, 256u, 0, stream_->handle()>>>(
                        a_fp4_ptr, a_sf_ptr, exp_off_ptr, sp_ptr, top_w,
                        static_cast<const uint8_t*>(down_exps.native_handle()),
                        static_cast<float*>(out.native_handle()),
                        p.H, p.FF, p.top_k, drb, deb);
                    return check_launch();
                }
                dim3 grd((p.FF + 3u) / 4u, p.num_experts, 1u);
                si::gpu::k_moe_grouped_up_relu_sqr_mxfp4<<<grd, 128u, 0, stream_->handle()>>>(
                    x_q8_ptr, exp_off_ptr, sp_ptr,
                    static_cast<const uint8_t*>(up_exps.native_handle()),
                    act_ptr, p.H, p.FF, p.top_k, rb, eb, p.relu_clamp);
            } else {
                bool did_gu = false;
                if (use_fp4_moe) {
                    const std::size_t x_fp4_b = static_cast<std::size_t>(p.M) * (p.H >> 1u);
                    const std::size_t x_sf_b  = static_cast<std::size_t>(p.M) * (p.H >> 6u) * sizeof(uint32_t);
                    if (!nvfp4_a_ || nvfp4_a_->size_bytes() < x_fp4_b) {
                        auto b = allocate(x_fp4_b, MemDomain::DeviceLocal);
                        if (!b) return b.status();
                        nvfp4_a_ = std::move(*b);
                    }
                    if (!nvfp4_a_sf_ || nvfp4_a_sf_->size_bytes() < x_sf_b) {
                        auto b = allocate(x_sf_b, MemDomain::DeviceLocal);
                        if (!b) return b.status();
                        nvfp4_a_sf_ = std::move(*b);
                    }
                    auto* x_fp4_ptr = static_cast<uint32_t*>(nvfp4_a_->native_handle());
                    auto* x_sf_ptr  = static_cast<uint32_t*>(nvfp4_a_sf_->native_handle());
                    const uint32_t x_blks = p.M * (p.H >> 4u);
                    si::gpu::k_f32_to_nvfp4_rowmajor<<<(x_blks + 255u) / 256u, 256u, 0, stream_->handle()>>>(
                        static_cast<const float*>(x.native_handle()), x_fp4_ptr, x_sf_ptr, p.M, p.H);
                    did_gu = si::gpu::launch_moe_grouped_nvfp4_mma_gate_up(
                        p.gate_dtype, p.up_dtype, stream_->handle(),
                        x_fp4_ptr, x_sf_ptr, exp_off_ptr, sp_ptr,
                        static_cast<const uint8_t*>(gate_exps.native_handle()),
                        static_cast<const uint8_t*>(up_exps.native_handle()),
                        act_ptr, p.num_experts, p.H, p.FF, p.top_k, p.gelu);
                }
                if (!did_gu && has_int8_mma_ && p.M >= 64u) {
                    did_gu = si::gpu::launch_moe_grouped_int8_mma_gate_up(
                        p.gate_dtype, p.up_dtype, stream_->handle(),
                        x_q8_ptr, exp_off_ptr, sp_ptr,
                        static_cast<const uint8_t*>(gate_exps.native_handle()),
                        static_cast<const uint8_t*>(up_exps.native_handle()),
                        act_ptr, p.num_experts, p.H, p.FF, p.top_k, p.gelu);
                }
                if (!did_gu && p.gate_dtype == p.up_dtype) {
                    did_gu = si::gpu::launch_moe_grouped_gate_up_act(
                        p.gate_dtype, stream_->handle(), x_q8_ptr, exp_off_ptr, sp_ptr,
                        static_cast<const uint8_t*>(gate_exps.native_handle()),
                        static_cast<const uint8_t*>(up_exps.native_handle()),
                        act_ptr, p.num_experts, p.H, p.FF, p.top_k, p.gelu);
                }
                if (!did_gu && p.H == 2048u && p.gate_dtype == DType::IQ3_XXS && p.up_dtype == DType::IQ4_XS) {
                    const std::size_t g_rb = dtype_nbytes(DType::IQ3_XXS, 2048u);
                    const std::size_t g_eb = static_cast<std::size_t>(p.FF) * g_rb;
                    const std::size_t u_rb = dtype_nbytes(DType::IQ4_XS, 2048u);
                    const std::size_t u_eb = static_cast<std::size_t>(p.FF) * u_rb;
                    dim3 grd((p.FF + 7u) / 8u, p.num_experts, 1u);
                    si::gpu::k_moe_grouped_gate_up_mixed_h2048<RAD_GG_IQ3_XXS, RAD_GG_IQ4_XS>
                        <<<grd, 256u, 0, stream_->handle()>>>(
                            x_q8_ptr, exp_off_ptr, sp_ptr,
                            static_cast<const uint8_t*>(gate_exps.native_handle()),
                            static_cast<const uint8_t*>(up_exps.native_handle()),
                            act_ptr, p.FF, p.top_k, g_rb, g_eb, u_rb, u_eb, p.gelu ? 1u : 0u);
                    did_gu = true;
                }
                if (!did_gu) {
                    if (!moe_gate_tmp_ || moe_gate_tmp_->size_bytes() < act_bytes) {
                        auto b = allocate(act_bytes, MemDomain::DeviceLocal);
                        if (!b) return b.status();
                        moe_gate_tmp_ = std::move(*b);
                    }
                    auto* g_ptr = static_cast<float*>(moe_gate_tmp_->native_handle());
                    if (!si::gpu::launch_moe_grouped_single_proj(
                            p.gate_dtype, stream_->handle(), x_q8_ptr, exp_off_ptr, sp_ptr,
                            static_cast<const uint8_t*>(gate_exps.native_handle()),
                            g_ptr, nullptr, p.num_experts, p.H, p.FF, p.top_k, false, false)) {
                        return Status::unimplemented("cuda grouped MoE unsupported gate dtype");
                    }
                    st = check_launch();
                    if (!st) return st;
                    if (!si::gpu::launch_moe_grouped_single_proj(
                            p.up_dtype, stream_->handle(), x_q8_ptr, exp_off_ptr, sp_ptr,
                            static_cast<const uint8_t*>(up_exps.native_handle()),
                            act_ptr, g_ptr, p.num_experts, p.H, p.FF, p.top_k, true, p.gelu)) {
                        return Status::unimplemented("cuda grouped MoE unsupported up dtype");
                    }
                }
            }
            st = check_launch();
            if (!st) return st;

            if (use_fp4_moe && p.FF <= 512u && p.down_dtype != DType::MXFP4) {
                const uint32_t a_rows = p.M * p.top_k;
                const std::size_t a_fp4_b = static_cast<std::size_t>(a_rows) * (p.FF >> 1u);
                const std::size_t a_sf_b  = static_cast<std::size_t>(a_rows) * (p.FF >> 6u) * sizeof(uint32_t);
                if (!nvfp4_a_ || nvfp4_a_->size_bytes() < a_fp4_b) {
                    auto b = allocate(a_fp4_b, MemDomain::DeviceLocal);
                    if (!b) return b.status();
                    nvfp4_a_ = std::move(*b);
                }
                if (!nvfp4_a_sf_ || nvfp4_a_sf_->size_bytes() < a_sf_b) {
                    auto b = allocate(a_sf_b, MemDomain::DeviceLocal);
                    if (!b) return b.status();
                    nvfp4_a_sf_ = std::move(*b);
                }
                auto* a_fp4_ptr = static_cast<uint32_t*>(nvfp4_a_->native_handle());
                auto* a_sf_ptr  = static_cast<uint32_t*>(nvfp4_a_sf_->native_handle());
                const uint32_t a_blks = a_rows * (p.FF >> 4u);
                si::gpu::k_f32_to_nvfp4_rowmajor<<<(a_blks + 255u) / 256u, 256u, 0, stream_->handle()>>>(
                    act_ptr, a_fp4_ptr, a_sf_ptr, a_rows, p.FF);
                cudaMemsetAsync(out.native_handle(), 0,
                                static_cast<std::size_t>(p.M) * p.H * sizeof(float),
                                stream_->handle());
                if (si::gpu::launch_moe_grouped_nvfp4_mma_down(
                        p.down_dtype, stream_->handle(), a_fp4_ptr, a_sf_ptr, exp_off_ptr, sp_ptr, top_w,
                        static_cast<const uint8_t*>(down_exps.native_handle()),
                        static_cast<float*>(out.native_handle()),
                        p.num_experts, p.H, p.FF, p.top_k)) {
                    return check_launch();
                }
            }

            const uint32_t slabs = p.M * p.top_k * (p.FF >> 5u);
            const std::size_t q8_b = static_cast<std::size_t>(slabs) * sizeof(RadGgmlQ8_1);
            if (!moe_q8_act_ || moe_q8_act_->size_bytes() < q8_b) {
                auto b = allocate(q8_b, MemDomain::DeviceLocal);
                if (!b) return b.status();
                moe_q8_act_ = std::move(*b);
            }
            auto* act_q8_ptr = static_cast<RadGgmlQ8_1*>(moe_q8_act_->native_handle());
            si::gpu::k_quantize_q8_1<<<(slabs + 3u) / 4u, 128u, 0, stream_->handle()>>>(
                act_ptr, act_q8_ptr, slabs);
            st = check_launch();
            if (!st) return st;

            cudaMemsetAsync(out.native_handle(), 0,
                            static_cast<std::size_t>(p.M) * p.H * sizeof(float),
                            stream_->handle());
            const bool did_imma_dn = (has_int8_mma_ && p.M >= 64u) &&
                si::gpu::launch_moe_grouped_int8_mma_down(
                    p.down_dtype, stream_->handle(), act_q8_ptr, exp_off_ptr, sp_ptr, top_w,
                    static_cast<const uint8_t*>(down_exps.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.num_experts, p.H, p.FF, p.top_k);
            if (!did_imma_dn && !si::gpu::launch_moe_grouped_down_scatter(
                    p.down_dtype, stream_->handle(), act_q8_ptr, exp_off_ptr, sp_ptr, top_w,
                    static_cast<const uint8_t*>(down_exps.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.num_experts, p.H, p.FF, p.top_k)) {
                return Status::unimplemented("cuda grouped MoE unsupported down dtype");
            }
            return check_launch();
        }

        RadGgmlQ8_1* act_q8_ptr = nullptr;
        if (uses_q8_1(p.down_dtype, d_rad) && (p.FF & 31u) == 0u) {
            const uint32_t slabs = p.M * p.top_k * (p.FF >> 5u);
            const std::size_t q8_b = static_cast<std::size_t>(slabs) * sizeof(RadGgmlQ8_1);
            if (!moe_q8_act_ || moe_q8_act_->size_bytes() < q8_b) {
                auto b = allocate(q8_b, MemDomain::DeviceLocal);
                if (b) moe_q8_act_ = std::move(*b);
            }
            if (moe_q8_act_) act_q8_ptr = static_cast<RadGgmlQ8_1*>(moe_q8_act_->native_handle());
        }

        if (p.non_gated) {
            if (!si::gpu::launch_moe_up_relu_sqr(p.up_dtype, stream_->handle(),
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
            if (!moe_gate_tmp_ || moe_gate_tmp_->size_bytes() < act_bytes) {
                auto b = allocate(act_bytes, MemDomain::DeviceLocal);
                if (!b) return b.status();
                moe_gate_tmp_ = std::move(*b);
            }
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

        if (act_q8_ptr) {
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

        if (want_shexp && x_q8_ptr) {
            const std::size_t sa_bytes = static_cast<std::size_t>(p.shexp_ff) * sizeof(float);
            if (!shexp_act_ || shexp_act_->size_bytes() < sa_bytes) {
                auto b = allocate(sa_bytes, MemDomain::DeviceLocal);
                if (!b) return b.status();
                shexp_act_ = std::move(*b);
            }
            if (!shexp_scale_) {
                auto b = allocate(64u, MemDomain::DeviceLocal);
                if (!b) return b.status();
                shexp_scale_ = std::move(*b);
            }
            auto* sa_ptr = static_cast<float*>(shexp_act_->native_handle());
            auto* sc_ptr = static_cast<float*>(shexp_scale_->native_handle());
            const std::size_t gu_rb = dtype_nbytes(DType::Q8_0, p.H);
            const std::size_t dn_rb = dtype_nbytes(DType::Q8_0, p.shexp_ff);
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
        return Status::ok();
    }

    bool supports_decode_graph() const noexcept override {
        return d_pos_ != nullptr && h_pos_pinned_ != nullptr;
    }

    Status begin_decode_graph_capture(uint32_t pos_offset) override {
        if (prof_ops_) return Status::unimplemented("disabled during SI_PROFILE_CUDA_OPS");
        if (!supports_decode_graph()) return Status::unimplemented("CUDA decode graph unavailable");
        cudaSetDevice(dev_id_);
        invalidate_decode_graph();
        // Ensure prior work finishes cleanly before beginning capture on stream_
        Status st = stream_->synchronize();
        if (!st) return st;
        const uint32_t slot = pos_slot_++ & (kH2DRingSlots - 1u);
        h_pos_pinned_[slot] = pos_offset;
        cudaError_t e = cudaMemcpyAsync(d_pos_, &h_pos_pinned_[slot], sizeof(uint32_t),
                                        cudaMemcpyHostToDevice, stream_->handle());
        if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
        e = cudaStreamBeginCapture(stream_->handle(), cudaStreamCaptureModeThreadLocal);
        if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
        capturing_graph_ = true;
        return Status::ok();
    }

    Status end_decode_graph_capture() override {
        if (!capturing_graph_) return Status::invalid_argument("not capturing decode graph");
        cudaSetDevice(dev_id_);
        capturing_graph_ = false;
        cudaGraph_t graph = nullptr;
        cudaError_t e = cudaStreamEndCapture(stream_->handle(), &graph);
        if (e != cudaSuccess || !graph) {
            if (graph) cudaGraphDestroy(graph);
            return Status::device_error(e != cudaSuccess ? cuda_err_str(e) : "empty CUDA graph");
        }
        e = cudaGraphInstantiate(&decode_graph_exec_, graph, 0);
        cudaGraphDestroy(graph);
        if (e != cudaSuccess || !decode_graph_exec_) {
            decode_graph_exec_ = nullptr;
            return Status::device_error(cuda_err_str(e));
        }
        return Status::ok();
    }

    Status launch_decode_graph(uint32_t pos_offset) override {
        if (!decode_graph_exec_) return Status::invalid_argument("no captured decode graph");
        cudaSetDevice(dev_id_);
        const uint32_t slot = pos_slot_++ & (kH2DRingSlots - 1u);
        h_pos_pinned_[slot] = pos_offset;
        cudaError_t e = cudaMemcpyAsync(d_pos_, &h_pos_pinned_[slot], sizeof(uint32_t),
                                        cudaMemcpyHostToDevice, stream_->handle());
        if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
        e = cudaGraphLaunch(decode_graph_exec_, stream_->handle());
        return e == cudaSuccess ? Status::ok() : Status::device_error(cuda_err_str(e));
    }

    void invalidate_decode_graph() noexcept override {
        if (capturing_graph_) {
            cudaSetDevice(dev_id_);
            cudaGraph_t g = nullptr;
            (void)cudaStreamEndCapture(stream_->handle(), &g);
            if (g) cudaGraphDestroy(g);
            capturing_graph_ = false;
        }
        if (decode_graph_exec_) {
            cudaSetDevice(dev_id_);
            (void)cudaGraphExecDestroy(decode_graph_exec_);
            decode_graph_exec_ = nullptr;
        }
    }

    StatusOr<int32_t> op_argmax(Stream&, const Buffer& x, uint32_t count) override {
        if (count == 0 || !d_argmax_val_ || !d_argmax_idx_ || !d_argmax_out_ || !h_argmax_pinned_) {
            return Status::unimplemented("cuda op_argmax unavailable");
        }
        cudaSetDevice(dev_id_);
        const uint32_t blocks = std::min<uint32_t>(128u, (count + 255u) / 256u);
        k_argmax_stage1<<<blocks, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()), d_argmax_val_, d_argmax_idx_, count);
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

private:
    static constexpr std::size_t kPinnedH2DBytes = 64u * 1024u;
    static constexpr std::size_t kLargePinnedH2DBytes = 2u * 1024u * 1024u;
    static constexpr uint32_t kH2DRingSlots = 8u;
    static constexpr std::size_t kPinnedD2HBytes = 1024u * 1024u;
    int dev_id_ = 0;
    bool has_tensor_cores_ = false;
    bool has_int8_mma_ = false;
    bool has_fp4_tc_ = false;
    bool has_fp4_mma_ = false;
    bool has_coop_launch_ = false;
    uint32_t num_sms_ = 0u;
    uint32_t gdn_coop_grd_ = 0u;
    cublasHandle_t cublas_ = nullptr;
    cublasLtHandle_t cublaslt_ = nullptr;
    bool use_mem_pool_ = false;
    void* pinned_h2d_ = nullptr;
    cudaEvent_t h2d_ev_[kH2DRingSlots]{};
    bool h2d_in_flight_[kH2DRingSlots]{};
    uint32_t h2d_slot_ = 0u;
    void* large_pinned_h2d_ = nullptr;
    cudaEvent_t large_h2d_ev_[kH2DRingSlots]{};
    bool large_h2d_in_flight_[kH2DRingSlots]{};
    uint32_t large_h2d_slot_ = 0u;
    void* pinned_d2h_ = nullptr;
    DeviceInfo info_{};
    std::unique_ptr<CudaStream> stream_;
    BufferPtr q8_act_;
    BufferPtr splitk_po_;
    BufferPtr splitk_ml_;
    BufferPtr gdn_conv_out_;
    BufferPtr gdn_c16_ws_;
    BufferPtr moe_top_ids_;
    BufferPtr moe_top_w_;
    BufferPtr moe_gate_tmp_;
    BufferPtr moe_act_;
    BufferPtr moe_q8_act_;
    BufferPtr moe_exp_off_;
    BufferPtr moe_sorted_pair_;
    BufferPtr hc_n_;
    BufferPtr hc_lo_;
    BufferPtr hc_lo_inj_;
    BufferPtr hc_gate_;
    BufferPtr cublas_a_f16_;
    BufferPtr cublas_b_f16_;
    BufferPtr nvfp4_a_;
    BufferPtr nvfp4_a_sf_;
    BufferPtr nvfp4_b_;
    BufferPtr nvfp4_b_sf_;
    BufferPtr nvfp4_c_pad_;
    BufferPtr cublaslt_ws_;
    std::unordered_map<uint64_t, cublasLtMatmulAlgo_t> nvfp4_algo_cache_;
    BufferPtr shexp_act_;
    BufferPtr shexp_scale_;
    BufferPtr ple_gv_;
    BufferPtr ple_gvn_;
    cudaGraphExec_t decode_graph_exec_ = nullptr;
    bool capturing_graph_ = false;
    uint32_t* d_pos_ = nullptr;
    uint32_t* h_pos_pinned_ = nullptr;
    uint32_t pos_slot_ = 0u;
    float* d_argmax_val_ = nullptr;
    int32_t* d_argmax_idx_ = nullptr;
    int32_t* d_argmax_out_ = nullptr;
    int32_t* h_argmax_pinned_ = nullptr;
    static constexpr uint32_t kMaxProfRecs = 1024u;
    bool prof_ops_ = []() {
        const char* v = std::getenv("SI_PROFILE_CUDA_OPS");
        return v && v[0] == '1';
    }();
    std::vector<ProfRec> prof_recs_;
    uint32_t prof_count_ = 0u;
    uint32_t prof_tokens_ = 0u;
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
