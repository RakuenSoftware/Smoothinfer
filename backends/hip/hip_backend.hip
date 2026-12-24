#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "smoothinfer/hal.h"
#include "../common/ggml_gpu_kernels.h"

namespace si::hip {

namespace {

std::string hip_err_str(hipError_t e) {
    return std::string(hipGetErrorName(e)) + ": " + hipGetErrorString(e);
}

std::string clean_gcn_arch(const char* raw) {
    if (!raw || !raw[0]) return "amdgpu";
    std::string s(raw);
    if (auto colon = s.find(':'); colon != std::string::npos) {
        s.resize(colon);
    }
    return s;
}

// ============================================================================
// Wave32/Wave64-agnostic AMD HIP Kernels (gfx906 MI50, gfx1100 7900XTX, gfx1103 780M, gfx120x)
// ============================================================================

__device__ __forceinline__ float dev_f16_to_f32(uint16_t h) {
    __half hv;
    std::memcpy(&hv, &h, sizeof(hv));
    return __half2float(hv);
}

__device__ __forceinline__ float dev_bf16_to_f32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    return __uint_as_float(bits);
}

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
    __shared__ float s_sum[256];
    const uint32_t tid = threadIdx.x;
    const uint32_t base = row * cols;

    float partial = 0.0f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        const float v = x[base + c];
        partial = fmaf(v, v, partial);
    }
    s_sum[tid] = partial;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_sum[0] / static_cast<float>(cols) + eps);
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

// b_dtype: 1=F16, 2=BF16, 3=Q8_0, 4=Q4_0
__global__ void k_gemm_quant(const float* A, const uint8_t* B, float* C,
                             uint32_t M, uint32_t N, uint32_t K,
                             uint32_t b_dtype, float alpha, float beta) {
    const uint32_t col = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (row >= M || col >= N) return;

    __shared__ float s_sum[64];
    const uint32_t tid = threadIdx.x;
    const float* a_row = A + static_cast<std::size_t>(row) * K;
    float acc = 0.0f;

    if (b_dtype == 1u) {
        const auto* b_row = reinterpret_cast<const uint16_t*>(B) + static_cast<std::size_t>(col) * K;
        for (uint32_t k = tid; k < K; k += blockDim.x) {
            acc = fmaf(a_row[k], dev_f16_to_f32(b_row[k]), acc);
        }
    } else if (b_dtype == 2u) {
        const auto* b_row = reinterpret_cast<const uint16_t*>(B) + static_cast<std::size_t>(col) * K;
        for (uint32_t k = tid; k < K; k += blockDim.x) {
            acc = fmaf(a_row[k], dev_bf16_to_f32(b_row[k]), acc);
        }
    } else if (b_dtype == 3u) {
        const uint32_t nb = K / 32u;
        const uint8_t* b_row = B + static_cast<std::size_t>(col) * nb * 34u;
        for (uint32_t blk = tid; blk < nb; blk += blockDim.x) {
            const uint8_t* bp = b_row + blk * 34u;
            const uint16_t dh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
            const float d = dev_f16_to_f32(dh);
            const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
            const float* ab = a_row + blk * 32u;
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 32; ++j) s = fmaf(ab[j], static_cast<float>(qs[j]), s);
            acc = fmaf(s, d, acc);
        }
    } else if (b_dtype == 4u) {
        const uint32_t nb = K / 32u;
        const uint8_t* b_row = B + static_cast<std::size_t>(col) * nb * 18u;
        for (uint32_t blk = tid; blk < nb; blk += blockDim.x) {
            const uint8_t* bp = b_row + blk * 18u;
            const uint16_t dh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
            const float d = dev_f16_to_f32(dh);
            const uint8_t* qs = bp + 2;
            const float* ab = a_row + blk * 32u;
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint8_t v = qs[j];
                s = fmaf(ab[j], static_cast<float>(static_cast<int>(v & 0xFu) - 8), s);
                s = fmaf(ab[j + 16], static_cast<float>(static_cast<int>(v >> 4) - 8), s);
            }
            acc = fmaf(s, d, acc);
        }
    }

    s_sum[tid] = acc;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        const uint32_t out_idx = row * N + col;
        float val = alpha * s_sum[0];
        if (beta != 0.0f) val += beta * C[out_idx];
        C[out_idx] = val;
    }
}

__global__ void k_embedding(const uint8_t* table, const int32_t* ids, float* out,
                            uint32_t tokens, uint32_t hidden_dim, uint32_t vocab_size,
                            uint32_t w_dtype, float scale) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tokens * hidden_dim) return;
    const uint32_t t = idx / hidden_dim;
    const uint32_t d = idx % hidden_dim;
    const int32_t tid = ids[t];
    if (tid < 0 || static_cast<uint32_t>(tid) >= vocab_size) {
        out[idx] = 0.0f;
        return;
    }
    const uint32_t ut = static_cast<uint32_t>(tid);
    float val = 0.0f;
    if (w_dtype == 0u) {
        val = reinterpret_cast<const float*>(table)[ut * hidden_dim + d];
    } else if (w_dtype == 1u) {
        val = dev_f16_to_f32(reinterpret_cast<const uint16_t*>(table)[ut * hidden_dim + d]);
    } else if (w_dtype == 2u) {
        val = dev_bf16_to_f32(reinterpret_cast<const uint16_t*>(table)[ut * hidden_dim + d]);
    } else if (w_dtype == 3u) {
        const uint32_t nb = hidden_dim / 32u;
        const uint8_t* bp = table + (static_cast<std::size_t>(ut) * nb + (d / 32u)) * 34u;
        const uint16_t dh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
        val = static_cast<float>(reinterpret_cast<const int8_t*>(bp + 2)[d % 32u]) * dev_f16_to_f32(dh);
    } else if (w_dtype == 4u) {
        const uint32_t nb = hidden_dim / 32u;
        const uint8_t* bp = table + (static_cast<std::size_t>(ut) * nb + (d / 32u)) * 18u;
        const uint16_t dh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
        const uint32_t j = d % 32u;
        const uint8_t packed = bp[2 + (j & 15u)];
        const int q = (j < 16u) ? (static_cast<int>(packed & 0xFu) - 8) : (static_cast<int>(packed >> 4) - 8);
        val = static_cast<float>(q) * dev_f16_to_f32(dh);
    }
    out[idx] = val * scale;
}

__global__ void k_attention(const float* Q, const float* K, const float* V, float* O,
                            uint32_t seq_q, uint32_t seq_kv, uint32_t n_heads,
                            uint32_t n_kv_heads, uint32_t head_dim, uint32_t pos_offset,
                            float scale, uint32_t causal, uint32_t sliding_window,
                            float logit_softcap) {
    const uint32_t work = blockIdx.x;
    if (work >= seq_q * n_heads) return;

    __shared__ float s_dot[64];
    const uint32_t tid = threadIdx.x;
    const uint32_t tq = work / n_heads;
    const uint32_t h = work % n_heads;
    const uint32_t kv_h = h / (n_heads / n_kv_heads);
    const uint32_t q_base = (tq * n_heads + h) * head_dim;
    const uint32_t max_kv = causal ? min(seq_kv, pos_offset + tq + 1u) : seq_kv;
    const uint32_t min_kv = (sliding_window > 0u && max_kv > sliding_window) ? (max_kv - sliding_window) : 0u;

    float q_reg[8];
    float o_acc[8];
    #pragma unroll
    for (uint32_t s = 0; s < 8; ++s) {
        const uint32_t d = tid + s * 64u;
        q_reg[s] = (d < head_dim) ? Q[q_base + d] : 0.0f;
        o_acc[s] = 0.0f;
    }

    float m_run = -3.402823466e+38f;
    float l_run = 0.0f;

    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        const uint32_t kv_base = (tk * n_kv_heads + kv_h) * head_dim;
        float partial = 0.0f;
        #pragma unroll
        for (uint32_t s = 0; s < 8; ++s) {
            const uint32_t d = tid + s * 64u;
            if (d < head_dim) partial = fmaf(q_reg[s], K[kv_base + d], partial);
        }
        s_dot[tid] = partial;
        __syncthreads();
        for (uint32_t st = 32u; st > 0; st >>= 1) {
            if (tid < st) s_dot[tid] += s_dot[tid + st];
            __syncthreads();
        }
        float score = s_dot[0] * scale;
        if (logit_softcap > 0.0f) score = logit_softcap * tanhf(score / logit_softcap);
        const float m_new = fmaxf(m_run, score);
        const float alpha = expf(m_run - m_new);
        const float p = expf(score - m_new);
        l_run = l_run * alpha + p;
        #pragma unroll
        for (uint32_t s = 0; s < 8; ++s) {
            const uint32_t d = tid + s * 64u;
            if (d < head_dim) o_acc[s] = fmaf(o_acc[s], alpha, p * V[kv_base + d]);
        }
        m_run = m_new;
        __syncthreads();
    }

    const float inv_l = l_run > 0.0f ? (1.0f / l_run) : 0.0f;
    #pragma unroll
    for (uint32_t s = 0; s < 8; ++s) {
        const uint32_t d = tid + s * 64u;
        if (d < head_dim) O[q_base + d] = o_acc[s] * inv_l;
    }
}

// ============================================================================
// HAL Device / Buffer / Stream implementation
// ============================================================================

class HipDevice;

class HipBuffer final : public Buffer {
public:
    HipBuffer(HipDevice& dev, int dev_id, void* ptr, std::size_t size, MemDomain dom, bool host_visible)
        : dev_(dev), dev_id_(dev_id), ptr_(ptr), size_(size), domain_(dom), host_visible_(host_visible) {}

    ~HipBuffer() override {
        if (!ptr_) return;
        (void)hipSetDevice(dev_id_);
        if (domain_ == MemDomain::HostPinned) {
            (void)hipHostFree(ptr_);
        } else {
            (void)hipFree(ptr_);
        }
    }

    Device& device() const noexcept override;
    std::size_t size_bytes() const noexcept override { return size_; }
    MemDomain domain() const noexcept override { return domain_; }
    void* host_ptr() const noexcept override { return host_visible_ ? ptr_ : nullptr; }
    void* native_handle() const noexcept override { return ptr_; }
    int hip_dev_id() const noexcept { return dev_id_; }

private:
    HipDevice& dev_;
    int dev_id_ = 0;
    void* ptr_ = nullptr;
    std::size_t size_ = 0;
    MemDomain domain_ = MemDomain::DeviceLocal;
    bool host_visible_ = false;
};

class HipStream final : public Stream {
public:
    HipStream(HipDevice& dev, int dev_id, hipStream_t stream)
        : dev_(dev), dev_id_(dev_id), stream_(stream) {}
    ~HipStream() override {
        if (stream_) {
            (void)hipSetDevice(dev_id_);
            (void)hipStreamDestroy(stream_);
        }
    }
    Device& device() const noexcept override;
    hipStream_t handle() const noexcept { return stream_; }
    Status synchronize() override {
        (void)hipSetDevice(dev_id_);
        hipError_t e = hipStreamSynchronize(stream_);
        return e == hipSuccess ? Status::ok() : Status::device_error(hip_err_str(e));
    }

private:
    HipDevice& dev_;
    int dev_id_ = 0;
    hipStream_t stream_ = nullptr;
};

class HipDevice final : public Device {
public:
    explicit HipDevice(int dev_id) : dev_id_(dev_id) {}

    Status init() {
        hipError_t e = hipSetDevice(dev_id_);
        if (e != hipSuccess) return Status::device_error(hip_err_str(e));

        hipDeviceProp_t prop{};
        if ((e = hipGetDeviceProperties(&prop, dev_id_)) != hipSuccess) {
            return Status::device_error(hip_err_str(e));
        }
        hipStream_t s = nullptr;
        if ((e = hipStreamCreateWithFlags(&s, hipStreamNonBlocking)) != hipSuccess) {
            return Status::device_error(hip_err_str(e));
        }
        stream_ = std::make_unique<HipStream>(*this, dev_id_, s);

        std::size_t mem_free = 0, mem_total = prop.totalGlobalMem;
        (void)hipMemGetInfo(&mem_free, &mem_total);

        info_.id = "hip:" + std::to_string(dev_id_);
        info_.backend_name = "hip";
        info_.name = prop.name;
        info_.vendor = "AMD";
        info_.arch = clean_gcn_arch(prop.gcnArchName);
        info_.kind = prop.integrated ? DeviceKind::IntegratedGpu : DeviceKind::DiscreteGpu;
        info_.device_index = static_cast<uint32_t>(dev_id_);
        info_.mem_total_bytes = mem_total;
        info_.mem_avail_bytes = mem_free;
        info_.unified_memory = prop.integrated != 0;
        info_.supports_dmabuf = false;
        info_.coherent_host_group_id = info_.unified_memory ? 1u : 0u;
        info_.compute_units = static_cast<uint32_t>(prop.multiProcessorCount);
        info_.clock_mhz = static_cast<uint32_t>(prop.clockRate / 1000);
        info_.supported_ops = OpBit::CoreM0 | OpBit::MoeRoute;
        info_.supported_quants = QuantBit::F32 | QuantBit::F16 | QuantBit::BF16 |
                                 QuantBit::FP8_E4M3 | QuantBit::Q8_0 | QuantBit::Q4_0 |
                                 QuantBit::Q4_K | QuantBit::Q5_K | QuantBit::Q6_K |
                                 QuantBit::MXFP4;

        char extra[256];
        std::snprintf(extra, sizeof(extra), "gcn=%s wave=%d cus=%d integrated=%d",
                      prop.gcnArchName, prop.warpSize, prop.multiProcessorCount, prop.integrated);
        info_.extra_info = extra;
        return Status::ok();
    }

    const DeviceInfo& info() const noexcept override { return info_; }
    DeviceInfo& mutable_info() noexcept override { return info_; }

    StatusOr<BufferPtr> allocate(std::size_t bytes, MemDomain domain) override {
        if (bytes == 0) bytes = 64;
        (void)hipSetDevice(dev_id_);
        void* ptr = nullptr;
        bool host_vis = false;
        hipError_t e = hipSuccess;
        if (domain == MemDomain::HostPinned) {
            e = hipHostMalloc(&ptr, bytes);
            host_vis = true;
        } else if (domain == MemDomain::UnifiedShared || info_.unified_memory) {
            e = hipMallocManaged(&ptr, bytes);
            host_vis = true;
        } else {
            e = hipMalloc(&ptr, bytes);
        }
        if (e != hipSuccess) return Status::out_of_memory(hip_err_str(e));
        return BufferPtr(std::make_shared<HipBuffer>(*this, dev_id_, ptr, bytes, domain, host_vis));
    }

    Status copy_to_device(Buffer& dst, std::size_t dst_offset,
                          const void* src, std::size_t bytes) override {
        if (dst_offset + bytes > dst.size_bytes()) return Status::invalid_argument("hip copy_to_device OOB");
        if (bytes == 0) return Status::ok();
        (void)hipSetDevice(dev_id_);
        auto* dst_ptr = static_cast<uint8_t*>(dst.native_handle()) + dst_offset;
        hipError_t e = hipMemcpyAsync(dst_ptr, src, bytes, hipMemcpyHostToDevice, stream_->handle());
        if (e != hipSuccess) return Status::device_error(hip_err_str(e));
        return stream_->synchronize();
    }

    Status copy_from_device(void* dst, const Buffer& src, std::size_t src_offset,
                            std::size_t bytes) override {
        if (src_offset + bytes > src.size_bytes()) return Status::invalid_argument("hip copy_from_device OOB");
        if (bytes == 0) return Status::ok();
        (void)hipSetDevice(dev_id_);
        const auto* src_ptr = static_cast<const uint8_t*>(src.native_handle()) + src_offset;
        hipError_t e = hipMemcpyAsync(dst, src_ptr, bytes, hipMemcpyDeviceToHost, stream_->handle());
        if (e != hipSuccess) return Status::device_error(hip_err_str(e));
        return stream_->synchronize();
    }

    bool can_access_peer(const Device& other) const noexcept override {
        if (other.info().backend_name != "hip") return false;
        const auto* peer = dynamic_cast<const HipDevice*>(&other);
        if (!peer || peer->dev_id_ == dev_id_) return false;
        int can = 0;
        return hipDeviceCanAccessPeer(&can, dev_id_, peer->dev_id_) == hipSuccess && can != 0;
    }

    Status copy_from_peer(Buffer& dst, std::size_t dst_offset,
                          const Buffer& src, std::size_t src_offset,
                          std::size_t bytes) override {
        const auto* src_hb = dynamic_cast<const HipBuffer*>(&src);
        if (!src_hb) return Status::invalid_argument("Non-HIP source buffer in copy_from_peer");
        (void)hipSetDevice(dev_id_);
        (void)hipDeviceEnablePeerAccess(src_hb->hip_dev_id(), 0);
        hipError_t e = hipMemcpyPeerAsync(
            static_cast<uint8_t*>(dst.native_handle()) + dst_offset, dev_id_,
            static_cast<const uint8_t*>(src.native_handle()) + src_offset, src_hb->hip_dev_id(),
            bytes, stream_->handle());
        if (e != hipSuccess) return Status::device_error(hip_err_str(e));
        return stream_->synchronize();
    }

    Status copy_buffer(Stream&, const Buffer& src, std::size_t src_offset,
                       Buffer& dst, std::size_t dst_offset, std::size_t bytes) override {
        if (src_offset + bytes > src.size_bytes() || dst_offset + bytes > dst.size_bytes()) {
            return Status::invalid_argument("hip copy_buffer OOB");
        }
        if (bytes == 0) return Status::ok();
        (void)hipSetDevice(dev_id_);
        hipError_t e = hipMemcpyAsync(
            static_cast<uint8_t*>(dst.native_handle()) + dst_offset,
            static_cast<const uint8_t*>(src.native_handle()) + src_offset,
            bytes, hipMemcpyDeviceToDevice, stream_->handle());
        return e == hipSuccess ? Status::ok() : Status::device_error(hip_err_str(e));
    }

    Stream& default_stream() noexcept override { return *stream_; }
    Status synchronize() override { return stream_->synchronize(); }

    static uint32_t dtype_code(DType dt) noexcept {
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
            default:              return 0xFFFFFFFFu;
        }
    }

    Status check_launch() {
        hipError_t e = hipGetLastError();
        return e == hipSuccess ? Status::ok() : Status::device_error(hip_err_str(e));
    }

    Status op_add(Stream&, const Buffer& a, const Buffer& b, Buffer& y, const AddParams& p) override {
        if (p.count == 0) return Status::ok();
        (void)hipSetDevice(dev_id_);
        hipLaunchKernelGGL(k_add, dim3((p.count + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(a.native_handle()),
                           static_cast<const float*>(b.native_handle()),
                           static_cast<float*>(y.native_handle()), p.count);
        return check_launch();
    }

    Status op_silu_mul(Stream&, const Buffer& gate, const Buffer& up, Buffer& y, const SiluMulParams& p) override {
        if (p.count == 0) return Status::ok();
        (void)hipSetDevice(dev_id_);
        hipLaunchKernelGGL(k_silu_mul, dim3((p.count + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(gate.native_handle()),
                           static_cast<const float*>(up.native_handle()),
                           static_cast<float*>(y.native_handle()), p.count, p.gelu ? 1u : 0u);
        return check_launch();
    }

    Status op_scale_add(Stream&, const Buffer& x, Buffer& y, const ScaleAddParams& p) override {
        if (p.count == 0) return Status::ok();
        (void)hipSetDevice(dev_id_);
        hipLaunchKernelGGL(k_scale_add, dim3((p.count + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(x.native_handle()),
                           static_cast<float*>(y.native_handle()), p.count, p.scale);
        return check_launch();
    }

    Status op_bias_add(Stream&, const Buffer& bias, Buffer& y, const BiasAddParams& p) override {
        const uint32_t total = p.rows * p.cols;
        if (total == 0) return Status::ok();
        (void)hipSetDevice(dev_id_);
        hipLaunchKernelGGL(k_bias_add, dim3((total + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(bias.native_handle()),
                           static_cast<float*>(y.native_handle()), total, p.cols);
        return check_launch();
    }

    Status op_rmsnorm(Stream&, const Buffer& x, const Buffer& w, Buffer& y, const RmsNormParams& p) override {
        if (p.rows == 0 || p.cols == 0) return Status::ok();
        (void)hipSetDevice(dev_id_);
        hipLaunchKernelGGL(k_rmsnorm, dim3(p.rows), dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(x.native_handle()),
                           static_cast<const float*>(w.native_handle()),
                           static_cast<float*>(y.native_handle()), p.rows, p.cols, p.eps, p.add_one ? 1u : 0u);
        return check_launch();
    }

    Status op_softmax(Stream&, const Buffer& x, Buffer& y, const SoftmaxParams& p) override {
        if (p.rows == 0 || p.cols == 0) return Status::ok();
        (void)hipSetDevice(dev_id_);
        hipLaunchKernelGGL(k_softmax, dim3(p.rows), dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(x.native_handle()),
                           static_cast<float*>(y.native_handle()), p.rows, p.cols);
        return check_launch();
    }

    Status op_rope(Stream&, const Buffer& x, Buffer& y, const RopeParams& p) override {
        const uint32_t total = p.tokens * p.n_heads * (p.head_dim >> 1);
        if (total == 0) return Status::ok();
        (void)hipSetDevice(dev_id_);
        hipLaunchKernelGGL(k_rope, dim3((total + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(x.native_handle()),
                           static_cast<float*>(y.native_handle()),
                           p.tokens, p.n_heads, p.head_dim, p.pos_offset, p.theta, p.neox_style ? 1u : 0u);
        return check_launch();
    }

    Status op_gemm(Stream&, const Buffer& a, const Buffer& b, Buffer& c, const GemmParams& p) override {
        if (p.M == 0 || p.N == 0 || p.K == 0) return Status::ok();
        (void)hipSetDevice(dev_id_);
        if (p.b_dtype == DType::F32) {
            hipLaunchKernelGGL(k_gemm_f32,
                               dim3((p.N + 15u) / 16u, (p.M + 15u) / 16u), dim3(16u, 16u),
                               0, stream_->handle(),
                               static_cast<const float*>(a.native_handle()),
                               static_cast<const float*>(b.native_handle()),
                               static_cast<float*>(c.native_handle()),
                               p.M, p.N, p.K, p.trans_b ? 1u : 0u, p.alpha, p.beta);
            return check_launch();
        }
        const uint32_t code = dtype_code(p.b_dtype);
        if (code == 0xFFFFFFFFu) {
            return Status::unimplemented(std::string("hip op_gemm unsupported b_dtype: ") + dtype_name(p.b_dtype));
        }
        hipLaunchKernelGGL(si::gpu::k_gemm_quant_sr, dim3(p.N, p.M), dim3(64u), 0, stream_->handle(),
                           static_cast<const float*>(a.native_handle()),
                           static_cast<const uint8_t*>(b.native_handle()),
                           static_cast<float*>(c.native_handle()),
                           p.M, p.N, p.K, code, p.alpha, p.beta);
        return check_launch();
    }

    Status op_embedding(Stream&, const Buffer& table, const Buffer& token_ids,
                        Buffer& out, const EmbeddingParams& p) override {
        const uint32_t total = p.tokens * p.hidden_dim;
        if (total == 0) return Status::ok();
        const uint32_t code = dtype_code(p.weight_dtype);
        if (code == 0xFFFFFFFFu) {
            return Status::unimplemented(std::string("hip op_embedding unsupported dtype: ") + dtype_name(p.weight_dtype));
        }
        (void)hipSetDevice(dev_id_);
        hipLaunchKernelGGL(si::gpu::k_embedding_sr, dim3((total + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                           static_cast<const uint8_t*>(table.native_handle()),
                           static_cast<const int32_t*>(token_ids.native_handle()),
                           static_cast<float*>(out.native_handle()),
                           p.tokens, p.hidden_dim, p.vocab_size, code, p.scale);
        return check_launch();
    }

    Status op_attention(Stream&, const Buffer& q, const Buffer& k, const Buffer& v,
                        Buffer& out, const AttentionParams& p) override {
        if (p.seq_q == 0 || p.seq_kv == 0 || p.n_heads == 0 || p.n_kv_heads == 0 || p.head_dim == 0) {
            return Status::ok();
        }
        const float scale = (p.scale > 0.0f) ? p.scale : (1.0f / std::sqrt(static_cast<float>(p.head_dim)));
        (void)hipSetDevice(dev_id_);
        hipLaunchKernelGGL(k_attention, dim3(p.seq_q * p.n_heads), dim3(64u), 0, stream_->handle(),
                           static_cast<const float*>(q.native_handle()),
                           static_cast<const float*>(k.native_handle()),
                           static_cast<const float*>(v.native_handle()),
                           static_cast<float*>(out.native_handle()),
                           p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads, p.head_dim,
                           p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap);
        return check_launch();
    }

private:
    int dev_id_ = 0;
    DeviceInfo info_{};
    std::unique_ptr<HipStream> stream_;
};

Device& HipBuffer::device() const noexcept { return dev_; }
Device& HipStream::device() const noexcept { return dev_; }

class HipBackend final : public Backend {
public:
    std::string name() const override { return "hip"; }
    std::string version() const override { return SI_VERSION_STRING; }

    Status initialize() override {
        int count = 0;
        hipError_t e = hipGetDeviceCount(&count);
        if (e != hipSuccess || count <= 0) {
            return Status::not_found("No AMD HIP/ROCm devices found");
        }
        for (int i = 0; i < count; ++i) {
            auto dev = std::make_unique<HipDevice>(i);
            if (dev->init()) {
                devices_.push_back(std::move(dev));
            }
        }
        if (devices_.empty()) return Status::not_found("No usable AMD HIP devices");
        return Status::ok();
    }

    std::vector<Device*> devices() override {
        std::vector<Device*> out;
        out.reserve(devices_.size());
        for (auto& d : devices_) out.push_back(d.get());
        return out;
    }

private:
    std::vector<std::unique_ptr<HipDevice>> devices_;
};

} // namespace

} // namespace si::hip

extern "C" {

si::Backend* si_create_backend(uint32_t* out_abi_version) {
    if (out_abi_version) *out_abi_version = SI_HAL_ABI_VERSION;
    return new si::hip::HipBackend();
}

void si_destroy_backend(si::Backend* backend) {
    delete backend;
}

} // extern "C"
