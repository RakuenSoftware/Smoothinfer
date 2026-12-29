// Portable CUDA + HIP device primitives (PDL, subwarp32 shuffles, Q8_1 emitters,
// activation helpers) shared across all GPU kernel headers without pulling in
// __global__ kernel definitions from ggml_gpu_kernels.h.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#ifndef RAD_GG_HD
#define RAD_GG_HD static __device__ __forceinline__
#endif
#endif
#include "smoothinfer/ggml_decode.h"

namespace si::gpu {

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Hopper/Blackwell (sm_90+) Hardware Programmatic Dependent Launch (PDL) helpers:
// Compiles to a zero-overhead no-op on NVIDIA < sm_90 and AMD HIP.
__device__ __forceinline__ void si_pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void si_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

template <typename StreamT, typename KernelFn, typename... Args>
inline void si_launch_pdl(bool use_pdl, dim3 grid, dim3 block, StreamT stream,
                          KernelFn kernel, Args... args) {
#if !defined(__HIPCC__) && defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    if (use_pdl) {
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim  = grid;
        cfg.blockDim = block;
        cfg.stream   = stream;
        cfg.attrs    = attr;
        cfg.numAttrs = 1;
        (void)cudaLaunchKernelEx(&cfg, kernel, args...);
        return;
    }
#else
    (void)use_pdl;
#endif
    kernel<<<grid, block, 0, stream>>>(args...);
}

#if !defined(__HIPCC__)
template <typename StreamT>
inline cudaError_t si_launch_coop_pdl(bool use_pdl, const void* func, dim3 grid, dim3 block,
                                      void** args, std::size_t smem, StreamT stream) {
#if !defined(__HIPCC__) && defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    if (use_pdl) {
        cudaLaunchAttribute attrs[2];
        attrs[0].id = cudaLaunchAttributeCooperative;
        attrs[0].val.cooperative = 1;
        attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[1].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim          = grid;
        cfg.blockDim         = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream           = stream;
        cfg.attrs            = attrs;
        cfg.numAttrs         = 2;
        return cudaLaunchKernelExC(&cfg, func, args);
    }
#else
    (void)use_pdl;
#endif
    return cudaLaunchCooperativeKernel(func, grid, block, args, smem, stream);
}
#endif

__device__ __forceinline__ float subwarp32_sum(float v) {
#if defined(__CUDACC__)
    v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
    return v;
#elif defined(__HIPCC__)
    v += __shfl_down(v, 16, 32);
    v += __shfl_down(v, 8, 32);
    v += __shfl_down(v, 4, 32);
    v += __shfl_down(v, 2, 32);
    v += __shfl_down(v, 1, 32);
    return v;
#else
    return v;
#endif
}

template <typename T>
__device__ __forceinline__ T subwarp32_xor(T v, int mask) {
#if defined(__CUDACC__)
    return __shfl_xor_sync(0xFFFFFFFFu, v, mask);
#elif defined(__HIP_DEVICE_COMPILE__) &&     (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) ||      defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__))
    if constexpr (sizeof(T) == 4u) {
        if (__builtin_constant_p(mask)) {
            int raw, swz;
            memcpy(&raw, &v, 4u);
            if      (mask == 1)  swz = __builtin_amdgcn_ds_swizzle(raw, (1  << 10) | 0x1F);
            else if (mask == 2)  swz = __builtin_amdgcn_ds_swizzle(raw, (2  << 10) | 0x1F);
            else if (mask == 4)  swz = __builtin_amdgcn_ds_swizzle(raw, (4  << 10) | 0x1F);
            else if (mask == 8)  swz = __builtin_amdgcn_ds_swizzle(raw, (8  << 10) | 0x1F);
            else if (mask == 16) swz = __builtin_amdgcn_ds_swizzle(raw, (16 << 10) | 0x1F);
            else return __shfl_xor(v, mask, 32);
            T out;
            memcpy(&out, &swz, 4u);
            return out;
        }
    }
    return __shfl_xor(v, mask, 32);
#elif defined(__HIPCC__)
    return __shfl_xor(v, mask, 32);
#else
    (void)mask;
    return v;
#endif
}

__device__ __forceinline__ float subwarp32_allreduce_sum(float v) {
    v += subwarp32_xor(v, 16);
    v += subwarp32_xor(v, 8);
    v += subwarp32_xor(v, 4);
    v += subwarp32_xor(v, 2);
    v += subwarp32_xor(v, 1);
    return v;
}

template <typename T>
__device__ __forceinline__ T subwarp32_down(T v, int delta) {
#if defined(__CUDACC__)
    return __shfl_down_sync(0xFFFFFFFFu, v, delta);
#elif defined(__HIPCC__)
    return __shfl_down(v, delta, 32);
#else
    (void)delta;
    return v;
#endif
}

template <typename T>
__device__ __forceinline__ T subwarp32_up(T v, int delta) {
#if defined(__CUDACC__)
    return __shfl_up_sync(0xFFFFFFFFu, v, delta);
#elif defined(__HIPCC__)
    return __shfl_up(v, delta, 32);
#else
    (void)delta;
    return v;
#endif
}

template <typename T>
__device__ __forceinline__ T subwarp32_idx(T v, int src_lane) {
#if defined(__CUDACC__)
    return __shfl_sync(0xFFFFFFFFu, v, src_lane);
#elif defined(__HIPCC__)
    return __shfl(v, src_lane, 32);
#else
    (void)src_lane;
    return v;
#endif
}

// Helper: quantize 4 floats per thread across 8 consecutive lanes (32 floats = 1 RadGgmlQ8_1 block), 0 LDS!
__device__ __forceinline__ void q8_1_emit_8lane_f4(float4 v, RadGgmlQ8_1* dst_blk, uint32_t sl) {
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    am = fmaxf(am, subwarp32_xor(am, 4));
    am = fmaxf(am, subwarp32_xor(am, 2));
    am = fmaxf(am, subwarp32_xor(am, 1));
    const float d_sc = am * (1.0f / 127.0f);
    const float inv_d = (am > 0.0f) ? (127.0f / am) : 0.0f;
    const int32_t q0 = (am > 0.0f) ? max(-127, min(127, __float2int_rn(v.x * inv_d))) : 0;
    const int32_t q1 = (am > 0.0f) ? max(-127, min(127, __float2int_rn(v.y * inv_d))) : 0;
    const int32_t q2 = (am > 0.0f) ? max(-127, min(127, __float2int_rn(v.z * inv_d))) : 0;
    const int32_t q3 = (am > 0.0f) ? max(-127, min(127, __float2int_rn(v.w * inv_d))) : 0;
    const uint32_t pack = (static_cast<uint32_t>(q0) & 0xFFu)
                        | ((static_cast<uint32_t>(q1) & 0xFFu) << 8u)
                        | ((static_cast<uint32_t>(q2) & 0xFFu) << 16u)
                        | ((static_cast<uint32_t>(q3) & 0xFFu) << 24u);
    dst_blk->q[sl] = static_cast<int32_t>(pack);
    float ps = (v.x + v.y) + (v.z + v.w);
    ps += subwarp32_xor(ps, 2);
    ps += subwarp32_xor(ps, 1);
    const float ps_hi = subwarp32_xor(ps, 4);
    if (sl == 0u) {
        dst_blk->d  = d_sc;
        dst_blk->s0 = ps;
        dst_blk->s1 = ps_hi;
    }
}

// 4 consecutive lanes each holding 8 consecutive floats (float4 v0, float4 v1) -> 1 RadGgmlQ8_1 block (0 LDS, 2 shuffles!).
__device__ __forceinline__ void q8_1_emit_4lane_f4x2(float4 v0, float4 v1, RadGgmlQ8_1* dst_blk, uint32_t sl4) {
    float am = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
                     fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    am = fmaxf(am, subwarp32_xor(am, 2));
    am = fmaxf(am, subwarp32_xor(am, 1));
    const float d_sc = am * (1.0f / 127.0f);
    const float inv_d = (am > 0.0f) ? (127.0f / am) : 0.0f;
    auto pk4 = [&](float4 v) -> int32_t {
        const int32_t q0 = (am > 0.0f) ? max(-127, min(127, __float2int_rn(v.x * inv_d))) : 0;
        const int32_t q1 = (am > 0.0f) ? max(-127, min(127, __float2int_rn(v.y * inv_d))) : 0;
        const int32_t q2 = (am > 0.0f) ? max(-127, min(127, __float2int_rn(v.z * inv_d))) : 0;
        const int32_t q3 = (am > 0.0f) ? max(-127, min(127, __float2int_rn(v.w * inv_d))) : 0;
        const uint32_t p = (static_cast<uint32_t>(q0) & 0xFFu)
                         | ((static_cast<uint32_t>(q1) & 0xFFu) << 8u)
                         | ((static_cast<uint32_t>(q2) & 0xFFu) << 16u)
                         | ((static_cast<uint32_t>(q3) & 0xFFu) << 24u);
        return static_cast<int32_t>(p);
    };
    dst_blk->q[sl4 * 2u + 0u] = pk4(v0);
    dst_blk->q[sl4 * 2u + 1u] = pk4(v1);
    float ps = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w));
    ps += subwarp32_xor(ps, 1);
    const float ps_hi = subwarp32_xor(ps, 2);
    if (sl4 == 0u) {
        dst_blk->d  = d_sc;
        dst_blk->s0 = ps;
        dst_blk->s1 = ps_hi;
    }
}

// Unified SwiGLU / GeGLU (tanh approx) activation helper shared across GGML & MoE kernels.
__device__ __forceinline__ float si_act_gate_mul(float g, float u, uint32_t gelu) {
    const float a = gelu ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
                         : (g / (1.0f + expf(-g)));
    return a * u;
}

} // namespace si::gpu
