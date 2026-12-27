// Shared NVFP4 (E2M1 + FP8 E4M3) LUT & dot8 helpers for Smoothinfer Vulkan shaders.
// Requires GL_EXT_shader_explicit_arithmetic_types_float16 & int16.
#ifndef SI_VK_NVFP4_COMMON_GLSL
#define SI_VK_NVFP4_COMMON_GLSL

#include "quant_common.glsl"

shared uint sNvfp4Pair[256u];
const uint kFp4HiByte[8] = uint[8](0x00u, 0x38u, 0x3Cu, 0x3Eu, 0x40u, 0x42u, 0x44u, 0x46u);

uint make_nvfp4_pair(uint b8) {
    uint lo = b8 & 0x0Fu;
    uint hi = b8 >> 4u;
    uint h0 = (kFp4HiByte[lo & 7u] | ((lo & 8u) << 4u)) << 8u;
    uint h1 = (kFp4HiByte[hi & 7u] | ((hi & 8u) << 4u)) << 24u;
    return h0 | h1;
}

vec2 pair_f32(uint b8) {
    uint u = sNvfp4Pair[b8];
    return vec2(uint16BitsToFloat16(u16vec2(uint16_t(u & 0xFFFFu), uint16_t(u >> 16u))));
}

float dot8_fast(vec4 x0, vec4 x1, uint w) {
    vec2 s = x0.xy * pair_f32( w         & 0xFFu);
    s = fma(x0.zw, pair_f32((w >>  8u) & 0xFFu), s);
    s = fma(x1.xy, pair_f32((w >> 16u) & 0xFFu), s);
    s = fma(x1.zw, pair_f32( w >> 24u         ), s);
    return s.x + s.y;
}

#ifdef SI_VK_NVFP4_MOE_REDUCE
// Subgroup-size-agnostic reduction across local_size_x (<= 64) for 4-row MoE workgroups.
// Fast path when gl_SubgroupSize == gl_WorkGroupSize.x uses subgroupAdd with zero barriers.
shared float sMoeRed[4u][64u];

float moe_lane_sum(float v, uint ly, uint lane) {
    if (gl_SubgroupSize == gl_WorkGroupSize.x) {
        return subgroupAdd(v);
    }
    sMoeRed[ly][lane] = v;
    barrier();
    float s = 0.0;
    if (lane == 0u) {
        for (uint i = 0u; i < gl_WorkGroupSize.x; ++i) s += sMoeRed[ly][i];
    }
    barrier();
    return s;
}
#endif

#endif
