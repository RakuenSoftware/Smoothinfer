// Shared NVFP4 (E2M1 + FP8 E4M3) zero-LDS bit-exact s14 unpack & dot8 helpers for Smoothinfer Vulkan shaders.
// Requires GL_EXT_shader_explicit_arithmetic_types_float16 & int16.
#ifndef SI_VK_NVFP4_COMMON_GLSL
#define SI_VK_NVFP4_COMMON_GLSL

#include "quant_common.glsl"

// Bit-exact zero-LDS E2M1 byte (lo=nibble 0, hi=nibble 1) -> packed FP16x2 scaled by 2^(-14).
// Every E2M1 magnitude m in 0..7 placed in bits [11:9] yields exact IEEE-754 FP16 m_val * 2^(-14):
//   0->0, 1->0x0200 (0.5*2^-14 subnormal), 2->0x0400 (1*2^-14), ..., 7->0x0E00 (6*2^-14).
uint nvfp4_byte_to_f16x2_s14(uint b) {
    return ((b & 0x07u) << 9u) | ((b & 0x08u) << 12u)
         | ((b & 0x70u) << 21u) | ((b & 0x80u) << 24u);
}

// Bit-exact zero-LDS 8-nibble dot product scaled by 2^(-14) (15 bitwise ops, 0 LDS loads!).
// Caller multiplies scale by 16384.0 in FP32.
float dot8_s14(vec4 x0, vec4 x1, uint w) {
    uint p04 = ((w & 0x00070007u) << 9u) | ((w & 0x00080008u) << 12u);
    uint p15 = ((w & 0x00700070u) << 5u) | ((w & 0x00800080u) << 8u);
    uint p26 = ((w & 0x07000700u) << 1u) | ((w & 0x08000800u) << 4u);
    uint p37 = ((w >> 3u) & 0x0E000E00u) | (w & 0x80008000u);
    vec2 s = vec2(x0.x, x1.x) * unpackHalf2x16(p04);
    s = fma(vec2(x0.y, x1.y), unpackHalf2x16(p15), s);
    s = fma(vec2(x0.z, x1.z), unpackHalf2x16(p26), s);
    s = fma(vec2(x0.w, x1.w), unpackHalf2x16(p37), s);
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
