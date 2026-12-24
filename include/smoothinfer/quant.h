#pragma once

#include <cstddef>
#include <cstdint>

#include "smoothinfer/tensor.h"

namespace si {

// IEEE 754 float16, bfloat16, and OCP FP8 E4M3FN conversion helpers.
float f16_to_f32(uint16_t h) noexcept;
uint16_t f32_to_f16(float f) noexcept;
float bf16_to_f32(uint16_t b) noexcept;
uint16_t f32_to_bf16(float f) noexcept;
float fp8_e4m3_to_f32(uint8_t v) noexcept;
uint8_t f32_to_fp8_e4m3(float f) noexcept;

// GGML-compatible packed quantization block structures.
#pragma pack(push, 1)
struct BlockQ4_0 {
    uint16_t d;      // fp16 scale
    uint8_t qs[16];  // 32x 4-bit unsigned values (low nibbles = 0..15, high nibbles = 16..31), offset -8
};
static_assert(sizeof(BlockQ4_0) == 18);

struct BlockQ8_0 {
    uint16_t d;     // fp16 scale
    int8_t qs[32];  // 32x signed int8 values
};
static_assert(sizeof(BlockQ8_0) == 34);

struct BlockQ4_K {
    uint16_t d;           // super-block scale (fp16)
    uint16_t dmin;        // super-block min (fp16)
    uint8_t scales[12];   // 8x 6-bit scales & mins packed
    uint8_t qs[128];      // 256x 4-bit quants
};
static_assert(sizeof(BlockQ4_K) == 144);

struct BlockQ5_K {
    uint16_t d;           // super-block scale (fp16)
    uint16_t dmin;        // super-block min (fp16)
    uint8_t scales[12];   // 8x 6-bit scales & mins packed
    uint8_t qh[32];       // 256x high 5th bit
    uint8_t qs[128];      // 256x low 4 bits
};
static_assert(sizeof(BlockQ5_K) == 176);

struct BlockQ6_K {
    uint8_t ql[128];   // lower 4 bits of quants
    uint8_t qh[64];    // upper 2 bits of quants
    int8_t scales[16]; // 16x 8-bit scales
    uint16_t d;        // super-block scale (fp16)
};
static_assert(sizeof(BlockQ6_K) == 210);

// OCP Microscaling FP4 (E2M1) with shared E8M0 exponent scale (17 bytes per 32 elements).
struct BlockMXFP4 {
    uint8_t e;       // E8M0 shared exponent: scale = 2^(e - 127)
    uint8_t qs[16];  // 32x FP4 E2M1 packed nibbles (even=low, odd=high)
};
static_assert(sizeof(BlockMXFP4) == 17);
#pragma pack(pop)

// Dequantize one row of k elements from dtype into dst[0..k-1].
// Returns false if dtype is unsupported.
bool dequantize_row(DType dt, const void* src, float* dst, uint32_t k) noexcept;

// Quantize one row of k F32 elements into packed blocks (for tests / conversion).
void quantize_row_q8_0(const float* src, void* dst, uint32_t k) noexcept;
void quantize_row_q4_0(const float* src, void* dst, uint32_t k) noexcept;
void quantize_row_q4_k(const float* src, void* dst, uint32_t k) noexcept;
void quantize_row_q6_k(const float* src, void* dst, uint32_t k) noexcept;
void quantize_row_mxfp4(const float* src, void* dst, uint32_t k) noexcept;

// Fused dot product: dot(a_f32[0..k-1], dequant(b_row[0..k-1])).
float vec_dot_quant_f32(DType b_dt, const float* a, const void* b_row, uint32_t k) noexcept;

} // namespace si
