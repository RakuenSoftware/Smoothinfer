#pragma once

#include <cstddef>
#include <cstdint>

#include "smoothinfer/tensor.h"

namespace si {

// IEEE 754 float16, bfloat16, OCP FP8 (E4M3FN / E5M2), FP4 (E2M1), and E8M0 conversion helpers.
float f16_to_f32(uint16_t h) noexcept;
uint16_t f32_to_f16(float f) noexcept;
float bf16_to_f32(uint16_t b) noexcept;
uint16_t f32_to_bf16(float f) noexcept;
float fp8_e4m3_to_f32(uint8_t v) noexcept;
uint8_t f32_to_fp8_e4m3(float f) noexcept;
float fp8_e5m2_to_f32(uint8_t v) noexcept;
float fp8_e4m3fnuz_to_f32(uint8_t v) noexcept;
float fp8_e5m2fnuz_to_f32(uint8_t v) noexcept;
float fp4_e2m1_to_f32(uint8_t nibble) noexcept;
float ue8m0_to_f32(uint8_t e) noexcept;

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

// GGML-compatible OCP Microscaling FP4 (E2M1) with shared E8M0 exponent scale (17 bytes / 32 elems).
struct BlockMXFP4 {
    uint8_t e;       // E8M0 shared exponent: d_half = ggml_e8m0_to_fp32_half(e)
    uint8_t qs[16];  // 32x FP4 E2M1 packed nibbles (low nibbles = 0..15, high nibbles = 16..31)
};
static_assert(sizeof(BlockMXFP4) == 17);

// NVIDIA ModelOpt / OCP NVFP4 superblock (64 elements = 4x 16-elem FP4 E2M1 sub-blocks, 40 bytes, 8B-aligned):
//   - float d:        per-64 (or per-tensor weight_scale_2) FP32 scale
//   - uint8_t sc[4]:  4x unsigned FP8 E4M3 micro-scales (1 per 16 elements)
//   - uint8_t qs[32]: 64x FP4 E2M1 nibbles (byte j: low nibble = elem 2j, high nibble = elem 2j+1)
struct BlockNVFP4 {
    float   d;
    uint8_t sc[4];
    uint8_t qs[32];
};
static_assert(sizeof(BlockNVFP4) == 40);
#pragma pack(pop)

// Activation Q8_1 block (32 signed int8 values + float scale + precomputed half sums)
// used by AVX-512_VNNI (_mm512_dpbusd_epi32) quantized GEMV decode kernels.
struct BlockQ8_1 {
    float d;
    int32_t sum_q0;  // sum(qs[0..15])
    int32_t sum_q1;  // sum(qs[16..31])
    float s;         // d * (sum_q0 + sum_q1)
    int8_t qs[32];
};

// Dequantize one row of k elements from dtype into dst[0..k-1].
// Returns false if dtype is unsupported.
bool dequantize_row(DType dt, const void* src, float* dst, uint32_t k) noexcept;

// Lossless repack from OCP/vLLM/OpenAI/Quark/.rad interleaved MXFP4 nibbles + E8M0 scales
// (blocks: k/2 bytes, scales: k/32 bytes, k % 32 == 0) into native GGML BlockMXFP4 blocks.
void repack_mxfp4_interleaved_to_ggml(const uint8_t* blocks, const uint8_t* scales,
                                      void* dst, uint32_t k) noexcept;

// Extended container block & planar dequantizers (GGUF / Basalt / Strata / vLLM / ModelOpt):
//   NVFP4 block (type 40): 36 bytes / 64 elems (4x UE4M3 scales + 32B split-half E2M1) * tensor_scale
void dequantize_nvfp4_block_row(const void* src, float* dst, uint32_t k, float tensor_scale = 1.0f) noexcept;
//   NVFP4 planar (vLLM/ModelOpt/Strata SF4): interleaved E2M1 [k/2] + E4M3FN scales [k/16] * outer_scale
void dequantize_nvfp4_planar_row(const uint8_t* packed_e2m1, const uint8_t* scales_e4m3,
                                 float outer_scale, float* dst, uint32_t k) noexcept;
//   MXFP8 block (type 46): 132 bytes / 128 elems (4x UE8M0 scales + 128x E4M3FN codes)
void dequantize_mxfp8_block_row(const void* src, float* dst, uint32_t k) noexcept;
//   MXFP8 planar (Strata MX8): E4M3FN [k] + UE8M0 [k/32]
void dequantize_mxfp8_planar_row(const uint8_t* weights_e4m3, const uint8_t* scales_ue8m0,
                                 float* dst, uint32_t k) noexcept;
//   Q2_0 block (type 42): 18 bytes / 64 elems (fp16 d + 16B 2-bit codes -> (code - 1) * d)
void dequantize_q2_0_row(const void* src, float* dst, uint32_t k) noexcept;
//   TQ1_0 / TQ2_0 ternary BitNet GGUF blocks (types 34 & 35, 256 elems/block)
void dequantize_tq1_0_row(const void* src, float* dst, uint32_t k) noexcept;
void dequantize_tq2_0_row(const void* src, float* dst, uint32_t k) noexcept;

// Quantize one row of k F32 elements into packed blocks (for tests / conversion).
void quantize_row_q8_0(const float* src, void* dst, uint32_t k) noexcept;
void quantize_bf16_row_to_q8_0(const uint16_t* src, void* dst, uint32_t k) noexcept;
void quantize_row_q8_1(const float* src, BlockQ8_1* dst, uint32_t k) noexcept;
void quantize_row_q4_0(const float* src, void* dst, uint32_t k) noexcept;
void quantize_row_q4_k(const float* src, void* dst, uint32_t k) noexcept;
void quantize_row_q6_k(const float* src, void* dst, uint32_t k) noexcept;
void quantize_row_mxfp4(const float* src, void* dst, uint32_t k) noexcept;
void quantize_row_nvfp4(const float* src, void* dst, uint32_t k) noexcept;
// Packs HuggingFace/ModelOpt NVFP4 weights ([N, K/2] U8 E2M1 + [N, K/16] FP8 E4M3 + scalar F32 weight_scale_2)
// directly into contiguous [N, K/64] BlockNVFP4 superblocks (K % 64 == 0).
void pack_modelopt_nvfp4(const uint8_t* src_q, const uint8_t* src_s, float weight_scale_2,
                         uint8_t* dst, uint32_t N, uint32_t K) noexcept;

// Fused dot product: dot(a_f32[0..k-1], dequant(b_row[0..k-1])).
float vec_dot_quant_f32(DType b_dt, const float* a, const void* b_row, uint32_t k) noexcept;

// AVX-512_VNNI accelerated Q8_1 activation x quantized weight dot product (returns false if dtype unsupported).
bool vec_dot_q8_1_quant_vnni(DType b_dt, const BlockQ8_1* a_q8, const void* b_row, uint32_t k, float& out) noexcept;
// 4-row simultaneous AVX-512_VNNI micro-kernel (shares Q8_1 activation loads across 4 weight rows).
bool vec_dot_q8_1_quant_vnni_x4(DType b_dt, const BlockQ8_1* a_q8,
                                const void* row0, const void* row1,
                                const void* row2, const void* row3,
                                uint32_t k, float out[4]) noexcept;

// 4-row blocked AVX-512_VNNI Q8_1 x quantized weight micro-kernel (shares activation loads + 4-way SIMD reduce).
bool vec_dot_q8_1_quant_x4_vnni(DType b_dt, const BlockQ8_1* a_q8,
                                const void* row0, const void* row1,
                                const void* row2, const void* row3,
                                uint32_t k, float out[4]) noexcept;

// Runtime-dispatched SIMD (AVX-512 VNNI -> AVX2+FMA+F16C) Q8_1 x quant dot products (Q8_0/Q4_0/Q4_K/Q6_K).
bool vec_dot_q8_1_quant_simd(DType b_dt, const BlockQ8_1* a_q8, const void* b_row, uint32_t k, float& out) noexcept;
bool vec_dot_q8_1_quant_x4_simd(DType b_dt, const BlockQ8_1* a_q8,
                                const void* row0, const void* row1,
                                const void* row2, const void* row3,
                                uint32_t k, float out[4]) noexcept;

// Multi-token 4x4 Q8_1 x Q8_0 / Q4_K VNNI+AVX2 micro-kernels (reads 4 weight rows ONCE across up to 4 tokens).
void vec_dot_q8_0_q8_1_4x4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                           const void* row0, const void* row1,
                           const void* row2, const void* row3,
                           uint32_t k, float out[4][4]) noexcept;
// Block-major multi-token (mc <= 32) Q8_1 x Q8_0 micro-kernel: reads 4 weight rows ONCE across mc tokens.
// a_blk_major layout: [nb][m_stride] where block b for token m is at a_blk_major[b * m_stride + m].
void vec_dot_q8_0_q8_1_mx4(const BlockQ8_1* a_blk_major, uint32_t m_stride, uint32_t m_cnt,
                           const void* row0, const void* row1,
                           const void* row2, const void* row3,
                           uint32_t k, float out[][4]) noexcept;
// Split compact block-major Q8_0 micro-kernel: a_qs is [nb][m_stride][32] int8 (32B-aligned, 0 cacheline splits)
// and a_ds is [nb][m_stride][2] float ({d, -128.0f * s} pre-multiplied once during pack).
void vec_dot_q8_0_q8_1_mx4_packed(const int8_t* a_qs, const float* a_ds, uint32_t m_stride, uint32_t m_cnt,
                                  const void* row0, const void* row1,
                                  const void* row2, const void* row3,
                                  uint32_t k, float out[][4]) noexcept;
void vec_dot_q4_k_q8_1_4x4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                           const void* row0, const void* row1,
                           const void* row2, const void* row3,
                           uint32_t k, float out[4][4]) noexcept;
void vec_dot_q6_k_q8_1_4x4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                           const void* row0, const void* row1,
                           const void* row2, const void* row3,
                           uint32_t k, float out[4][4]) noexcept;
void vec_dot_q5_k_q8_1_4x4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                           const void* row0, const void* row1,
                           const void* row2, const void* row3,
                           uint32_t k, float out[4][4]) noexcept;
void vec_dot_iq3_xxs_q8_1_4x4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                              const void* row0, const void* row1,
                              const void* row2, const void* row3,
                              uint32_t k, float out[4][4]) noexcept;
void vec_dot_iq4_xs_q8_1_4x4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                             const void* row0, const void* row1,
                             const void* row2, const void* row3,
                             uint32_t k, float out[4][4]) noexcept;

// Unified 4x4 / mx4 Q8_1 x quant dispatchers (Q8_0, Q4_K, Q5_K, Q6_K, IQ3_XXS, IQ4_XS, MXFP4, NVFP4, NVFP4_SPLIT).
bool dtype_supports_q8_1_4x4(DType b_dt, uint32_t k) noexcept;
// Maximum token tile width supported natively in a single weight-decode pass (16 for IQ3_XXS/IQ4_XS/MXFP4, 4 for others, 0 if unsupported).
uint32_t q8_1_mx4_max_m(DType b_dt, uint32_t k) noexcept;
bool vec_dot_q8_1_quant_4x4_simd(DType b_dt, const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                                 const void* row0, const void* row1,
                                 const void* row2, const void* row3,
                                 uint32_t k, float out[4][4]) noexcept;
// Multi-token (1 <= m_cnt <= 16) x 4-row dispatcher: decodes 4 weight rows ONCE across all m_cnt tokens.
bool vec_dot_q8_1_quant_mx4_simd(DType b_dt, const BlockQ8_1* const* a_rows, uint32_t m_cnt,
                                 const void* row0, const void* row1,
                                 const void* row2, const void* row3,
                                 uint32_t k, float out[][4]) noexcept;

// Runtime-dispatched 4-row SIMD F32 x quant dot products (MXFP8, NVFP4_SPLIT, NVFP4, BF16, F16).
bool vec_dot_quant_f32_x4(DType b_dt, const float* a,
                          const void* row0, const void* row1,
                          const void* row2, const void* row3,
                          uint32_t k, float out[4]) noexcept;

// Dequantizes sub-range [k0, k0 + kc) of a full row of length full_k (handles split-layout MXFP8/NVFP4_SPLIT cleanly).
bool dequantize_row_slice(DType dt, const void* full_row, uint32_t full_k,
                          uint32_t k0, float* dst, uint32_t kc) noexcept;

// High-bandwidth Q8_1 activation x GGML MXFP4 weight dot product (AVX-512 VNNI / AVX-VNNI / AVX2 / scalar).
float vec_dot_mxfp4_q8_1(const BlockQ8_1* a_q8, const void* b_row, uint32_t k) noexcept;

// 4-row SIMD micro-kernels for BF16 & F16 (4x lower activation traffic + 8 accumulators on AVX2/AVX-512!).
void vec_dot_bf16_f32_x4(const float* a,
                         const void* row0, const void* row1,
                         const void* row2, const void* row3,
                         uint32_t k, float out[4]) noexcept;
void vec_dot_f16_f32_x4(const float* a,
                        const void* row0, const void* row1,
                        const void* row2, const void* row3,
                        uint32_t k, float out[4]) noexcept;

// Unified multi-token 2xM (m_cnt = 1..6) SIMD micro-kernels for BF16 & F16
// (reads weights ONCE across up to 6 tokens — single-pass M=6 for Gemma 4 draft_k=5 verify, zero AVX2 spills!).
void vec_dot_bf16_f32_2xM(const float* const* a_rows, uint32_t m_cnt,
                          const void* row0, const void* row1,
                          uint32_t k, float* out0, float* out1) noexcept;
void vec_dot_f16_f32_2xM(const float* const* a_rows, uint32_t m_cnt,
                         const void* row0, const void* row1,
                         uint32_t k, float* out0, float* out1) noexcept;
void vec_dot_bf16_f32_2x4(const float* a0, const float* a1,
                          const float* a2, const float* a3,
                          const void* row0, const void* row1,
                          uint32_t k, float out0[4], float out1[4]) noexcept;
void vec_dot_f16_f32_2x4(const float* a0, const float* a1,
                         const float* a2, const float* a3,
                         const void* row0, const void* row1,
                         uint32_t k, float out0[4], float out1[4]) noexcept;
void vec_dot_bf16_f32_2x5(const float* a0, const float* a1,
                          const float* a2, const float* a3, const float* a4,
                          const void* row0, const void* row1,
                          uint32_t k, float out0[5], float out1[5]) noexcept;
void vec_dot_f16_f32_2x5(const float* a0, const float* a1,
                         const float* a2, const float* a3, const float* a4,
                         const void* row0, const void* row1,
                         uint32_t k, float out0[5], float out1[5]) noexcept;

// 4-row SIMD micro-kernel: Q8_1 x Q4_0 AVX-VNNI (fast blk.40 MTP CPU MoE on 14700K!).
void vec_dot_q4_0_q8_1_x4(const BlockQ8_1* a_q8,
                          const void* row0, const void* row1,
                          const void* row2, const void* row3,
                          uint32_t k, float out[4]) noexcept;

// 4-row SIMD micro-kernel: computes dot(a_q8, row[0..3]) sharing activation loads & 4-way horizontal SIMD reduce.
void vec_dot_mxfp4_q8_1_x4(const BlockQ8_1* a_q8,
                           const void* row0, const void* row1,
                           const void* row2, const void* row3,
                           uint32_t k, float out[4]) noexcept;
void vec_dot_mxfp4_q8_1_4x4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                            const void* row0, const void* row1,
                            const void* row2, const void* row3,
                            uint32_t k, float out[4][4]) noexcept;

// Sparse 4-row SIMD micro-kernel: iterates only over non-zero active_blks[0..n_active-1] (zero branches!).
// Packs one MXFP4 expert matrix [N, K] (K % 32 == 0) from interleaved 17B BlockMXFP4 into
// Split-Plane MXFP4: [N * (K/2) bytes 16B-aligned E2M1 nibbles] + [N * (K/32) bytes E8M0 scales].
void pack_mxfp4_split(const uint8_t* src, uint32_t N, uint32_t K,
                      std::size_t src_row_bytes, uint32_t col_blk_start,
                      uint8_t* dst) noexcept;

void vec_dot_mxfp4_q8_1_sparse_x4(const BlockQ8_1* a_q8,
                                  const uint16_t* active_blks, uint32_t n_active,
                                  const void* row0, const void* row1,
                                  const void* row2, const void* row3,
                                  float out[4]) noexcept;

// High-bandwidth Q8_1 activation x BlockNVFP4 / NVFP4_SPLIT weight dot products (AVX-VNNI / AVX2 / scalar).
float vec_dot_nvfp4_q8_1(const BlockQ8_1* a_q8, const void* b_row, uint32_t k) noexcept;
void vec_dot_nvfp4_q8_1_x4(const BlockQ8_1* a_q8,
                           const void* row0, const void* row1,
                           const void* row2, const void* row3,
                           uint32_t k, float out[4]) noexcept;
void vec_dot_nvfp4_q8_1_4x4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                            const void* row0, const void* row1,
                            const void* row2, const void* row3,
                            uint32_t k, float out[4][4]) noexcept;
float vec_dot_nvfp4_split_q8_1(const BlockQ8_1* a_q8, const void* b_row, uint32_t k) noexcept;
void vec_dot_nvfp4_split_q8_1_4x4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                                  const void* row0, const void* row1,
                                  const void* row2, const void* row3,
                                  uint32_t k, float out[4][4]) noexcept;
void vec_dot_nvfp4_q8_1_mx4_packed(const int8_t* a_qs, const float* a_meta,
                                   uint32_t m_stride, uint32_t m_cnt, bool is_split,
                                   const void* row0, const void* row1,
                                   const void* row2, const void* row3,
                                   uint32_t k, float out[][4]) noexcept;

} // namespace si
