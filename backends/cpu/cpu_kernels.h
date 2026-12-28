#pragma once

#include <cstdint>
#include <string>

#include "core/thread_pool.h"
#include "smoothinfer/hal.h"

namespace si::cpu {

enum class SimdLevel : uint32_t {
    Scalar = 0,
    Avx2Fma,
    Avx512F,
};

struct CpuFeatures {
    SimdLevel simd = SimdLevel::Scalar;
    bool has_avx2 = false;
    bool has_fma = false;
    bool has_avx512f = false;
    bool has_avx512_bf16 = false;
    bool has_avx512_vnni = false;
    bool has_avx_vnni = false;
    std::string arch_name;
    std::string flags_summary;
};

CpuFeatures detect_cpu_features();

void gemm_f32(ThreadPool& pool, SimdLevel simd,
              const float* a, const float* b, float* c, const GemmParams& p);

void rmsnorm_f32(ThreadPool& pool, SimdLevel simd,
                 const float* x, const float* w, float* y, const RmsNormParams& p);

void add_rmsnorm_f32(ThreadPool& pool, SimdLevel simd,
                     const float* a, const float* b, const float* w,
                     float* h_out, float* y, const RmsNormParams& p);

void rope_f32(ThreadPool& pool, SimdLevel simd,
              const float* x, float* y, const RopeParams& p);

void silu_mul_f32(ThreadPool& pool, SimdLevel simd,
                  const float* gate, const float* up, float* y, const SiluMulParams& p);

void softmax_f32(ThreadPool& pool, SimdLevel simd,
                 const float* x, float* y, const SoftmaxParams& p);

void attention_f32(ThreadPool& pool, SimdLevel simd,
                   const float* q, const void* k, const void* v, float* out,
                   const AttentionParams& p);

void qk_norm_rope_f32(ThreadPool& pool, SimdLevel simd,
                      float* q, float* k, const float* q_norm_w, const float* k_norm_w,
                      const QkNormRopeParams& p);

void add_f32(ThreadPool& pool, SimdLevel simd,
             const float* a, const float* b, float* y, const AddParams& p);

void gemm_quant_f32(ThreadPool& pool, const CpuFeatures& features,
                    const float* a, const void* b, float* c, const GemmParams& p);

bool gemm_fused_gate_up_silu_f32(ThreadPool& pool, const CpuFeatures& features,
                                 const float* x, const void* w_gate, const void* w_up, float* act,
                                 uint32_t M, uint32_t FF, uint32_t H,
                                 DType gate_dt, DType up_dt, bool gelu);

bool gemm_fused_qkv_f32(ThreadPool& pool, const CpuFeatures& features,
                        const float* x, const void* wq, const void* wk, const void* wv,
                        float* q, float* k, float* v,
                        uint32_t M, uint32_t Q_dim, uint32_t KV_dim, uint32_t H,
                        DType q_dt, DType k_dt, DType v_dt);

void embedding_f32(ThreadPool& pool,
                   const void* table, const int32_t* token_ids, float* out,
                   const EmbeddingParams& p);

void scale_add_f32(ThreadPool& pool,
                   const float* x, float* y, const ScaleAddParams& p);

void bias_add_f32(ThreadPool& pool,
                  const float* bias, float* y, const BiasAddParams& p);

void hc_norm_f32(ThreadPool& pool, SimdLevel simd,
                 const float* h, const float* w, float* n_out, const HcParams& p);

void hc_mix_f32(ThreadPool& pool, SimdLevel simd,
                const float* n_in, const float* gate, float* x_out, const HcParams& p);

void hc_write_f32(ThreadPool& pool, SimdLevel simd,
                  const float* y, const float* inj, float* h, const HcParams& p);

bool hc_read_fused_f32(ThreadPool& pool, const CpuFeatures& features,
                       float* h, const float* prev_y, const float* prev_inj,
                       const float* w_norm, const void* w_down_inj, const void* w_up,
                       float* x_out, float* inj_out, const HcParams& p);

void sigmoid_mul_f32(ThreadPool& pool, SimdLevel simd,
                     const float* gate, float* y, const SigmoidMulParams& p);

} // namespace si::cpu
