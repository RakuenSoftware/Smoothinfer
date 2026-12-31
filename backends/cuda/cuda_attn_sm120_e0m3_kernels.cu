// Blackwell SM120/SM121 Native E0M3 (Signed-Magnitude INT4, {-7..+7}) Attention Kernels.
// Compiled directly to sm_120a / sm_121a CUBIN and SASS-patched by tools/patch_sm120_e0m3_cubin.py
// (OMMA.SF hi |= 0x8000 -> operand B = E0M3 INT4, operand A = E2M1 FP4, UE4M3.4X block scales).
// Only KV_DT == 9 (Q8_0 K via IMMA.16832) and KV_DT == 10 (FP16 K via HMMA.16816) are instantiated
// here so that 100% of OMMA.SF instructions in every kernel are PV contractions (E2M1 P x E0M3 V).
#include "cuda_attn_sm120_common.cuh"

#define SI_DEF_E0M3_PRE(HD, DT, M, SK, SK_B)                                                     \
extern "C" __global__ void __launch_bounds__(256, ((HD == 64u) || (HD == 128u && DT == 9u)) ? 2 : 1) \
si_e0m3_pre_##HD##_##DT##_m##M##_sk##SK(                                                         \
    const float* __restrict__ Q, const uint32_t* __restrict__ K,                                 \
    const uint32_t* __restrict__ V, float* __restrict__ O,                                       \
    uint32_t seq_q, uint32_t seq_kv, uint32_t n_heads,                                           \
    uint32_t n_kv_heads, uint32_t pos_offset,                                                    \
    float scale, uint32_t causal, uint32_t sliding_window,                                       \
    float logit_softcap, uint32_t g_pack,                                                        \
    uint32_t num_splits, float* __restrict__ PartialO,                                           \
    float* __restrict__ PartialML, const uint32_t* __restrict__ pos_ptr) {                       \
    si::gpu::sm120_prefill_body<HD, DT, SK_B, true, 4, M>(                                       \
        Q, K, V, O, seq_q, seq_kv, n_heads, n_kv_heads, pos_offset,                              \
        scale, causal, sliding_window, logit_softcap, g_pack,                                    \
        num_splits, PartialO, PartialML, pos_ptr);                                               \
}

#define SI_DEF_E0M3_PRE_PAIR(HD, DT, M)   \
    SI_DEF_E0M3_PRE(HD, DT, M, 0, false)  \
    SI_DEF_E0M3_PRE(HD, DT, M, 1, true)

#define SI_DEF_E0M3_DEC(HD, DT, M, SK, SK_B, R1, R1_B)                                           \
extern "C" __global__ void __launch_bounds__(                                                    \
    si::gpu::sm120_dec_warps<HD, DT>() * 32u,                                                    \
    (!R1_B && HD <= 128u) ? 4 : ((HD <= 128u || (HD == 256u && DT != 10u && !R1_B)) ? 2 : 1))    \
si_e0m3_dec_##HD##_##DT##_m##M##_sk##SK##_r##R1(                                                 \
    const float* __restrict__ Q, const uint32_t* __restrict__ K,                                 \
    const uint32_t* __restrict__ V, float* __restrict__ O,                                       \
    uint32_t seq_q, uint32_t seq_kv, uint32_t n_heads,                                           \
    uint32_t n_kv_heads, uint32_t pos_offset,                                                    \
    float scale, uint32_t causal, uint32_t sliding_window,                                       \
    float logit_softcap, uint32_t num_splits,                                                    \
    float* __restrict__ PartialO, float* __restrict__ PartialML,                                 \
    const uint32_t* __restrict__ pos_ptr) {                                                      \
    si::gpu::sm120_decode_body<HD, DT, SK_B, R1_B, M>(                                           \
        Q, K, V, O, seq_q, seq_kv, n_heads, n_kv_heads, pos_offset,                              \
        scale, causal, sliding_window, logit_softcap, num_splits,                                \
        PartialO, PartialML, pos_ptr);                                                           \
}

#define SI_DEF_E0M3_DEC_QUAD(HD, DT, M)           \
    SI_DEF_E0M3_DEC(HD, DT, M, 0, false, 0, false) \
    SI_DEF_E0M3_DEC(HD, DT, M, 0, false, 1, true)  \
    SI_DEF_E0M3_DEC(HD, DT, M, 1, true,  0, false) \
    SI_DEF_E0M3_DEC(HD, DT, M, 1, true,  1, true)

#define SI_DEF_E0M3_ALL_FOR_HD(HD) \
    SI_DEF_E0M3_PRE_PAIR(HD, 9,  1) \
    SI_DEF_E0M3_PRE_PAIR(HD, 9,  2) \
    SI_DEF_E0M3_PRE_PAIR(HD, 9,  3) \
    SI_DEF_E0M3_PRE_PAIR(HD, 10, 1) \
    SI_DEF_E0M3_PRE_PAIR(HD, 10, 2) \
    SI_DEF_E0M3_PRE_PAIR(HD, 10, 3) \
    SI_DEF_E0M3_DEC_QUAD(HD, 9,  1) \
    SI_DEF_E0M3_DEC_QUAD(HD, 9,  2) \
    SI_DEF_E0M3_DEC_QUAD(HD, 9,  3) \
    SI_DEF_E0M3_DEC_QUAD(HD, 10, 1) \
    SI_DEF_E0M3_DEC_QUAD(HD, 10, 2) \
    SI_DEF_E0M3_DEC_QUAD(HD, 10, 3)

SI_DEF_E0M3_ALL_FOR_HD(64)
SI_DEF_E0M3_ALL_FOR_HD(128)
SI_DEF_E0M3_ALL_FOR_HD(256)
SI_DEF_E0M3_ALL_FOR_HD(512)

// Instruction-level startup self-test kernel for patched OMMA.SF (E2M1 x E0M3).
// Patched by tools/patch_sm120_e0m3_cubin.py identically to all production kernels.
extern "C" __global__ void si_e0m3_selftest(
    const uint32_t* __restrict__ A,
    const uint32_t* __restrict__ B,
    const uint32_t* __restrict__ sfa,
    const uint32_t* __restrict__ sfb,
    float* __restrict__ D) {
    const uint32_t lane = threadIdx.x & 31u;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    si::gpu::fa2_mma_m16n8k64_e2m1(
        d0, d1, d2, d3,
        A[lane * 4u + 0u], A[lane * 4u + 1u], A[lane * 4u + 2u], A[lane * 4u + 3u],
        B[lane * 2u + 0u], B[lane * 2u + 1u],
        sfa[lane], sfb[lane]);
    D[lane * 4u + 0u] = d0;
    D[lane * 4u + 1u] = d1;
    D[lane * 4u + 2u] = d2;
    D[lane * 4u + 3u] = d3;
}
