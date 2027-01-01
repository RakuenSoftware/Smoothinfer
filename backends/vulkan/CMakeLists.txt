set(SI_VK_SHADERS
  add
  add_rmsnorm
  argmax
  f32_to_f16
  f32_to_q8_1
  f32_to_w8a8_i8
  silu_mul
  silu_mul_f16
  rmsnorm
  softmax
  rope
  gemm
  gemm_dense_gemv
  gemm_quant
  gemm_quant_q8_0
  gemm_quant_q4_k
  gemm_quant_q5_k
  gemm_quant_q6_k
  gemm_quant_nvfp4
  gemm_quant_iq3_xxs
  gemm_quant_iq4_xs
  gemm_quant_q8_0_mrow
  gemm_quant_q8_0_dp4a
  gemm_w8a8_dp4a
  gemm_w8a8_wmma
  gemm_quant_k_dp4a
  gemm_quant_q4_k_mrow
  gemm_quant_q5_k_mrow
  gemm_quant_q6_k_mrow
  gemm_quant_nvfp4_mrow
  gemm_quant_qkv_q4_k
  gemm_quant_qkv_q8_0
  gemm_quant_qkv_nvfp4
  gemm_quant_gate_up_silu_q4_k
  gemm_quant_gate_up_silu_q8_0
  gemm_quant_gate_up_silu_nvfp4
  gemm_quant_wmma_m16
  gemm_quant_wmma
  gemm_quant_nvfp4_wmma
  attention
  attention_prefill
  attention_prefill_qs
  attention_prefill_wmma
  attention_prefill_wmma_hd512
  attention_prefill_wmma_i8
  attention_splitk
  attention_splitk_gqa
  attention_splitk_gqa_dp4a
  attention_kpc_splitk
  attention_kpc_splitk_dp4a
  attention_kpc_prefill
  attention_reduce
  kv_store
  kv_store_kpc_k
  kv_store_kpc_v
  rht_heads
  qk_norm_rope
  qk_norm_rope_kv_store
  embedding
  scale_bias_add
  hc_ops
  hc_norm_q8
  gdn_step
  hc_fused_q8_0
  hc_fused_q8_0_dp4a
  moe_topk_softmax
  moe_gate_up_act_nvfp4
  moe_down_reduce_nvfp4
  moe_gate_up_act_quant
  moe_down_reduce_quant
  moe_gate_up_act_dp4a
  moe_down_reduce_dp4a
  moe_group_experts
  moe_gate_up_grouped_dp4a
  moe_down_grouped_dp4a
  moe_gate_up_grouped_nvfp4_wmma
  moe_down_grouped_nvfp4_wmma
  moe_reduce_slots
)

set(SI_VK_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${SI_VK_GEN_DIR}")

set(SI_VK_GENERATED_HEADERS "")
foreach(SHADER ${SI_VK_SHADERS})
  set(SRC_COMP "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${SHADER}.comp")
  set(OUT_SPV  "${SI_VK_GEN_DIR}/${SHADER}.spv")
  set(OUT_HPP  "${SI_VK_GEN_DIR}/${SHADER}_spv.hpp")

  add_custom_command(
    OUTPUT "${OUT_SPV}"
    COMMAND "${GLSLC_EXECUTABLE}" -O --target-env=vulkan1.3 -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders" "${SRC_COMP}" -o "${OUT_SPV}"
    DEPENDS "${SRC_COMP}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/quant_common.glsl" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/nvfp4_common.glsl" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/wmma_common.glsl"
    COMMENT "Compiling Vulkan shader ${SHADER}.comp -> ${SHADER}.spv"
    VERBATIM
  )

  add_custom_command(
    OUTPUT "${OUT_HPP}"
    COMMAND "${CMAKE_COMMAND}"
            "-DINPUT_SPV=${OUT_SPV}"
            "-DOUTPUT_HPP=${OUT_HPP}"
            "-DSYMBOL_NAME=${SHADER}_spv"
            -P "${CMAKE_SOURCE_DIR}/cmake/EmbedSpirv.cmake"
    DEPENDS "${OUT_SPV}" "${CMAKE_SOURCE_DIR}/cmake/EmbedSpirv.cmake"
    COMMENT "Embedding SPIR-V header ${SHADER}_spv.hpp"
    VERBATIM
  )

  list(APPEND SI_VK_GENERATED_HEADERS "${OUT_HPP}")
endforeach()


# Compile high-precision 15-bit Q variant of attention_prefill_wmma_i8 for unscaled (scale > 0.25) attention
set(HI_OUT_SPV "${SI_VK_GEN_DIR}/attention_prefill_wmma_i8_hi.spv")
set(HI_OUT_HPP "${SI_VK_GEN_DIR}/attention_prefill_wmma_i8_hi_spv.hpp")
add_custom_command(
  OUTPUT "${HI_OUT_SPV}"
  COMMAND "${GLSLC_EXECUTABLE}" -O --target-env=vulkan1.3 -DSI_VK_HI_PREC_Q=1 -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/attention_prefill_wmma_i8.comp" -o "${HI_OUT_SPV}"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/attention_prefill_wmma_i8.comp" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/quant_common.glsl"
  COMMENT "Compiling Vulkan shader attention_prefill_wmma_i8.comp (-DSI_VK_HI_PREC_Q=1) -> attention_prefill_wmma_i8_hi.spv"
  VERBATIM
)
add_custom_command(
  OUTPUT "${HI_OUT_HPP}"
  COMMAND "${CMAKE_COMMAND}" "-DINPUT_SPV=${HI_OUT_SPV}" "-DOUTPUT_HPP=${HI_OUT_HPP}" "-DSYMBOL_NAME=attention_prefill_wmma_i8_hi_spv" -P "${CMAKE_SOURCE_DIR}/cmake/EmbedSpirv.cmake"
  DEPENDS "${HI_OUT_SPV}" "${CMAKE_SOURCE_DIR}/cmake/EmbedSpirv.cmake"
  COMMENT "Embedding SPIR-V header attention_prefill_wmma_i8_hi_spv.hpp"
  VERBATIM
)
list(APPEND SI_VK_GENERATED_HEADERS "${HI_OUT_HPP}")

add_library(si_vulkan MODULE
  vulkan_backend.cpp
  vulkan_gemm_moe.cpp
  vulkan_attn_gdn.cpp
  ${SI_VK_GENERATED_HEADERS}
)

set_target_properties(si_vulkan PROPERTIES
  PREFIX "lib"
  OUTPUT_NAME "si_vulkan"
  LIBRARY_OUTPUT_DIRECTORY "${SI_BACKENDS_OUTPUT_DIR}"
)

target_include_directories(si_vulkan PRIVATE
  "${CMAKE_SOURCE_DIR}/include"
  "${SI_VK_GEN_DIR}"
)

target_link_libraries(si_vulkan PRIVATE
  Vulkan::Vulkan
  Threads::Threads
  si_warnings
)

target_compile_definitions(si_vulkan PRIVATE
  SI_VERSION_STRING="${PROJECT_VERSION}"
)
