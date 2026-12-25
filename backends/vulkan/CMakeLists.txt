set(SI_VK_SHADERS
  add
  silu_mul
  rmsnorm
  softmax
  rope
  gemm
  gemm_quant
  attention
  attention_prefill
  attention_splitk
  attention_reduce
  kv_store
  qk_norm_rope
  embedding
  scale_bias_add
)

set(SI_VK_SHADERS_13
  gemm_quant_wmma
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
    COMMAND "${GLSLC_EXECUTABLE}" -O --target-env=vulkan1.2 "${SRC_COMP}" -o "${OUT_SPV}"
    DEPENDS "${SRC_COMP}"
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

foreach(SHADER ${SI_VK_SHADERS_13})
  set(SRC_COMP "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${SHADER}.comp")
  set(OUT_SPV  "${SI_VK_GEN_DIR}/${SHADER}.spv")
  set(OUT_HPP  "${SI_VK_GEN_DIR}/${SHADER}_spv.hpp")

  add_custom_command(
    OUTPUT "${OUT_SPV}"
    COMMAND "${GLSLC_EXECUTABLE}" -O --target-env=vulkan1.3 "${SRC_COMP}" -o "${OUT_SPV}"
    DEPENDS "${SRC_COMP}"
    COMMENT "Compiling Vulkan 1.3 shader ${SHADER}.comp -> ${SHADER}.spv"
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

add_library(si_vulkan MODULE
  vulkan_backend.cpp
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
