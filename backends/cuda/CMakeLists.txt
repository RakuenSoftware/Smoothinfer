enable_language(CUDA)

if(NOT SI_CUDA_ARCHITECTURES)
  # Cover Pascal (60/61), Volta (70), Turing (75), Ampere (80/86/87), Ada (89), Hopper (90),
  # and all Blackwell SKUs: datacenter (100a/103a), RTX 50-series / PRO (120a), DGX Spark GB10 (121a).
  # Note: CUDA 13.0+ dropped Pascal/Volta (<75) from nvcc.
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "13.0")
    set(SI_CUDA_ARCHITECTURES "75;80;86;87;89;90;100a;103a;120a;121a")
  elseif(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
    set(SI_CUDA_ARCHITECTURES "60;61;70;75;80;86;87;89;90;100a;120a;121a")
  else()
    set(SI_CUDA_ARCHITECTURES "60;61;70;75;80;86;87;89;90")
  endif()
endif()

set(SI_CUDA_E0M3_GEN_HEADERS "")
set(SI_CUDA_E0M3_DEFS "")
set(SI_CUDA_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")

if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
  find_package(Python3 COMPONENTS Interpreter QUIET)
  set(_si_py "${Python3_EXECUTABLE}")
  if(NOT _si_py)
    set(_si_py "python3")
  endif()

  foreach(_e0_arch 120a 121a)
    if("${_e0_arch}" IN_LIST SI_CUDA_ARCHITECTURES)
      file(MAKE_DIRECTORY "${SI_CUDA_GEN_DIR}")
      set(_cubin "${SI_CUDA_GEN_DIR}/sm${_e0_arch}_e0m3.cubin")
      set(_hdr   "${SI_CUDA_GEN_DIR}/sm${_e0_arch}_e0m3_cubin.h")
      add_custom_command(
        OUTPUT "${_cubin}"
        COMMAND "${CMAKE_CUDA_COMPILER}" -cubin -arch=sm_${_e0_arch} -O3 -std=c++20
                --expt-relaxed-constexpr
                -I "${CMAKE_SOURCE_DIR}/include"
                -I "${CMAKE_CURRENT_SOURCE_DIR}"
                "${CMAKE_CURRENT_SOURCE_DIR}/cuda_attn_sm120_e0m3_kernels.cu"
                -o "${_cubin}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cuda_attn_sm120_e0m3_kernels.cu"
                "${CMAKE_CURRENT_SOURCE_DIR}/cuda_attn_sm120_common.cuh"
        COMMENT "Compiling Blackwell sm_${_e0_arch} native E0M3 attention CUBIN"
        VERBATIM
      )
      add_custom_command(
        OUTPUT "${_hdr}"
        COMMAND "${_si_py}" "${CMAKE_SOURCE_DIR}/tools/patch_sm120_e0m3_cubin.py"
                --in "${_cubin}" --out-header "${_hdr}" --var "kSm${_e0_arch}E0m3Cubin"
        DEPENDS "${_cubin}" "${CMAKE_SOURCE_DIR}/tools/patch_sm120_e0m3_cubin.py"
        COMMENT "Patching sm_${_e0_arch} OMMA.SF -> E2M1xE0M3 & generating header"
        VERBATIM
      )
      list(APPEND SI_CUDA_E0M3_GEN_HEADERS "${_hdr}")
      if(_e0_arch STREQUAL "120a")
        list(APPEND SI_CUDA_E0M3_DEFS "SI_HAS_SM120_E0M3_CUBIN=1")
      elseif(_e0_arch STREQUAL "121a")
        list(APPEND SI_CUDA_E0M3_DEFS "SI_HAS_SM121_E0M3_CUBIN=1")
      endif()
    endif()
  endforeach()
endif()

add_library(si_cuda MODULE
  cuda_backend.cu
  cuda_attn_dflash.cu
  cuda_attn_sm120_fp4.cu
  cuda_gemm.cu
  cuda_gemm_sm120_fp4.cu
  cuda_moe_hc_gdn.cu
  ${SI_CUDA_E0M3_GEN_HEADERS}
)

set_target_properties(si_cuda PROPERTIES
  PREFIX "lib"
  OUTPUT_NAME "si_cuda"
  LIBRARY_OUTPUT_DIRECTORY "${SI_BACKENDS_OUTPUT_DIR}"
  CUDA_STANDARD 20
  CUDA_STANDARD_REQUIRED ON
  CUDA_ARCHITECTURES "${SI_CUDA_ARCHITECTURES}"
  POSITION_INDEPENDENT_CODE ON
)

target_include_directories(si_cuda PRIVATE
  "${CMAKE_SOURCE_DIR}/include"
  "${SI_CUDA_GEN_DIR}"
)

target_link_libraries(si_cuda PRIVATE
  CUDA::cudart
  CUDA::cublas
  CUDA::cublasLt
  Threads::Threads
)

target_compile_definitions(si_cuda PRIVATE
  SI_VERSION_STRING="${PROJECT_VERSION}"
  ${SI_CUDA_E0M3_DEFS}
)
