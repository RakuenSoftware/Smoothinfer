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

add_library(si_cuda MODULE
  cuda_backend.cu
  cuda_attn_dflash.cu
  cuda_attn_sm120_fp4.cu
  cuda_gemm.cu
  cuda_gemm_sm120_fp4.cu
  cuda_moe_hc_gdn.cu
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
)

target_link_libraries(si_cuda PRIVATE
  CUDA::cudart
  CUDA::cublas
  CUDA::cublasLt
  Threads::Threads
)

target_compile_definitions(si_cuda PRIVATE
  SI_VERSION_STRING="${PROJECT_VERSION}"
)
