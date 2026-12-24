enable_language(CUDA)

if(NOT SI_CUDA_ARCHITECTURES)
  # Cover Turing (75), Ampere (80/86), Ada (89), Hopper (90), and Blackwell RTX 5080 (120a on CUDA 12.8+).
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
    set(SI_CUDA_ARCHITECTURES "75;80;86;89;90;120a")
  else()
    set(SI_CUDA_ARCHITECTURES "75;80;86;89;90")
  endif()
endif()

add_library(si_cuda MODULE
  cuda_backend.cu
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
