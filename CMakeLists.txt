cmake_minimum_required(VERSION 3.25)
project(Smoothinfer VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

set(SI_WITH_VULKAN "AUTO" CACHE STRING "ON | OFF | AUTO -- build Vulkan compute backend plugin")
set_property(CACHE SI_WITH_VULKAN PROPERTY STRINGS ON OFF AUTO)

set(SI_WITH_XDNA "AUTO" CACHE STRING "ON | OFF | AUTO -- build AMD XDNA NPU backend plugin")
set_property(CACHE SI_WITH_XDNA PROPERTY STRINGS ON OFF AUTO)

set(SI_WITH_CUDA "AUTO" CACHE STRING "ON | OFF | AUTO -- build NVIDIA CUDA backend plugin")
set_property(CACHE SI_WITH_CUDA PROPERTY STRINGS ON OFF AUTO)
set(SI_CUDA_ARCHITECTURES "" CACHE STRING "Semicolon-separated CUDA SM architectures (e.g. 75;80;86;89;90;120)")

set(SI_WITH_HIP "AUTO" CACHE STRING "ON | OFF | AUTO -- build AMD HIP/ROCm backend plugin")
set_property(CACHE SI_WITH_HIP PROPERTY STRINGS ON OFF AUTO)
set(SI_HIP_TARGETS "" CACHE STRING "Semicolon-separated AMD HIP targets (e.g. gfx906;gfx1100;gfx1103;gfx1201)")

set(SI_WITH_XPU "AUTO" CACHE STRING "ON | OFF | AUTO -- build Intel SYCL/XPU backend plugin")
set_property(CACHE SI_WITH_XPU PROPERTY STRINGS ON OFF AUTO)
set(SI_XPU_TARGETS "" CACHE STRING "Optional Intel SYCL AOT targets (e.g. spir64_gen)")

set(SI_WITH_INTEL_NPU "AUTO" CACHE STRING "ON | OFF | AUTO -- build Intel NPU (intel_vpu) backend plugin")
set_property(CACHE SI_WITH_INTEL_NPU PROPERTY STRINGS ON OFF AUTO)

option(SI_BUILD_TESTS "Build the Smoothinfer test suite" ON)
option(SI_ASAN "Build with AddressSanitizer + UndefinedBehaviorSanitizer" OFF)

if(SI_ASAN)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

set(SI_BACKENDS_OUTPUT_DIR "${CMAKE_BINARY_DIR}/backends")
file(MAKE_DIRECTORY "${SI_BACKENDS_OUTPUT_DIR}")

# Common warning flags for Smoothinfer targets
add_library(si_warnings INTERFACE)
target_compile_options(si_warnings INTERFACE
  -Wall -Wextra -Wpedantic -Wno-unused-parameter
)

find_package(Threads REQUIRED)

# ---------------------------------------------------------------------------
# Vendor-neutral core library (zero GPU/NPU link dependencies)
# ---------------------------------------------------------------------------
add_library(smoothinfer_core STATIC
  src/core/log.cpp
  src/core/json.cpp
  src/core/thread_pool.cpp
  src/hal/registry.cpp
  src/hal/probe.cpp
  src/comm/transfer.cpp
  src/comm/comm_group.cpp
  src/model/quant.cpp
  src/model/quant_q8_1.cpp
  src/model/mmap_file.cpp
  src/model/gguf.cpp
  src/model/safetensors.cpp
  src/model/rad.cpp
  src/model/basalt.cpp
  src/model/strata.cpp
  src/model/onnx.cpp
  src/model/pytorch.cpp
  src/model/loader.cpp
  src/model/tokenizer.cpp
  src/model/chat_template.cpp
  src/plan/planner.cpp
  src/plan/tuner.cpp
  src/runtime/kv_cache.cpp
  src/runtime/kv_quant.cpp
  src/runtime/qs.cpp
  src/runtime/gdn.cpp
  src/runtime/qwen4_ple.cpp
  src/runtime/lora.cpp
  src/runtime/cvec.cpp
  src/runtime/vision.cpp
  src/runtime/mm_ops.cpp
  src/runtime/audio.cpp
  src/runtime/kld.cpp
  src/runtime/grammar.cpp
  src/runtime/sampler.cpp
  src/runtime/session_cache.cpp
  src/runtime/scheduler.cpp
  src/runtime/batch_scheduler.cpp
  src/runtime/disagg.cpp
  src/runtime/speculative.cpp
  src/arch/transformer.cpp
  src/arch/transformer_state.cpp
  src/arch/transformer_generate.cpp
  src/arch/transformer_layers.cpp
  src/arch/transformer_ffn.cpp
  src/arch/transformer_tp2.cpp
  src/arch/transformer_tp2_load.cpp
  src/arch/transformer_tp2_moe.cpp
  src/arch/transformer_inkling2.cpp
  src/arch/transformer_hy4_flash.cpp
  src/arch/transformer_embed.cpp
  src/arch/transformer_speculative.cpp
  src/arch/transformer_moe.cpp
  src/arch/transformer_load.cpp
  src/arch/transformer_mtp.cpp
  src/arch/mtp_qwen4.cpp
  src/arch/dflash2.cpp
  src/arch/gemma4_assistant.cpp
  src/server/http.cpp
  src/server/api.cpp
  backends/cpu/cpu_backend.cpp
  backends/cpu/cpu_kernels.cpp
  backends/cpu/cpu_attention.cpp
  backends/cpu/cpu_gemm_quant.cpp
  backends/cpu/cpu_moe.cpp
)

target_include_directories(smoothinfer_core
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/backends"
)

find_path(SI_ZSTD_INCLUDE_DIR NAMES zstd.h)
find_library(SI_ZSTD_LIBRARY NAMES zstd)
if(SI_ZSTD_INCLUDE_DIR AND SI_ZSTD_LIBRARY)
  message(STATUS "Smoothinfer: Found libzstd (${SI_ZSTD_LIBRARY}) — enabling compressed .strata manifests")
  set(SI_HAVE_ZSTD TRUE)
else()
  message(STATUS "Smoothinfer: libzstd not found — .strata ZSTD manifest decompression disabled")
  set(SI_HAVE_ZSTD FALSE)
endif()

target_link_libraries(smoothinfer_core
  PUBLIC
    Threads::Threads
    ${CMAKE_DL_LIBS}
  PRIVATE
    si_warnings
)

if(SI_HAVE_ZSTD)
  target_include_directories(smoothinfer_core PRIVATE "${SI_ZSTD_INCLUDE_DIR}")
  target_link_libraries(smoothinfer_core PRIVATE "${SI_ZSTD_LIBRARY}")
  target_compile_definitions(smoothinfer_core PRIVATE SI_HAVE_ZSTD=1)
endif()

find_path(SI_ZLIB_INCLUDE_DIR NAMES zlib.h)
find_library(SI_ZLIB_LIBRARY NAMES z)
if(SI_ZLIB_INCLUDE_DIR AND SI_ZLIB_LIBRARY)
  message(STATUS "Smoothinfer: Found zlib (${SI_ZLIB_LIBRARY}) — enabling DEFLATE-compressed PyTorch ZIP archives")
  target_include_directories(smoothinfer_core PRIVATE "${SI_ZLIB_INCLUDE_DIR}")
  target_link_libraries(smoothinfer_core PRIVATE "${SI_ZLIB_LIBRARY}")
  target_compile_definitions(smoothinfer_core PRIVATE SI_HAVE_ZLIB=1)
else()
  message(STATUS "Smoothinfer: zlib not found — DEFLATE-compressed PyTorch ZIP archives disabled")
endif()

target_compile_definitions(smoothinfer_core
  PUBLIC
    SI_VERSION_STRING="${PROJECT_VERSION}"
    SI_DEFAULT_BACKENDS_DIR="${SI_BACKENDS_OUTPUT_DIR}"
)

# ---------------------------------------------------------------------------
# Main CLI binary
# ---------------------------------------------------------------------------
add_executable(smoothinfer
  src/main.cpp
)

target_include_directories(smoothinfer PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_link_libraries(smoothinfer PRIVATE
  smoothinfer_core
  si_warnings
)

# ---------------------------------------------------------------------------
# Optional Backend Plugin: Vulkan Compute (libsi_vulkan.so)
# ---------------------------------------------------------------------------
set(SI_HAVE_VULKAN FALSE)
if(NOT SI_WITH_VULKAN STREQUAL "OFF")
  find_package(Vulkan QUIET)
  find_program(GLSLC_EXECUTABLE glslc)
  if(Vulkan_FOUND AND GLSLC_EXECUTABLE)
    set(SI_HAVE_VULKAN TRUE)
  elseif(SI_WITH_VULKAN STREQUAL "ON")
    message(FATAL_ERROR "SI_WITH_VULKAN=ON requested, but Vulkan (${Vulkan_FOUND}) or glslc (${GLSLC_EXECUTABLE}) not found")
  else()
    message(STATUS "Smoothinfer: Vulkan backend disabled (Vulkan_FOUND=${Vulkan_FOUND}, glslc=${GLSLC_EXECUTABLE})")
  endif()
endif()

if(SI_HAVE_VULKAN)
  message(STATUS "Smoothinfer: Building Vulkan compute backend plugin (glslc: ${GLSLC_EXECUTABLE})")
  add_subdirectory(backends/vulkan)
endif()

# ---------------------------------------------------------------------------
# Optional Backend Plugin: AMD XDNA NPU (libsi_xdna.so)
# ---------------------------------------------------------------------------
set(SI_HAVE_XDNA FALSE)
if(NOT SI_WITH_XDNA STREQUAL "OFF")
  find_path(SI_AMDXDNA_INCLUDE_DIR NAMES drm/amdxdna_accel.h)
  if(SI_AMDXDNA_INCLUDE_DIR)
    set(SI_HAVE_XDNA TRUE)
  elseif(SI_WITH_XDNA STREQUAL "ON")
    message(FATAL_ERROR "SI_WITH_XDNA=ON requested, but <drm/amdxdna_accel.h> not found")
  else()
    message(STATUS "Smoothinfer: AMD XDNA backend disabled (<drm/amdxdna_accel.h> not found)")
  endif()
endif()

if(SI_HAVE_XDNA)
  message(STATUS "Smoothinfer: Building AMD XDNA NPU backend plugin")
  add_subdirectory(backends/xdna)
endif()

# ---------------------------------------------------------------------------
# Optional Backend Plugin: NVIDIA CUDA (libsi_cuda.so)
# ---------------------------------------------------------------------------
set(SI_HAVE_CUDA FALSE)
if(NOT SI_WITH_CUDA STREQUAL "OFF")
  find_package(CUDAToolkit QUIET)
  find_program(NVCC_EXECUTABLE nvcc)
  if(CUDAToolkit_FOUND AND NVCC_EXECUTABLE)
    set(SI_HAVE_CUDA TRUE)
  elseif(SI_WITH_CUDA STREQUAL "ON")
    message(FATAL_ERROR "SI_WITH_CUDA=ON requested, but CUDAToolkit (${CUDAToolkit_FOUND}) or nvcc (${NVCC_EXECUTABLE}) not found")
  else()
    message(STATUS "Smoothinfer: NVIDIA CUDA backend disabled (CUDAToolkit_FOUND=${CUDAToolkit_FOUND}, nvcc=${NVCC_EXECUTABLE})")
  endif()
endif()

if(SI_HAVE_CUDA)
  message(STATUS "Smoothinfer: Building NVIDIA CUDA backend plugin (nvcc: ${NVCC_EXECUTABLE})")
  add_subdirectory(backends/cuda)
endif()

# ---------------------------------------------------------------------------
# Optional Backend Plugin: AMD HIP / ROCm (libsi_hip.so)
# ---------------------------------------------------------------------------
set(SI_HAVE_HIP FALSE)
if(NOT SI_WITH_HIP STREQUAL "OFF")
  find_program(HIPCC_EXECUTABLE hipcc PATHS /opt/rocm/bin /usr/bin)
  if(HIPCC_EXECUTABLE)
    set(SI_HAVE_HIP TRUE)
  elseif(SI_WITH_HIP STREQUAL "ON")
    message(FATAL_ERROR "SI_WITH_HIP=ON requested, but hipcc not found")
  else()
    message(STATUS "Smoothinfer: AMD HIP backend disabled (hipcc not found)")
  endif()
endif()

if(SI_HAVE_HIP)
  message(STATUS "Smoothinfer: Building AMD HIP backend plugin (hipcc: ${HIPCC_EXECUTABLE})")
  add_subdirectory(backends/hip)
endif()

# ---------------------------------------------------------------------------
# Optional Backend Plugin: Intel SYCL / XPU (libsi_xpu.so)
# ---------------------------------------------------------------------------
set(SI_HAVE_XPU FALSE)
if(NOT SI_WITH_XPU STREQUAL "OFF")
  if(CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM")
    set(SI_HAVE_XPU TRUE)
  elseif(SI_WITH_XPU STREQUAL "ON")
    message(FATAL_ERROR "SI_WITH_XPU=ON requested, but IntelLLVM (icpx) compiler is not active")
  else()
    message(STATUS "Smoothinfer: Intel XPU/SYCL backend disabled (requires CMAKE_CXX_COMPILER=icpx)")
  endif()
endif()

if(SI_HAVE_XPU)
  message(STATUS "Smoothinfer: Building Intel XPU/SYCL backend plugin")
  add_subdirectory(backends/xpu)
endif()

# ---------------------------------------------------------------------------
# Optional Backend Plugin: Intel NPU / intel_vpu (libsi_intel_npu.so)
# ---------------------------------------------------------------------------
set(SI_HAVE_INTEL_NPU FALSE)
if(NOT SI_WITH_INTEL_NPU STREQUAL "OFF")
  find_path(SI_IVPU_INCLUDE_DIR NAMES drm/ivpu_accel.h)
  if(SI_IVPU_INCLUDE_DIR)
    set(SI_HAVE_INTEL_NPU TRUE)
  elseif(SI_WITH_INTEL_NPU STREQUAL "ON")
    message(FATAL_ERROR "SI_WITH_INTEL_NPU=ON requested, but <drm/ivpu_accel.h> not found")
  else()
    message(STATUS "Smoothinfer: Intel NPU backend disabled (<drm/ivpu_accel.h> not found)")
  endif()
endif()

if(SI_HAVE_INTEL_NPU)
  message(STATUS "Smoothinfer: Building Intel NPU (intel_vpu) backend plugin")
  add_subdirectory(backends/intel_npu)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(SI_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
