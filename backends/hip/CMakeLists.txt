find_package(hip QUIET PATHS /opt/rocm /opt/rocm/lib/cmake/hip /usr/lib/cmake/hip)
if(NOT hip_FOUND)
  find_program(HIPCC_EXECUTABLE hipcc PATHS /opt/rocm/bin /usr/bin)
  if(NOT HIPCC_EXECUTABLE)
    message(FATAL_ERROR "SI_WITH_HIP enabled, but neither hip CMake package nor hipcc was found")
  endif()
endif()

if(NOT SI_HIP_TARGETS)
  # Mixed-ISA AMD: Vega-20 MI50/MI60/Radeon VII (gfx906), CDNA1/2/3 (gfx908/90a/942),
  # RDNA2 (gfx1030), RDNA3 desktop+APU (gfx1100..1103, gfx1150/1151), RDNA4 (gfx1200/1201).
  set(SI_HIP_TARGETS "gfx906;gfx908;gfx90a;gfx942;gfx1030;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1200;gfx1201")
endif()

enable_language(HIP)

add_library(si_hip MODULE
  hip_backend.hip
)

set_target_properties(si_hip PROPERTIES
  PREFIX "lib"
  OUTPUT_NAME "si_hip"
  LIBRARY_OUTPUT_DIRECTORY "${SI_BACKENDS_OUTPUT_DIR}"
  HIP_STANDARD 20
  HIP_STANDARD_REQUIRED ON
  HIP_ARCHITECTURES "${SI_HIP_TARGETS}"
  POSITION_INDEPENDENT_CODE ON
)

target_include_directories(si_hip PRIVATE
  "${CMAKE_SOURCE_DIR}/include"
)

target_link_libraries(si_hip PRIVATE
  Threads::Threads
)

if(TARGET hip::device)
  target_link_libraries(si_hip PRIVATE hip::device)
elseif(TARGET hip::host)
  target_link_libraries(si_hip PRIVATE hip::host)
endif()

target_compile_definitions(si_hip PRIVATE
  SI_VERSION_STRING="${PROJECT_VERSION}"
)

target_compile_options(si_hip PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:-munsafe-fp-atomics>
)
