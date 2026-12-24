add_library(si_intel_npu MODULE
  intel_npu_backend.cpp
)

set_target_properties(si_intel_npu PROPERTIES
  PREFIX "lib"
  OUTPUT_NAME "si_intel_npu"
  LIBRARY_OUTPUT_DIRECTORY "${SI_BACKENDS_OUTPUT_DIR}"
)

target_include_directories(si_intel_npu PRIVATE
  "${CMAKE_SOURCE_DIR}/include"
  "/usr/include/libdrm"
)

target_link_libraries(si_intel_npu PRIVATE
  Threads::Threads
  si_warnings
)

target_compile_definitions(si_intel_npu PRIVATE
  SI_VERSION_STRING="${PROJECT_VERSION}"
)
