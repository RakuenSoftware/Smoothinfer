add_library(si_xdna MODULE
  xdna_backend.cpp
)

set_target_properties(si_xdna PROPERTIES
  PREFIX "lib"
  OUTPUT_NAME "si_xdna"
  LIBRARY_OUTPUT_DIRECTORY "${SI_BACKENDS_OUTPUT_DIR}"
)

target_include_directories(si_xdna PRIVATE
  "${CMAKE_SOURCE_DIR}/include"
  "/usr/include/libdrm"
)

target_link_libraries(si_xdna PRIVATE
  Threads::Threads
  si_warnings
)

set(SI_XDNA_PREBUILT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kernels/prebuilt/npu1")
target_compile_definitions(si_xdna PRIVATE
  SI_VERSION_STRING="${PROJECT_VERSION}"
  SI_XDNA_DEFAULT_KERNEL_DIR="${SI_XDNA_PREBUILT_DIR}"
)

if(EXISTS "${SI_XDNA_PREBUILT_DIR}")
  add_custom_command(TARGET si_xdna POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SI_BACKENDS_OUTPUT_DIR}/xdna_kernels/npu1"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${SI_XDNA_PREBUILT_DIR}"
            "${SI_BACKENDS_OUTPUT_DIR}/xdna_kernels/npu1"
    COMMENT "Copying prebuilt Phoenix AIE2 NPU kernels (.pdi/.insts.bin)"
  )
endif()
