add_library(si_xpu MODULE
  xpu_backend.cpp
)

set_target_properties(si_xpu PROPERTIES
  PREFIX "lib"
  OUTPUT_NAME "si_xpu"
  LIBRARY_OUTPUT_DIRECTORY "${SI_BACKENDS_OUTPUT_DIR}"
)

target_include_directories(si_xpu PRIVATE
  "${CMAKE_SOURCE_DIR}/include"
)

target_compile_options(si_xpu PRIVATE -fsycl)
target_link_options(si_xpu PRIVATE -fsycl -Xspirv-translator "-spirv-ext=+SPV_KHR_integer_dot_product")
if(SI_XPU_TARGETS)
  target_compile_options(si_xpu PRIVATE "-fsycl-targets=${SI_XPU_TARGETS}")
  target_link_options(si_xpu PRIVATE "-fsycl-targets=${SI_XPU_TARGETS}")
endif()

target_link_libraries(si_xpu PRIVATE
  Threads::Threads
)

target_compile_definitions(si_xpu PRIVATE
  SI_VERSION_STRING="${PROJECT_VERSION}"
  SI_XPU_HAS_SPIRV_SDOT=1
)
