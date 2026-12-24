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

target_compile_definitions(si_xdna PRIVATE
  SI_VERSION_STRING="${PROJECT_VERSION}"
)
