function(si_add_test TARGET_NAME SRC_FILE)
  add_executable(${TARGET_NAME} ${SRC_FILE})
  target_include_directories(${TARGET_NAME} PRIVATE
    "${CMAKE_SOURCE_DIR}/src"
    "${CMAKE_SOURCE_DIR}/backends"
  )
  target_link_libraries(${TARGET_NAME} PRIVATE
    smoothinfer_core
    si_warnings
  )
  add_test(NAME ${TARGET_NAME} COMMAND ${TARGET_NAME})
  set_tests_properties(${TARGET_NAME} PROPERTIES
    ENVIRONMENT "SMOOTHINFER_BACKENDS_DIR=${SI_BACKENDS_OUTPUT_DIR}"
  )
endfunction()

si_add_test(test_hal               test_hal.cpp)
si_add_test(test_cpu_ops           test_cpu_ops.cpp)
si_add_test(test_vulkan_parity     test_vulkan_parity.cpp)
si_add_test(test_xdna_dmabuf       test_xdna_dmabuf.cpp)
si_add_test(test_loaders           test_loaders.cpp)
si_add_test(test_model_formats     test_model_formats.cpp)
add_dependencies(test_model_formats smoothinfer)
set_tests_properties(test_model_formats PROPERTIES
  ENVIRONMENT "SMOOTHINFER_BACKENDS_DIR=${SI_BACKENDS_OUTPUT_DIR};SMOOTHINFER_CLI_BIN=$<TARGET_FILE:smoothinfer>"
)
if(SI_HAVE_ZSTD)
  target_include_directories(test_model_formats PRIVATE "${SI_ZSTD_INCLUDE_DIR}")
  target_link_libraries(test_model_formats PRIVATE "${SI_ZSTD_LIBRARY}")
  target_compile_definitions(test_model_formats PRIVATE SI_HAVE_ZSTD=1)
endif()
si_add_test(test_hetero_transformer test_hetero_transformer.cpp)
si_add_test(test_server_api         test_server_api.cpp)
si_add_test(test_comm_tp            test_comm_tp.cpp)
si_add_test(test_npu_hybrid         test_npu_hybrid.cpp)
si_add_test(test_phase5_runtime     test_phase5_runtime.cpp)
si_add_test(test_phase5b_arch_api   test_phase5b_arch_api.cpp)
si_add_test(test_ggml_quants_simd   test_ggml_quants_simd.cpp)
si_add_test(test_kv_quant_splitk_qknorm test_kv_quant_splitk_qknorm.cpp)
si_add_test(test_tier23_awq_gdn_lora_kld test_tier23_awq_gdn_lora_kld.cpp)
si_add_test(test_smoothquant_w8a8       test_smoothquant_w8a8.cpp)
si_add_test(test_kv_q8_nvfp4            test_kv_q8_nvfp4.cpp)
si_add_test(test_qs_core                test_qs_core.cpp)
si_add_test(test_gdn_batch_disagg       test_gdn_batch_disagg.cpp)
si_add_test(test_vision_cvec_loramerge  test_vision_cvec_loramerge.cpp)
si_add_test(test_qwen4exp               test_qwen4exp.cpp)
si_add_test(test_nemochonk              test_nemochonk.cpp)
si_add_test(test_dflash2                test_dflash2.cpp)
si_add_test(test_aimee_native           test_aimee_native.cpp)
si_add_test(test_nvfp4_gemma4_moe       test_nvfp4_gemma4_moe.cpp)
si_add_test(test_inkling2               test_inkling2.cpp)
si_add_test(test_hy4_flash              test_hy4_flash.cpp)
si_add_test(test_major_models           test_major_models.cpp)
si_add_test(test_frontier_2026_models   test_frontier_2026_models.cpp)
si_add_test(test_encoders_embedders_rerankers test_encoders_embedders_rerankers.cpp)
si_add_test(test_multimodal_vision            test_multimodal_vision.cpp)
if(SI_ZLIB_INCLUDE_DIR AND SI_ZLIB_LIBRARY)
  target_include_directories(test_multimodal_vision PRIVATE "${SI_ZLIB_INCLUDE_DIR}")
  target_link_libraries(test_multimodal_vision PRIVATE "${SI_ZLIB_LIBRARY}")
  target_compile_definitions(test_multimodal_vision PRIVATE SI_HAVE_ZLIB=1)
endif()

add_test(NAME test_cli_devices
  COMMAND $<TARGET_FILE:smoothinfer> --devices --no-probe
)
set_tests_properties(test_cli_devices PROPERTIES
  ENVIRONMENT "SMOOTHINFER_BACKENDS_DIR=${SI_BACKENDS_OUTPUT_DIR}"
)
