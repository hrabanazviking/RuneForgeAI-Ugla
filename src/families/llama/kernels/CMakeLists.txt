# Llama-family HIP kernels (F4). Compiled only with the HIP backend.
add_library(gufo_llama_kernels STATIC llama_ops.hip)
set_source_files_properties(
  ${CMAKE_CURRENT_SOURCE_DIR}/llama_ops.hip PROPERTIES LANGUAGE HIP)
set_target_properties(gufo_llama_kernels PROPERTIES HIP_STANDARD 20
                      HIP_STANDARD_REQUIRED ON)
target_include_directories(gufo_llama_kernels PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_definitions(gufo_llama_kernels PUBLIC ENGINE_ENABLE_HIP=1)
target_link_libraries(gufo_llama_kernels PUBLIC gufo_core
  gufo_llama_hip_common)
