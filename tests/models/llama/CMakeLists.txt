# Llama model-extension tests. Mirrors the tests/families/qwen style:
# targets and links declared literally: the extension-isolation
# ownership gate reads both statically.
add_executable(llama_probe_test
  ${PROJECT_SOURCE_DIR}/tests/models/llama/probe_test.cpp)
# Literal targets (not the GUFO_LLAMA_LIBRARIES variable): the
# extension-isolation ownership gate reads the link graph statically.
target_link_libraries(llama_probe_test PRIVATE gufo_core
  gufo_llama gufo_llama_config)
add_test(NAME llama_probe_test COMMAND llama_probe_test)
set_tests_properties(llama_probe_test PROPERTIES
  LABELS "cpu;models;llama;probe")
add_executable(llama_weights_test
  ${PROJECT_SOURCE_DIR}/tests/models/llama/weights_test.cpp)
target_link_libraries(llama_weights_test PRIVATE gufo_core
  gufo_llama gufo_llama_config)
add_test(NAME llama_weights_test COMMAND llama_weights_test)
set_tests_properties(llama_weights_test PROPERTIES
  LABELS "cpu;models;llama;weights")
add_executable(llama_routes_test
  ${PROJECT_SOURCE_DIR}/tests/models/llama/routes_test.cpp)
target_link_libraries(llama_routes_test PRIVATE gufo_core
  gufo_llama gufo_llama_config)
add_test(NAME llama_routes_test COMMAND llama_routes_test)
set_tests_properties(llama_routes_test PROPERTIES
  LABELS "cpu;models;llama;routes")
add_executable(llama_forward_test
  ${PROJECT_SOURCE_DIR}/tests/models/llama/forward_test.cpp)
target_link_libraries(llama_forward_test PRIVATE gufo_core
  gufo_llama gufo_llama_config)
add_test(NAME llama_forward_test COMMAND llama_forward_test)
set_tests_properties(llama_forward_test PROPERTIES
  LABELS "cpu;models;llama;forward")
add_executable(llama_tokenizer_test
  ${PROJECT_SOURCE_DIR}/tests/models/llama/tokenizer_test.cpp)
target_link_libraries(llama_tokenizer_test PRIVATE gufo_core
  gufo_llama gufo_llama_config gufo_llama_text)
add_test(NAME llama_tokenizer_test COMMAND llama_tokenizer_test)
set_tests_properties(llama_tokenizer_test PROPERTIES
  LABELS "cpu;models;llama;tokenizer" SKIP_RETURN_CODE 77)
add_executable(llama_gpu_forward_test
  ${PROJECT_SOURCE_DIR}/tests/models/llama/gpu_forward_test.cpp)
target_link_libraries(llama_gpu_forward_test PRIVATE gufo_core
  gufo_llama gufo_llama_config gufo_llama_text)
add_test(NAME llama_gpu_forward_test COMMAND llama_gpu_forward_test)
set_tests_properties(llama_gpu_forward_test PROPERTIES
  LABELS "gpu;models;llama;forward" SKIP_RETURN_CODE 77)
if(ENGINE_ENABLE_HIP)
  add_executable(llama_hip_quant_ops_test
    ${PROJECT_SOURCE_DIR}/tests/models/llama/hip_quant_ops_test.hip)
  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/tests/models/llama/hip_quant_ops_test.hip
    PROPERTIES LANGUAGE HIP)
  set_target_properties(llama_hip_quant_ops_test PROPERTIES
    HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON)
  target_compile_definitions(llama_hip_quant_ops_test PRIVATE
    ENGINE_ENABLE_HIP=1)
  target_link_libraries(llama_hip_quant_ops_test PRIVATE
    gufo_core gufo_llama gufo_llama_config gufo_llama_kernels
    hip::host roc::hipblas roc::rocblas)
  add_test(NAME llama_hip_quant_ops_test
    COMMAND llama_hip_quant_ops_test)
  set_tests_properties(llama_hip_quant_ops_test PROPERTIES
    LABELS "hip;gpu;models;llama;quant" SKIP_RETURN_CODE 77)
endif()
if(ENGINE_ENABLE_HIP)
  add_executable(llama_attention_kernel_test
    ${PROJECT_SOURCE_DIR}/tests/models/llama/attention_kernel_test.cpp)
  target_link_libraries(llama_attention_kernel_test PRIVATE gufo_core
    gufo_llama gufo_llama_config gufo_llama_text)
  add_test(NAME llama_attention_kernel_test
    COMMAND llama_attention_kernel_test)
  set_tests_properties(llama_attention_kernel_test PROPERTIES
    LABELS "gpu;llama;models;attention" SKIP_RETURN_CODE 77)
endif()
if(ENGINE_ENABLE_HIP)
  add_executable(llama_attention_wide_head_test
    ${PROJECT_SOURCE_DIR}/tests/models/llama/attention_wide_head_test.cpp)
  target_link_libraries(llama_attention_wide_head_test PRIVATE gufo_core
    gufo_llama gufo_llama_config gufo_llama_text)
  add_test(NAME llama_attention_wide_head_test
    COMMAND llama_attention_wide_head_test)
  set_tests_properties(llama_attention_wide_head_test PROPERTIES
    LABELS "gpu;llama;models;attention" SKIP_RETURN_CODE 77)
endif()
if(ENGINE_ENABLE_HIP)
  add_executable(llama_attention_head_dim_small_test
    ${PROJECT_SOURCE_DIR}/tests/models/llama/attention_head_dim_small_test.cpp)
  target_link_libraries(llama_attention_head_dim_small_test PRIVATE gufo_core
    gufo_llama gufo_llama_config gufo_llama_text)
  add_test(NAME llama_attention_head_dim_small_test
    COMMAND llama_attention_head_dim_small_test)
  set_tests_properties(llama_attention_head_dim_small_test PROPERTIES
    LABELS "gpu;llama;models;attention" SKIP_RETURN_CODE 77)
  add_executable(llama_attention_telemetry_test
    ${PROJECT_SOURCE_DIR}/tests/models/llama/attention_telemetry_test.cpp)
  target_link_libraries(llama_attention_telemetry_test PRIVATE gufo_core
    gufo_llama gufo_llama_config gufo_llama_text)
  add_test(NAME llama_attention_telemetry_test
    COMMAND llama_attention_telemetry_test)
  set_tests_properties(llama_attention_telemetry_test PROPERTIES
    LABELS "gpu;llama;models;attention;telemetry" SKIP_RETURN_CODE 77)
  add_executable(llama_attention_regression_test
    ${PROJECT_SOURCE_DIR}/tests/models/llama/attention_regression_test.cpp)
  target_link_libraries(llama_attention_regression_test PRIVATE gufo_core
    gufo_llama gufo_llama_config gufo_llama_text)
  add_test(NAME llama_attention_regression_test
    COMMAND llama_attention_regression_test)
  set_tests_properties(llama_attention_regression_test PROPERTIES
    LABELS "gpu;llama;models;attention;regression;f16-082" SKIP_RETURN_CODE 77)
endif()
if(ENGINE_ENABLE_HIP)
  add_executable(llama_attention_context_test
    ${PROJECT_SOURCE_DIR}/tests/models/llama/attention_context_test.cpp)
  target_link_libraries(llama_attention_context_test PRIVATE gufo_core
    gufo_llama gufo_llama_config gufo_llama_text)
  add_test(NAME llama_attention_context_test
    COMMAND llama_attention_context_test)
  set_tests_properties(llama_attention_context_test PROPERTIES
    LABELS "gpu;llama;models;attention" SKIP_RETURN_CODE 77)
endif()
if(ENGINE_ENABLE_HIP)
  add_executable(llama_attention_consistency_test
    ${PROJECT_SOURCE_DIR}/tests/models/llama/attention_consistency_test.cpp)
  target_link_libraries(llama_attention_consistency_test PRIVATE gufo_core
    gufo_llama gufo_llama_config gufo_llama_text)
  add_test(NAME llama_attention_consistency_test
    COMMAND llama_attention_consistency_test)
  set_tests_properties(llama_attention_consistency_test PROPERTIES
    LABELS "gpu;llama;models;attention;consistency;f16-079" SKIP_RETURN_CODE 77)
endif()
if(ENGINE_ENABLE_HIP)
  add_executable(llama_chunked_prefill_boundary_test
    ${PROJECT_SOURCE_DIR}/tests/models/llama/chunked_prefill_boundary_test.cpp)
  target_link_libraries(llama_chunked_prefill_boundary_test PRIVATE gufo_core
    gufo_llama gufo_llama_config gufo_llama_text)
  add_test(NAME llama_chunked_prefill_boundary_test
    COMMAND llama_chunked_prefill_boundary_test)
  set_tests_properties(llama_chunked_prefill_boundary_test PROPERTIES
    LABELS "gpu;llama;models;attention;chunked-prefill;boundary;f16-080" SKIP_RETURN_CODE 77)
endif()
add_executable(llama_runner_test
  ${PROJECT_SOURCE_DIR}/tests/models/llama/runner_test.cpp)
target_link_libraries(llama_runner_test PRIVATE gufo_core
  gufo_llama gufo_llama_config gufo_llama_text gufo_cache)
add_test(NAME llama_runner_test COMMAND llama_runner_test)
set_tests_properties(llama_runner_test PROPERTIES
  LABELS "gpu;models;llama;runner" SKIP_RETURN_CODE 77)

# M1 gate driver (not a ctest): the interactive grading instrument
# for the mistral3 admission gate + S-104 length leg.
add_executable(llama_m1_gate
  ${PROJECT_SOURCE_DIR}/tests/models/llama/m1_gate_tool.cpp)
target_link_libraries(llama_m1_gate PRIVATE gufo_core
  gufo_llama gufo_llama_config gufo_llama_text)
if(ENGINE_ENABLE_HIP)
  add_executable(llama_prefill_attention_small_test
    ${PROJECT_SOURCE_DIR}/tests/models/llama/prefill_attention_small_test.cpp)
  target_link_libraries(llama_prefill_attention_small_test PRIVATE gufo_core
    gufo_llama gufo_llama_config gufo_llama_text)
  add_test(NAME llama_prefill_attention_small_test
    COMMAND llama_prefill_attention_small_test)
  set_tests_properties(llama_prefill_attention_small_test PROPERTIES
    LABELS "gpu;llama;models;attention;prefill;f16-091" SKIP_RETURN_CODE 77)
  add_executable(llama_prefill_attention_gqa_test
    ${PROJECT_SOURCE_DIR}/tests/models/llama/prefill_attention_gqa_test.cpp)
  target_link_libraries(llama_prefill_attention_gqa_test PRIVATE gufo_core
    gufo_llama gufo_llama_config gufo_llama_text)
  add_test(NAME llama_prefill_attention_gqa_test
    COMMAND llama_prefill_attention_gqa_test)
  set_tests_properties(llama_prefill_attention_gqa_test PROPERTIES
    LABELS "gpu;llama;models;attention;prefill;f16-092" SKIP_RETURN_CODE 77)
  add_executable(llama_prefill_long_test
    ${PROJECT_SOURCE_DIR}/tests/models/llama/prefill_long_test.cpp)
  target_link_libraries(llama_prefill_long_test PRIVATE gufo_core
    gufo_llama gufo_llama_config gufo_llama_text)
  add_test(NAME llama_prefill_long_test
    COMMAND llama_prefill_long_test)
  set_tests_properties(llama_prefill_long_test PROPERTIES
    LABELS "gpu;llama;models;attention;prefill;f16-093" SKIP_RETURN_CODE 77)
endif()
if(ENGINE_ENABLE_HIP)
  add_executable(llama_dequant_cache_test
    ${PROJECT_SOURCE_DIR}/tests/models/llama/dequant_cache_test.cpp)
  target_link_libraries(llama_dequant_cache_test PRIVATE gufo_core
    gufo_llama gufo_llama_config gufo_llama_text)
  add_test(NAME llama_dequant_cache_test
    COMMAND llama_dequant_cache_test)
  set_tests_properties(llama_dequant_cache_test PROPERTIES
    LABELS "gpu;llama;models;prefill;cache;f16-094" SKIP_RETURN_CODE 77)
endif()
