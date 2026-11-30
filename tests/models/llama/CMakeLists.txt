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
