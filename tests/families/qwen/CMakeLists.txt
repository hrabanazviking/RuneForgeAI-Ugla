# Family-library tests. They sit with the family they exercise rather than with
# a model, so a change to shared Qwen code has one obvious focused target.

add_executable(qwen_config_test qwen_config_test.cpp)
target_include_directories(qwen_config_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen_config_test PRIVATE gufo_core gufo_qwen_config)
add_test(NAME qwen_config_test COMMAND qwen_config_test)
set_tests_properties(qwen_config_test PROPERTIES
  LABELS "cpu;families;qwen;config;correctness")

add_executable(qwen_draft_vocab_test qwen_draft_vocab_test.cpp)
target_link_libraries(qwen_draft_vocab_test PRIVATE gufo_qwen_draft_vocab)
add_test(NAME qwen_draft_vocab_test COMMAND qwen_draft_vocab_test)
set_tests_properties(qwen_draft_vocab_test PROPERTIES
  LABELS "cpu;families;qwen;speculative;correctness")

add_executable(qwen4exp_geometry_test qwen4exp_geometry_test.cpp)
target_include_directories(qwen4exp_geometry_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_geometry_test PRIVATE gufo_qwen_qwen4exp_model)
add_test(NAME qwen4exp_geometry_test COMMAND qwen4exp_geometry_test)
set_tests_properties(qwen4exp_geometry_test PROPERTIES
  LABELS "cpu;families;qwen;qwen4exp;geometry;correctness")

add_executable(qwen4exp_chat_split_test qwen4exp_chat_split_test.cpp)
target_include_directories(qwen4exp_chat_split_test PRIVATE ${PROJECT_SOURCE_DIR})
add_test(NAME qwen4exp_chat_split_test COMMAND qwen4exp_chat_split_test)
set_tests_properties(qwen4exp_chat_split_test PROPERTIES
  LABELS "cpu;families;qwen;qwen4exp;drivers;correctness")

add_executable(qwen4exp_image_attach_test qwen4exp_image_attach_test.cpp)
target_include_directories(qwen4exp_image_attach_test PRIVATE ${PROJECT_SOURCE_DIR})
add_test(NAME qwen4exp_image_attach_test COMMAND qwen4exp_image_attach_test)
set_tests_properties(qwen4exp_image_attach_test PROPERTIES
  LABELS "cpu;families;qwen;qwen4exp;drivers;correctness")

add_executable(qwen4exp_admission_test qwen4exp_admission_test.cpp)
target_include_directories(qwen4exp_admission_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_admission_test PRIVATE gufo_qwen_qwen4exp_model gufo_qwen4_35b_a3b)
add_test(NAME qwen4exp_admission_test COMMAND qwen4exp_admission_test)
set_tests_properties(qwen4exp_admission_test PROPERTIES
  LABELS "cpu;families;qwen;qwen4exp;admission;correctness")

add_executable(qwen4exp_bind_test qwen4exp_bind_test.cpp)
target_include_directories(qwen4exp_bind_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_bind_test PRIVATE gufo_qwen_qwen4exp_model)
add_test(NAME qwen4exp_bind_test COMMAND qwen4exp_bind_test)
set_tests_properties(qwen4exp_bind_test PROPERTIES
  LABELS "cpu;families;qwen;qwen4exp;weights;correctness")

# The qwen4exp family test estate (HIP ops tests; Q4-012 first slice).
if (ENGINE_ENABLE_HIP)
  add_subdirectory(qwen4exp)
endif()

add_executable(qwen4exp_load_test qwen4exp_load_test.cpp)
target_include_directories(qwen4exp_load_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_load_test PRIVATE gufo_qwen_qwen4exp_model gufo_qwen4_35b_a3b)
add_test(NAME qwen4exp_load_test COMMAND qwen4exp_load_test)
set_tests_properties(qwen4exp_load_test PROPERTIES
  LABELS "cpu;families;qwen;qwen4exp;load;correctness")
