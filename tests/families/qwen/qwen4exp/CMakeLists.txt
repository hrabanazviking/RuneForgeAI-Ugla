# Tests of the shared qwen4exp family libraries (src/families/qwen/
# qwen4exp_*). HIP ops tests only in this first slice (Q4-012); the
# CPU family tests live with their slices. Modelled on upstream's
# tests/families/qwen/qwen4exp/CMakeLists.txt @ 3a21d3c3.

if (NOT ENGINE_ENABLE_HIP)
  return()
endif()

# The family's default operator tables at both known geometries (DefaultOps<G>).
add_library(qwen4exp_test_ops STATIC EXCLUDE_FROM_ALL qwen4exp_test_ops.hip.cpp)
set_source_files_properties(qwen4exp_test_ops.hip.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(qwen4exp_test_ops PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_options(qwen4exp_test_ops PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;${GUFO_CLANG_OPTION}-ffast-math;${GUFO_CLANG_OPTION}-fno-finite-math-only;-Wno-unused-command-line-argument>)
target_link_libraries(qwen4exp_test_ops PUBLIC
  gufo_qwen_qwen4exp_kernels hip::host)

# Q4-012 oracle: the fused decode hyper-connection mixer of the ported
# qwen4exp_kernels library, byte-compared against the fork's same-lineage
# Flash-Next in-model reference sequence (see the test's header comment).
add_executable(qwen4exp_hc_mix_ops_test hc_mix_ops_test.cpp)
target_include_directories(qwen4exp_hc_mix_ops_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_hc_mix_ops_test PRIVATE
  qwen4exp_test_ops gufo_qwen38_flash_next_hip gufo_qwen38_flash_next_mmq
  hip::host)
add_test(NAME qwen4exp.hc_mix_ops COMMAND qwen4exp_hc_mix_ops_test)
set_tests_properties(qwen4exp.hc_mix_ops PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")
