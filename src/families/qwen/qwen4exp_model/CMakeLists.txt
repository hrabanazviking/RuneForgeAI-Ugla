# Host model layer of the qwen4exp architecture, shared by Qwen3.8-Flash-Next
# and Qwen4-35B-A3B: Config and kernel Geometry, and YaRN RoPE scaling.
# CPU only. Ported from upstream gufo @ 3a21d3c3 (Q4-009); the remaining
# upstream qwen4exp_model sources (weights, ngram, model_traits, reference,
# cpu_ops, script_extension) land with their own slices (Q4-010/013/014).
add_library(gufo_qwen_qwen4exp_model STATIC
  config.cpp
  rope_scaling.cpp)
target_include_directories(gufo_qwen_qwen4exp_model PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(gufo_qwen_qwen4exp_model PUBLIC
  gufo_core
  Threads::Threads)
