# Host model layer of the qwen4exp architecture, shared by Qwen3.8-Flash-Next
# and Qwen4-35B-A3B: Config and kernel Geometry, YaRN RoPE scaling, the
# ModelTraits interface and the script draft extension. CPU only. Ported
# from upstream gufo @ 3a21d3c3 (Q4-009: config + rope_scaling; Q4-010:
# model_traits + script_extension); the remaining upstream sources land
# with their own slices (weights Q4-014, ngram Q4-033, reference + cpu_ops
# Q4-029). Q4-011 vendored hadamard_metadata.hpp here (header only; its
# includers weights.cpp/engine_lora.cpp land with their own slices).
add_library(gufo_qwen_qwen4exp_model STATIC
  config.cpp
  model_traits.cpp
  rope_scaling.cpp
  script_extension.cpp)
target_include_directories(gufo_qwen_qwen4exp_model PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(gufo_qwen_qwen4exp_model PUBLIC
  gufo_core
  gufo_qwen_draft_vocab
  gufo_qwen_text
  Threads::Threads)
