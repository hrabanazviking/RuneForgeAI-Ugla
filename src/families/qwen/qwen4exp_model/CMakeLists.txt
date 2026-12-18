# Host model layer of the qwen4exp architecture, shared by Qwen3.8-Flash-Next
# and Qwen4-35B-A3B: Config and kernel Geometry, YaRN RoPE scaling, the
# ModelTraits interface and the script draft extension. CPU only. Ported
# from upstream gufo @ 3a21d3c3 (Q4-009: config + rope_scaling; Q4-010:
# model_traits + script_extension; Q4-014: weights); the remaining upstream
# sources land with their own slices. Q4-011 vendored hadamard_metadata.hpp
# here (header only; its includers land with their own slices).
# Q4-023 compile-demanded ride-along: ngram.cpp/hpp + ngram_remainder.hpp
# ported verbatim here because the qwen4exp_engine executor includes
# ngram.hpp throughout (the Q4-033 PLE reader slice builds on this table).
add_library(gufo_qwen_qwen4exp_model STATIC
  config.cpp
  model_traits.cpp
  rope_scaling.cpp
  script_extension.cpp
  ngram.cpp
  weights.cpp
  upload_invariants.cpp)
target_include_directories(gufo_qwen_qwen4exp_model PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(gufo_qwen_qwen4exp_model PUBLIC
  gufo_core
  gufo_qwen_draft_vocab
  gufo_qwen_text
  Threads::Threads)

# Q4-027 pulls the Q4-029 CPU reference sources forward for its gates.
add_library(gufo_qwen_qwen4exp_reference STATIC EXCLUDE_FROM_ALL
  cpu_ops.cpp
  reference.cpp)
target_link_libraries(gufo_qwen_qwen4exp_reference PUBLIC
  gufo_qwen_qwen4exp_model)
set_source_files_properties(cpu_ops.cpp reference.cpp
  PROPERTIES COMPILE_OPTIONS "-O2")
