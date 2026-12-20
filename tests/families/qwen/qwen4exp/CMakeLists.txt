# Tests of the shared qwen4exp family libraries (src/families/qwen/
# qwen4exp_*). HIP ops tests only in this first slice (Q4-012); the
# CPU family tests live with their slices. Modelled on upstream's
# tests/families/qwen/qwen4exp/CMakeLists.txt @ 3a21d3c3.

# Q4-029: explicit FP32 oracle. f32_reference.py write consumes its --dump.
set_source_files_properties(reference_probe.cpp PROPERTIES COMPILE_OPTIONS "-O2")

if (TARGET gufo_qwen4_35b_a3b)
  # Upstream moved the GGUF reader. Expose the fork's forwarding header
  # at the pinned include path only for this probe.
  configure_file(${PROJECT_SOURCE_DIR}/include/gufo/ext/gguf_reader.hpp
    ${CMAKE_CURRENT_BINARY_DIR}/src/formats/gguf/cpp/gguf_reader.hpp COPYONLY)
  add_executable(qwen4_35b_a3b_reference_probe EXCLUDE_FROM_ALL reference_probe.cpp)
  target_include_directories(qwen4_35b_a3b_reference_probe PRIVATE
    ${PROJECT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})
  target_link_libraries(qwen4_35b_a3b_reference_probe PRIVATE
    gufo_qwen_qwen4exp_reference gufo::qwen_family)
endif()

# Q4-033: keep the upstream reader test verbatim across the platform move.
configure_file(${PROJECT_SOURCE_DIR}/src/core/platform/fs.hpp
  ${CMAKE_CURRENT_BINARY_DIR}/src/platform/os/fs.hpp COPYONLY)
add_executable(qwen4exp_ngram_test ngram_test.cpp)
target_include_directories(qwen4exp_ngram_test PRIVATE
  ${PROJECT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(qwen4exp_ngram_test PRIVATE gufo_qwen_qwen4exp_model)
add_test(NAME qwen4exp.ngram COMMAND qwen4exp_ngram_test)
set_tests_properties(qwen4exp.ngram PROPERTIES LABELS "qwen4exp;families;qwen;cpu")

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

# Q4-017 oracle: Q8_0 dense GEMV of the ported qwen4exp_mmq library vs
# FP32/FP64 references (fork-authored; see the test's header comment for
# why upstream's projection_ops_test cannot grade this scope yet).
add_executable(qwen4exp_mmq_q8_gemv_ops_test mmq_q8_gemv_ops_test.cpp)
target_include_directories(qwen4exp_mmq_q8_gemv_ops_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_mmq_q8_gemv_ops_test PRIVATE
  gufo_qwen_qwen4exp_mmq hip::host)
add_test(NAME qwen4exp.mmq_q8_gemv_ops COMMAND qwen4exp_mmq_q8_gemv_ops_test)
set_tests_properties(qwen4exp.mmq_q8_gemv_ops PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# Q4-018 oracle: Q8_0 dense GEMM (prefill) of the ported qwen4exp_mmq
# library vs FP64 references + row consistency vs the N=1 GEMV scope
# proven in Q4-017 (fork-authored; see the test's header comment).
add_executable(qwen4exp_mmq_q8_gemm_ops_test mmq_q8_gemm_ops_test.cpp)
target_include_directories(qwen4exp_mmq_q8_gemm_ops_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_mmq_q8_gemm_ops_test PRIVATE
  gufo_qwen_qwen4exp_mmq hip::host)
add_test(NAME qwen4exp.mmq_q8_gemm_ops COMMAND qwen4exp_mmq_q8_gemm_ops_test)
set_tests_properties(qwen4exp.mmq_q8_gemm_ops PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# Q4-019 oracle: Q8_0 routed-expert GEMM/GEMV of the ported qwen4exp_mmq
# library (moe_raw + moe_vec + build_ids_maps) vs FP64 references and
# the upstream ids-map contract (fork-authored; see the test header).
add_executable(qwen4exp_mmq_q8_expert_ops_test mmq_q8_expert_ops_test.cpp)
target_include_directories(qwen4exp_mmq_q8_expert_ops_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_mmq_q8_expert_ops_test PRIVATE
  gufo_qwen_qwen4exp_mmq hip::host)
add_test(NAME qwen4exp.mmq_q8_expert_ops COMMAND qwen4exp_mmq_q8_expert_ops_test)
set_tests_properties(qwen4exp.mmq_q8_expert_ops PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# Q4-020 oracle: Q6_K dense head entry of the ported qwen4exp_mmq
# library (q6_K_dense_vec_preq) vs FP64 exact-dot references at the
# real head geometry + batch invariance (fork-authored; see header).
add_executable(qwen4exp_mmq_q6k_head_ops_test mmq_q6k_head_ops_test.cpp)
target_include_directories(qwen4exp_mmq_q6k_head_ops_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_mmq_q6k_head_ops_test PRIVATE
  gufo_qwen_qwen4exp_mmq hip::host)
add_test(NAME qwen4exp.mmq_q6k_head_ops COMMAND qwen4exp_mmq_q6k_head_ops_test)
set_tests_properties(qwen4exp.mmq_q6k_head_ops PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# Q4-023 gate: the ported qwen4exp_engine constructs a session on the
# bound real Heretic model (fork-authored; see the test's header).
add_executable(qwen4exp_engine_session_test engine_session_test.cpp)
target_include_directories(qwen4exp_engine_session_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_engine_session_test PRIVATE
  gufo_qwen_qwen4exp_engine gufo_qwen4_35b_a3b qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.engine_session COMMAND qwen4exp_engine_session_test)
set_tests_properties(qwen4exp.engine_session PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# Q4-047 gate: the serving runner (TextModelRunner) end-to-end on the
# real Heretic model: single session, prompt-lookup default (Q4-044),
# chat path via the Q4-005 template, greedy output byte-identical to
# the Q4-032 engine baseline (fork-authored; see the test's header).
add_executable(qwen4exp_serving_runner_test serving_runner_test.cpp)
target_include_directories(qwen4exp_serving_runner_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_serving_runner_test PRIVATE
  gufo_qwen_qwen4exp_engine gufo_qwen4_35b_a3b qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.serving_runner COMMAND qwen4exp_serving_runner_test)
set_tests_properties(qwen4exp.serving_runner PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# Q4-048 gate: continuation / checkpointing -- a materialized session
# snapshot restored into a fresh session resumes bit-identically to
# the uninterrupted run on the fixed set (fork-authored; see header).
add_executable(qwen4exp_continuation_test continuation_test.cpp)
target_include_directories(qwen4exp_continuation_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_continuation_test PRIVATE
  gufo_qwen_qwen4exp_engine gufo_qwen4_35b_a3b qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.continuation COMMAND qwen4exp_continuation_test)
set_tests_properties(qwen4exp.continuation PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# Q4-049 gate: multi-session batching -- cohorts of 1/2/4/8 independent
# sessions on one runner (session_count = 8), cohorts >= 2 driven
# through DecodeBatch; per-session greedy output byte-identical to
# the Q4-032 baseline; decode t/s per cohort measured and reported
# (fork-authored; see the test's header).
add_executable(qwen4exp_multi_session_test multi_session_test.cpp)
target_include_directories(qwen4exp_multi_session_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_multi_session_test PRIVATE
  gufo_qwen_qwen4exp_engine gufo_qwen4_35b_a3b qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.multi_session COMMAND qwen4exp_multi_session_test)
set_tests_properties(qwen4exp.multi_session PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# Q4-050 gate: prefill optimisation, profile-first -- Sync prefill
# throughput at 256/1024/2048/4096 tokens, whole-vs-split prefill
# byte-identity at every length, the Q4-032 fixed-set leg, and the
# serving-runner Prefill comparison at 4096 (fork-authored; see the
# test's header).
add_executable(qwen4exp_prefill_profile_test prefill_profile_test.cpp)
target_include_directories(qwen4exp_prefill_profile_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_prefill_profile_test PRIVATE
  gufo_qwen_qwen4exp_engine gufo_qwen4_35b_a3b qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.prefill_profile COMMAND qwen4exp_prefill_profile_test)
set_tests_properties(qwen4exp.prefill_profile PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# Q4-051 gate: decode optimisation, profile-first -- greedy decode
# throughput at context depths 256..6144, the pass-width trace at
# prefill lengths 3072/4096/6144 (Q4-050 follow-up), split-prefill
# decode identity at 4096, and prompt-lookup on/off decode identity
# at 1024 (fork-authored; see the test's header).
add_executable(qwen4exp_decode_profile_test decode_profile_test.cpp)
target_include_directories(qwen4exp_decode_profile_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_decode_profile_test PRIVATE
  gufo_qwen_qwen4exp_engine gufo_qwen4_35b_a3b qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.decode_profile COMMAND qwen4exp_decode_profile_test)
set_tests_properties(qwen4exp.decode_profile PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# Q4-052 gate: Q8 serving bench vs the bar -- single-stream decode
# (256 tokens) vs the upstream Q8 bar (MTP 59.0 / DFlash2 77.0 t/s),
# cohort-8 aggregate decode, and one end-to-end 1024+128 request;
# every bench leg byte-identical to the Q4-032 baseline on its first
# 64 tokens (fork-authored; see the test's header).
add_executable(qwen4exp_serving_bench_test serving_bench_test.cpp)
target_include_directories(qwen4exp_serving_bench_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_serving_bench_test PRIVATE
  gufo_qwen_qwen4exp_engine gufo_qwen4_35b_a3b qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.serving_bench COMMAND qwen4exp_serving_bench_test)
set_tests_properties(qwen4exp.serving_bench PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# Q4-053 gate: Q4_K_M artifact derivation fidelity -- load/admission
# of the externally derived Q4_K_M file (llama.cpp llama-quantize,
# requantized from the Q8_0 master), 64 greedy tokens on the Q4-032
# fixed prompt, and fidelity measured (not byte-gated) against the
# Q8_0 parent Q4-032 baseline (fork-authored; see the test header).
add_executable(qwen4exp_q4_artifact_test q4_artifact_test.cpp)
target_include_directories(qwen4exp_q4_artifact_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_q4_artifact_test PRIVATE
  gufo_qwen_qwen4exp_engine gufo_qwen4_35b_a3b qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.q4_artifact COMMAND qwen4exp_q4_artifact_test)
set_tests_properties(qwen4exp.q4_artifact PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# Q4-054 gate: speed phase gate -- decode step localisation around
# depth 2048 (fine grid, lookup on/off, max_context 4096 vs 8192),
# the 4224 narrow/wide prefill seam (pass-width trace + Sync prefill
# throughput + split-vs-whole identity at 4224/4225), the Q4-032
# fixed-set identity under every profiled configuration, and an
# optional Q4_K_M depth-1024 reading (GUFO_QWEN4_Q4_GGUF).
add_executable(qwen4exp_speed_phase_profile_test speed_phase_profile_test.cpp)
target_include_directories(qwen4exp_speed_phase_profile_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_speed_phase_profile_test PRIVATE
  gufo_qwen_qwen4exp_engine gufo_qwen4_35b_a3b qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.speed_phase_profile COMMAND qwen4exp_speed_phase_profile_test)
set_tests_properties(qwen4exp.speed_phase_profile PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# Q4-055 gate: YaRN verification at 32,768 -- native context is
# 262,144, so YaRN correctly stays off at this depth; fidelity at
# depth 32,704 graded byte-identical (fixed set + split-vs-whole
# prefill identity), decode t/s + footprint at depth recorded.
add_executable(qwen4exp_yarn_32768_test yarn_32768_test.cpp)
target_include_directories(qwen4exp_yarn_32768_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_yarn_32768_test PRIVATE
  gufo_qwen_qwen4exp_engine gufo_qwen4_35b_a3b qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.yarn_32768 COMMAND qwen4exp_yarn_32768_test)
set_tests_properties(qwen4exp.yarn_32768 PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# Q4-056 gate: 73,728 waypoint -- native context is 262,144, so
# YaRN correctly stays off at this depth too; fidelity at depth
# 73,664 graded byte-identical (fixed set + split-vs-whole prefill
# identity), decode t/s + footprint at depth recorded.
add_executable(qwen4exp_yarn_73728_test yarn_73728_test.cpp)
target_include_directories(qwen4exp_yarn_73728_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_yarn_73728_test PRIVATE
  gufo_qwen_qwen4exp_engine gufo_qwen4_35b_a3b qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.yarn_73728 COMMAND qwen4exp_yarn_73728_test)
set_tests_properties(qwen4exp.yarn_73728 PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# Q4-057 gate: recurrent-state + KV accounting -- fixed per-session
# cost vs per-token KV cost, verified in-gate against the engine's
# own ledger (ResidentBytes / SessionBytes / DemandMappedBytes) and
# the config-derived theoretical KV bytes/token; MemAvailable
# sampled before/after load and at depths 32,704 and 73,664.
add_executable(qwen4exp_kv_accounting_test kv_accounting_test.cpp)
target_include_directories(qwen4exp_kv_accounting_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_kv_accounting_test PRIVATE
  gufo_qwen_qwen4exp_engine gufo_qwen4_35b_a3b qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.kv_accounting COMMAND qwen4exp_kv_accounting_test)
set_tests_properties(qwen4exp.kv_accounting PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# Q4-058 gate: depth slope 131,072 / 262,144 -- extends the Q4-057
# accounting to the native-context edge; ledger marginal/fixed
# verified against config theory and the Q4-057 decomposition,
# MemAvailable sampled before/after load and at both depths.
add_executable(qwen4exp_depth_slope_test depth_slope_test.cpp)
target_include_directories(qwen4exp_depth_slope_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_depth_slope_test PRIVATE
  gufo_qwen_qwen4exp_engine gufo_qwen4_35b_a3b qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.depth_slope COMMAND qwen4exp_depth_slope_test)
set_tests_properties(qwen4exp.depth_slope PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# Q4-059 gate: 1M feasibility verdict -- YaRN engagement past
# native (factor 4.0 at 1,048,576), engine ledger read directly at
# 1,048,576, a real Sync at intermediate past-native depth 409,600
# with MemAvailable sampled, and split-vs-whole fidelity at that
# depth. Verdict stated in Q4-059_RECORD.md from these numbers.
add_executable(qwen4exp_feasibility_1m_test feasibility_1m_test.cpp)
target_include_directories(qwen4exp_feasibility_1m_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_feasibility_1m_test PRIVATE
  gufo_qwen_qwen4exp_engine gufo_qwen4_35b_a3b qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.feasibility_1m COMMAND qwen4exp_feasibility_1m_test)
set_tests_properties(qwen4exp.feasibility_1m PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# Q4-024 gate: GDN / DeltaNet kernels of the ported qwen4exp_engine
# (kernels_gdn) vs the test's in-test FP64 scalar oracles (upstream
# gdn_ops_test.cpp @ 3a21d3c3, verbatim; see the record). Upstream links
# its qwen4exp_test_hip interface (engine + test_ops + logging); the fork
# spells the same set out, following the engine_session registration.
add_executable(qwen4exp_gdn_ops_test gdn_ops_test.cpp)
target_include_directories(qwen4exp_gdn_ops_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_gdn_ops_test PRIVATE
  gufo_qwen_qwen4exp_engine qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.gdn_ops COMMAND qwen4exp_gdn_ops_test)
set_tests_properties(qwen4exp.gdn_ops PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# Q4-025 gate: hyper-connection routing of the ported qwen4exp_engine,
# exercised through the engine's own device_model path (in-engine, not
# the standalone kernels library) vs the test's in-test oracles
# (upstream hc_route_ops_test.cpp @ 3a21d3c3, verbatim; see the
# record). Link set follows the Q4-024 registration.
add_executable(qwen4exp_hc_route_ops_test hc_route_ops_test.cpp)
target_include_directories(qwen4exp_hc_route_ops_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_hc_route_ops_test PRIVATE
  gufo_qwen_qwen4exp_engine qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.hc_route_ops COMMAND qwen4exp_hc_route_ops_test)
set_tests_properties(qwen4exp.hc_route_ops PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# Q4-026 gate: sparse-attention indexer, upstream test at 3a21d3c3.
add_executable(qwen4exp_select_ops_test select_ops_test.cpp)
target_include_directories(qwen4exp_select_ops_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_select_ops_test PRIVATE
  gufo_qwen_qwen4exp_engine qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.select_ops COMMAND qwen4exp_select_ops_test)
set_tests_properties(qwen4exp.select_ops PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# KQ-6: q8_0 quantize-on-write store parity vs the KQ-3 CPU oracle.
add_executable(qwen4exp_kv_q8_store_test kv_q8_store_test.cpp)
target_include_directories(qwen4exp_kv_q8_store_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_kv_q8_store_test PRIVATE
  gufo_qwen_qwen4exp_engine hip::host)
add_test(NAME qwen4exp.kv_q8_store COMMAND qwen4exp_kv_q8_store_test)
set_tests_properties(qwen4exp.kv_q8_store PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# KQ-7: V-only live integration (Stage 1) -- prepare/read three-
# comparator battery, pair pricing, per-tensor CreateSession gate,
# and the live fixture run on the real GGUF.
add_executable(qwen4exp_kv_q8_v_only_test kv_q8_v_only_test.cpp)
target_include_directories(qwen4exp_kv_q8_v_only_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_kv_q8_v_only_test PRIVATE
  gufo_qwen_qwen4exp_engine gufo_qwen4_35b_a3b qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.kv_q8_v_only COMMAND qwen4exp_kv_q8_v_only_test)
set_tests_properties(qwen4exp.kv_q8_v_only PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# KQ-8: K-only live integration (Stage 1) -- prepare/read three-
# comparator battery, per-tensor CreateSession gate, and the live
# fixture run on the real GGUF.
add_executable(qwen4exp_kv_q8_k_only_test kv_q8_k_only_test.cpp)
target_include_directories(qwen4exp_kv_q8_k_only_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_kv_q8_k_only_test PRIVATE
  gufo_qwen_qwen4exp_engine gufo_qwen4_35b_a3b qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.kv_q8_k_only COMMAND qwen4exp_kv_q8_k_only_test)
set_tests_properties(qwen4exp.kv_q8_k_only PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# KQ-9a: split-kernel prefill read over q8_0 KV -- fused both-q8
# reader (AttentionQ8), KV-11 split-row blocked launch byte-identity
# and width sweep for all three q8 readers, prefill tok/s record,
# and the live both-q8 fixture run on the real GGUF.
add_executable(qwen4exp_kv_q8_prefill_test kv_q8_prefill_test.cpp)
target_include_directories(qwen4exp_kv_q8_prefill_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_kv_q8_prefill_test PRIVATE
  gufo_qwen_qwen4exp_engine gufo_qwen4_35b_a3b qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.kv_q8_prefill COMMAND qwen4exp_kv_q8_prefill_test)
set_tests_properties(qwen4exp.kv_q8_prefill PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# Q4-027: full attention and YaRN gates from upstream 3a21d3c3.
add_executable(qwen4exp_attention_ops_test attention_ops_test.cpp)
target_include_directories(qwen4exp_attention_ops_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_attention_ops_test PRIVATE
  gufo_qwen_qwen4exp_engine qwen4exp_test_ops hip::host gufo_qwen_qwen4exp_reference)
add_test(NAME qwen4exp.attention_ops COMMAND qwen4exp_attention_ops_test)
set_tests_properties(qwen4exp.attention_ops PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

add_executable(qwen4exp_rope_scaling_test rope_scaling_test.cpp)
target_include_directories(qwen4exp_rope_scaling_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_rope_scaling_test PRIVATE gufo_qwen_qwen4exp_engine_host)
add_test(NAME qwen4exp.rope_scaling COMMAND qwen4exp_rope_scaling_test)
set_tests_properties(qwen4exp.rope_scaling PROPERTIES LABELS "qwen4exp;families;qwen;cpu")

# KV-03 (MC6 M4): the F1 restore-refusal battery in CPU form -- layout
# descriptors priced at the stamp, the checkpoint-header dtype gate
# (RAM path), and the compatibility-identity marker (disk + shared
# remap paths).
add_executable(qwen4exp_kv_dtype_stamp_test kv_dtype_stamp_test.cpp)
target_include_directories(qwen4exp_kv_dtype_stamp_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_kv_dtype_stamp_test PRIVATE gufo_qwen_qwen4exp_engine_host)
add_test(NAME qwen4exp.kv_dtype_stamp COMMAND qwen4exp_kv_dtype_stamp_test)
set_tests_properties(qwen4exp.kv_dtype_stamp PROPERTIES LABELS "qwen4exp;families;qwen;cpu")

# KV-03 (MC6 M4): W07 section 7 fit-interaction cases on the real GGUF
# (env GUFO_QWEN4_GGUF) -- SessionBytes ordering, no-dtype overload
# identity, the support gate at CreateSession, and the session stamp.
add_executable(qwen4exp_kv_dtype_bytes_test kv_dtype_bytes_test.cpp)
target_include_directories(qwen4exp_kv_dtype_bytes_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_kv_dtype_bytes_test PRIVATE
  gufo_qwen_qwen4exp_engine gufo_qwen4_35b_a3b qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.kv_dtype_bytes COMMAND qwen4exp_kv_dtype_bytes_test)
set_tests_properties(qwen4exp.kv_dtype_bytes PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# Q4-043: DFlash2 width policy, upstream test at 3a21d3c3 (verbatim).
add_executable(qwen4exp_dflash2_policy_test dflash2_policy_test.cpp)
target_include_directories(qwen4exp_dflash2_policy_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_dflash2_policy_test PRIVATE gufo_qwen_qwen4exp_engine_host)
add_test(NAME qwen4exp.dflash2_policy COMMAND qwen4exp_dflash2_policy_test)
set_tests_properties(qwen4exp.dflash2_policy PROPERTIES LABELS "qwen4exp;families;qwen;cpu")

add_executable(qwen4exp_rope_scaling_oracle_test rope_scaling_oracle_test.cpp)
target_include_directories(qwen4exp_rope_scaling_oracle_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_rope_scaling_oracle_test PRIVATE gufo_qwen_qwen4exp_reference)
add_test(NAME qwen4exp.rope_scaling_oracle COMMAND qwen4exp_rope_scaling_oracle_test)
set_tests_properties(qwen4exp.rope_scaling_oracle PROPERTIES LABELS "qwen4exp;families;qwen;cpu")

# Q4-028: MoE epilogue and routed expert IDs, upstream tests at 3a21d3c3.
add_executable(qwen4exp_moe_epilogue_ops_test moe_epilogue_ops_test.cpp)
target_include_directories(qwen4exp_moe_epilogue_ops_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_moe_epilogue_ops_test PRIVATE
  gufo_qwen_qwen4exp_engine qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.moe_epilogue_ops COMMAND qwen4exp_moe_epilogue_ops_test)
set_tests_properties(qwen4exp.moe_epilogue_ops PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

add_executable(qwen4exp_moe_ids_ops_test moe_ids_ops_test.cpp)
target_include_directories(qwen4exp_moe_ids_ops_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_moe_ids_ops_test PRIVATE
  gufo_qwen_qwen4exp_engine qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.moe_ids_ops COMMAND qwen4exp_moe_ids_ops_test)
set_tests_properties(qwen4exp.moe_ids_ops PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# Q4-043: DFlash2 kernel ops, upstream test at 3a21d3c3 (verbatim).
# Upstream links its qwen4exp_test_hip interface; the fork spells the
# same set out, following the Q4-024 registration.
add_executable(qwen4exp_dflash2_ops_test dflash2_ops_test.cpp)
target_include_directories(qwen4exp_dflash2_ops_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_dflash2_ops_test PRIVATE
  gufo_qwen_qwen4exp_engine qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.dflash2_ops COMMAND qwen4exp_dflash2_ops_test)
set_tests_properties(qwen4exp.dflash2_ops PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

add_executable(qwen4exp_dflash2_gemv_bench EXCLUDE_FROM_ALL dflash2_gemv_bench.cpp)
target_include_directories(qwen4exp_dflash2_gemv_bench PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_dflash2_gemv_bench PRIVATE
  gufo_qwen_qwen4exp_engine qwen4exp_test_ops hip::host)

# KQ-10: full q8_0 integration -- mixed-dtype concurrent sessions
# (interleaved == solo bitwise), both-q8 prefill->decode continuation
# vs reference-decoded, and the live co-resident fixture with
# session-level decode steps on the real GGUF.
add_executable(qwen4exp_kv_q8_integration_test kv_q8_integration_test.cpp)
target_include_directories(qwen4exp_kv_q8_integration_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_kv_q8_integration_test PRIVATE
  gufo_qwen_qwen4exp_engine gufo_qwen4_35b_a3b qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.kv_q8_integration COMMAND qwen4exp_kv_q8_integration_test)
set_tests_properties(qwen4exp.kv_q8_integration PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# KQ-11: snapshot dtype identity -- both snapshot headers attest the
# (K, V) storage pair, cross-format restores are refused BY NAME
# (including the same-total-bytes mixed-pair swap), and a q8_0
# snapshot round-trips byte-exactly on the governor snapshot path.
add_executable(qwen4exp_kv_q8_snapshot_identity_test kv_q8_snapshot_identity_test.cpp)
target_include_directories(qwen4exp_kv_q8_snapshot_identity_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_kv_q8_snapshot_identity_test PRIVATE
  gufo_qwen_qwen4exp_engine gufo_qwen4_35b_a3b qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.kv_q8_snapshot_identity COMMAND qwen4exp_kv_q8_snapshot_identity_test)
set_tests_properties(qwen4exp.kv_q8_snapshot_identity PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# KQ-12: teacher-forced faithfulness qualification -- fp16 vs (q8_0,q8_0)
# on the registered corpus (thresholds registered before any run in
# hidden_files/kq12/KQ-12-THRESHOLD-REGISTRATION.md + Amendment 1).
add_executable(qwen4exp_kv_q8_parity_test kv_q8_parity_test.cpp)
target_include_directories(qwen4exp_kv_q8_parity_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_kv_q8_parity_test PRIVATE
  gufo_qwen_qwen4exp_engine gufo_qwen4_35b_a3b qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.kv_q8_parity COMMAND qwen4exp_kv_q8_parity_test)
set_tests_properties(qwen4exp.kv_q8_parity PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# KQ-12-HYB (HYB-C1): teacher-forced faithfulness qualification -- fp16
# vs hybrid (q8_0 on attention layer 3 only, fp16 elsewhere, MTP fp16)
# on the KQ-12 registered corpus/thresholds (incorporated by reference).
add_executable(qwen4exp_kv_q8_hybrid_parity_test kv_q8_hybrid_parity_test.cpp)
target_include_directories(qwen4exp_kv_q8_hybrid_parity_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_kv_q8_hybrid_parity_test PRIVATE
  gufo_qwen_qwen4exp_engine gufo_qwen4_35b_a3b qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.kv_q8_hybrid_parity COMMAND qwen4exp_kv_q8_hybrid_parity_test)
set_tests_properties(qwen4exp.kv_q8_hybrid_parity PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")

# KQ-12-KONLY: teacher-forced faithfulness qualification -- fp16 vs
# K-only (K q8_0 on all layers, V fp16 on all layers, MTP (q8_0,fp16))
# on the KQ-12 registered corpus/thresholds (incorporated by reference;
# Volmarr's ruling 2026-12-20 ~15:32 EST).
add_executable(qwen4exp_kv_q8_konly_parity_test kv_q8_konly_parity_test.cpp)
target_include_directories(qwen4exp_kv_q8_konly_parity_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_kv_q8_konly_parity_test PRIVATE
  gufo_qwen_qwen4exp_engine gufo_qwen4_35b_a3b qwen4exp_test_ops hip::host)
add_test(NAME qwen4exp.kv_q8_konly_parity COMMAND qwen4exp_kv_q8_konly_parity_test)
set_tests_properties(qwen4exp.kv_q8_konly_parity PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")
