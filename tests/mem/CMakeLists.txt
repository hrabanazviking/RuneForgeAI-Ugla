add_executable(mem_ledger_test ledger_test.cpp)
target_link_libraries(mem_ledger_test PRIVATE gufo_mem)
target_compile_options(mem_ledger_test PRIVATE -UNDEBUG)
add_test(NAME mem_ledger_test COMMAND mem_ledger_test)
set_tests_properties(mem_ledger_test PROPERTIES LABELS "cpu;mem" TIMEOUT 30)
add_executable(mem_budget_guard_test budget_guard_test.cpp)
target_link_libraries(mem_budget_guard_test PRIVATE gufo_mem)
target_compile_options(mem_budget_guard_test PRIVATE -UNDEBUG)
add_test(NAME mem_budget_guard_test COMMAND mem_budget_guard_test)
set_tests_properties(mem_budget_guard_test PROPERTIES LABELS "cpu;mem" TIMEOUT 30)
add_executable(mem_governor_test governor_test.cpp)
target_link_libraries(mem_governor_test PRIVATE gufo_mem)
target_compile_options(mem_governor_test PRIVATE -UNDEBUG)
add_test(NAME mem_governor_test COMMAND mem_governor_test)
set_tests_properties(mem_governor_test PROPERTIES LABELS "cpu;mem" TIMEOUT 30)
add_executable(mem_pressure_ladder_test pressure_ladder_test.cpp)
target_link_libraries(mem_pressure_ladder_test PRIVATE gufo_mem)
target_compile_options(mem_pressure_ladder_test PRIVATE -UNDEBUG)
add_test(NAME mem_pressure_ladder_test COMMAND mem_pressure_ladder_test)
set_tests_properties(mem_pressure_ladder_test PROPERTIES LABELS "cpu;mem" TIMEOUT 30)
add_executable(mem_psi_test psi_test.cpp)
target_link_libraries(mem_psi_test PRIVATE gufo_mem)
target_compile_options(mem_psi_test PRIVATE -UNDEBUG)
add_test(NAME mem_psi_test COMMAND mem_psi_test)
set_tests_properties(mem_psi_test PROPERTIES LABELS "cpu;mem" TIMEOUT 30)
add_executable(mem_budget_test budget_test.cpp)
target_link_libraries(mem_budget_test PRIVATE gufo_mem)
target_compile_options(mem_budget_test PRIVATE -UNDEBUG)
add_test(NAME mem_budget_test COMMAND mem_budget_test)
set_tests_properties(mem_budget_test PROPERTIES LABELS "cpu;mem" TIMEOUT 30)
add_executable(mem_state_declaration_test state_declaration_test.cpp)
target_link_libraries(mem_state_declaration_test PRIVATE gufo_mem)
target_compile_options(mem_state_declaration_test PRIVATE -UNDEBUG)
add_test(NAME mem_state_declaration_test COMMAND mem_state_declaration_test)
set_tests_properties(mem_state_declaration_test PROPERTIES LABELS "cpu;mem" TIMEOUT 30)
add_executable(mem_remap_barrier_test remap_barrier_test.cpp)
target_link_libraries(mem_remap_barrier_test PRIVATE gufo_mem Threads::Threads)
target_compile_options(mem_remap_barrier_test PRIVATE -UNDEBUG)
add_test(NAME mem_remap_barrier_test COMMAND mem_remap_barrier_test)
set_tests_properties(mem_remap_barrier_test PROPERTIES LABELS "cpu;mem" TIMEOUT 30)

# The fake HIP boundary selects only the Region and SharedPage code paths
# used by this regression, with no HIP toolkit or physical GPU.
if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_executable(mem_region_mapping_fault_test region_mapping_fault_test.cpp
    ${PROJECT_SOURCE_DIR}/src/core/hip/state_region.cpp
    ${PROJECT_SOURCE_DIR}/src/core/hip/state_shared_page.cpp)
  target_include_directories(mem_region_mapping_fault_test BEFORE PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/fake_region_hip)
  target_compile_options(mem_region_mapping_fault_test PRIVATE
    -UNDEBUG -ffunction-sections -fdata-sections)
  target_link_options(mem_region_mapping_fault_test PRIVATE -Wl,--gc-sections)
  target_link_libraries(mem_region_mapping_fault_test PRIVATE gufo_mem Threads::Threads)
  foreach(scenario unmap access clear destroy replace restore restore-drop pressure normal)
    add_test(NAME mem_region_mapping_fault_${scenario}
      COMMAND mem_region_mapping_fault_test ${scenario})
    set_tests_properties(mem_region_mapping_fault_${scenario} PROPERTIES
      LABELS "cpu;mem" TIMEOUT 30)
  endforeach()
endif()

if (ENGINE_ENABLE_HIP)
  add_executable(mem_region_test region_test.cpp)
  set_source_files_properties(region_test.cpp PROPERTIES LANGUAGE HIP)
  target_link_libraries(mem_region_test PRIVATE gufo_mem_hip)
  target_compile_options(mem_region_test PRIVATE -UNDEBUG)
  add_test(NAME mem_region_test COMMAND mem_region_test)
  set_tests_properties(mem_region_test PROPERTIES
    LABELS "mem;hip;gpu;gfx1151" TIMEOUT 120)
  add_executable(mem_headroom_test headroom_test.cpp)
  set_source_files_properties(headroom_test.cpp PROPERTIES LANGUAGE HIP)
  target_link_libraries(mem_headroom_test PRIVATE gufo_mem_hip)
  target_compile_definitions(mem_headroom_test PRIVATE ENGINE_ENABLE_HIP=1)
  target_compile_options(mem_headroom_test PRIVATE -UNDEBUG)
  add_test(NAME mem_headroom_test COMMAND mem_headroom_test)
  set_tests_properties(mem_headroom_test PROPERTIES
    LABELS "mem;hip;gpu;gfx1151" TIMEOUT 120)
  add_executable(mem_session_state_test session_state_test.cpp)
  set_source_files_properties(session_state_test.cpp PROPERTIES LANGUAGE HIP)
  target_link_libraries(mem_session_state_test PRIVATE gufo_mem_hip)
  target_compile_options(mem_session_state_test PRIVATE -UNDEBUG)
  add_test(NAME mem_session_state_test COMMAND mem_session_state_test)
  set_tests_properties(mem_session_state_test PROPERTIES
    LABELS "mem;hip;gpu;gfx1151" TIMEOUT 120)
  add_executable(mem_scratch_arena_test scratch_arena_test.cpp)
  set_source_files_properties(scratch_arena_test.cpp PROPERTIES LANGUAGE HIP)
  target_link_libraries(mem_scratch_arena_test PRIVATE gufo_mem_hip)
  target_compile_options(mem_scratch_arena_test PRIVATE -UNDEBUG)
  add_test(NAME mem_scratch_arena_test COMMAND mem_scratch_arena_test)
  set_tests_properties(mem_scratch_arena_test PROPERTIES
    LABELS "mem;hip;gpu;gfx1151" TIMEOUT 120)
  if (NOT WIN32)
    # Runs itself a second time (posix_spawn) to keep the GPU busy.
    add_executable(mem_remap_barrier_device_test remap_barrier_device_test.cpp)
    set_source_files_properties(remap_barrier_device_test.cpp PROPERTIES
      LANGUAGE HIP)
    target_link_libraries(mem_remap_barrier_device_test PRIVATE gufo_cache_hip
      gufo_mem_hip)
    target_compile_options(mem_remap_barrier_device_test PRIVATE -UNDEBUG)
    add_test(NAME mem_remap_barrier_device_test
      COMMAND mem_remap_barrier_device_test)
    set_tests_properties(mem_remap_barrier_device_test PROPERTIES
      LABELS "mem;hip;gpu;gfx1151" TIMEOUT 120)
  endif()
endif()

if (NOT WIN32)
  file(GENERATE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/mem-links-$<CONFIG>.txt CONTENT
    "$<TARGET_GENEX_EVAL:gufo_mem,$<TARGET_PROPERTY:gufo_mem,LINK_LIBRARIES>>\n$<TARGET_GENEX_EVAL:gufo_mem,$<TARGET_PROPERTY:gufo_mem,INTERFACE_LINK_LIBRARIES>>\n")
  # The ledger links only the platform leaves; the HIP backend lives in
  # src/core/hip/state_* and is checked by mem_region_test.
  add_test(NAME mem_boundary_test
    COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/support/package_boundary_test.py
      ${PROJECT_SOURCE_DIR}/src/mem
      ${CMAKE_CURRENT_BINARY_DIR}/mem-links-$<CONFIG>.txt gufo_platform)
  set_tests_properties(mem_boundary_test PROPERTIES LABELS "cpu;mem" TIMEOUT 30)
endif()

if (ENGINE_ENABLE_HIP)
  add_executable(mem_cache_lending_test cache_lending_test.cpp)
  target_link_libraries(mem_cache_lending_test PRIVATE gufo_cache_hip gufo_mem_hip)
  target_compile_options(mem_cache_lending_test PRIVATE -UNDEBUG)
  add_test(NAME mem_cache_lending_test COMMAND mem_cache_lending_test)
  set_tests_properties(mem_cache_lending_test PROPERTIES
    LABELS "mem;hip;gpu;gfx1151" TIMEOUT 120)
  add_executable(mem_cache_surrender_test cache_surrender_test.cpp)
  target_link_libraries(mem_cache_surrender_test PRIVATE gufo_cache_hip gufo_mem_hip)
  target_compile_options(mem_cache_surrender_test PRIVATE -UNDEBUG)
  add_test(NAME mem_cache_surrender_test COMMAND mem_cache_surrender_test)
  set_tests_properties(mem_cache_surrender_test PROPERTIES
    LABELS "mem;hip;gpu;gfx1151" TIMEOUT 120)
endif()
add_executable(mem_kv_config_test kv_config_test.cpp)
target_link_libraries(mem_kv_config_test PRIVATE gufo_mem)
target_compile_options(mem_kv_config_test PRIVATE -UNDEBUG)
add_test(NAME mem_kv_config_test COMMAND mem_kv_config_test)
set_tests_properties(mem_kv_config_test PROPERTIES LABELS "cpu;mem" TIMEOUT 30)
add_executable(mem_kv_policy_test kv_policy_test.cpp)
target_link_libraries(mem_kv_policy_test PRIVATE gufo_mem)
target_compile_options(mem_kv_policy_test PRIVATE -UNDEBUG)
add_test(NAME mem_kv_policy_test COMMAND mem_kv_policy_test)
set_tests_properties(mem_kv_policy_test PROPERTIES LABELS "cpu;mem" TIMEOUT 30)

# KV-03: the admission support gate over the banked policy core
# (W07 section 5.3 / section 7 case 5, CPU form).
add_executable(mem_kv_pinned_stamp_test kv_pinned_stamp_test.cpp)
target_link_libraries(mem_kv_pinned_stamp_test PRIVATE gufo_mem)
target_compile_options(mem_kv_pinned_stamp_test PRIVATE -UNDEBUG)
add_test(NAME mem_kv_pinned_stamp_test COMMAND mem_kv_pinned_stamp_test)
set_tests_properties(mem_kv_pinned_stamp_test PROPERTIES LABELS "cpu;mem" TIMEOUT 30)

add_executable(mem_kv_admission_stamp_test kv_admission_stamp_test.cpp)
target_link_libraries(mem_kv_admission_stamp_test PRIVATE gufo_mem)
target_compile_options(mem_kv_admission_stamp_test PRIVATE -UNDEBUG)
add_test(NAME mem_kv_admission_stamp_test COMMAND mem_kv_admission_stamp_test)
set_tests_properties(mem_kv_admission_stamp_test PROPERTIES LABELS "cpu;mem" TIMEOUT 30)
