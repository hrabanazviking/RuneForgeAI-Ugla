add_executable(draft_discipline_test draft_discipline_test.cpp)
target_link_libraries(draft_discipline_test PRIVATE gufo_draft)
target_compile_options(draft_discipline_test PRIVATE -UNDEBUG)
add_test(NAME draft_discipline_test COMMAND draft_discipline_test)
set_tests_properties(draft_discipline_test PROPERTIES LABELS "cpu;speculative" TIMEOUT 30)

if (NOT WIN32)
  file(GENERATE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/speculative-links-$<CONFIG>.txt CONTENT
    "$<TARGET_GENEX_EVAL:gufo_draft,$<TARGET_PROPERTY:gufo_draft,LINK_LIBRARIES>>\n$<TARGET_GENEX_EVAL:gufo_draft,$<TARGET_PROPERTY:gufo_draft,INTERFACE_LINK_LIBRARIES>>\n")
  # The discipline links nothing.
  add_test(NAME draft_boundary_test
    COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/support/package_boundary_test.py
      ${PROJECT_SOURCE_DIR}/src/speculative
      ${CMAKE_CURRENT_BINARY_DIR}/speculative-links-$<CONFIG>.txt)
  set_tests_properties(draft_boundary_test PROPERTIES LABELS "cpu;speculative" TIMEOUT 30)
endif()
