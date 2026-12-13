# Draft discipline for speculative decoding. Like gufo_sched, it builds
# without serving, model or HIP code; tests/speculative checks that
# boundary.
add_library(gufo_draft STATIC draft_discipline.cpp)
target_include_directories(gufo_draft PUBLIC ${PROJECT_SOURCE_DIR})
if (BUILD_TESTING)
  target_compile_options(gufo_draft PRIVATE -UNDEBUG)
endif()
