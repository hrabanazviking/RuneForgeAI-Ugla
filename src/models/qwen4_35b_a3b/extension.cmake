# Qwen4-35B-A3B model extension: this model's probe and ModelTraits
# (traits.cpp) bound to the shared qwen4exp family model layer
# (src/families/qwen/qwen4exp_model).
#
# Q4-010 fork adaptation (recorded in Q4-010_RECORD.md): upstream also
# links the shared engine (gufo_qwen_qwen4exp_engine_host on the host
# target; gufo_qwen_qwen4exp_engine + gufo_qwen_qwen4exp_kernels and the
# kernels/rocm/model_ops.hip.cpp operator table on the HIP target). The
# engine and kernels were later slices (Q4-012+).
#
# C9-W27 (finding D1): the engine and kernels have since landed, so the
# HIP target now carries that wiring: it links gufo_ext_hip (whose
# INTERFACE carries the ENGINE_ENABLE_HIP=1 definition, cmake/sdk/
# CMakeLists.txt), the shared engine and kernels targets, and the
# model's operator-table unit (kernels/rocm/model_ops.hip.cpp:
# DefaultOps<kQwen4_35B_A3BGeometry>, the pattern documented in
# qwen4exp_ops.hpp). Without the gufo_ext_hip link provider.cpp compiled
# with the whole HIP block preprocessed out -- no text provider was ever
# registered in HIP builds.

gufo_extension_target(
  NAME gufo_qwen4_35b_a3b
  SOURCES
    probe.cpp
    traits.cpp
    extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
    gufo_qwen_qwen4exp_model
    Threads::Threads
)

if(TARGET gufo_qwen4_35b_a3b)
  target_include_directories(gufo_qwen4_35b_a3b PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()
# Extensions that list qwen4_35b_a3b in `depends` link these: the host
# library (probes, traits) and, in HIP builds, the runtime.
# Dependents should include only the experimental public headers under
# include/gufo/ext/families/qwen/ (SURFACE, from gufo_ext_runtime).
# TODO: export a narrower include set than ${PROJECT_SOURCE_DIR}. An export
# is an ALIAS of the implementation target, whose PUBLIC root the in-tree tests
# rely on, so narrowing needs a separate interface target; until then
# dependents also see private Gufo headers through these exports.
gufo_extension_export(TARGET gufo_qwen4_35b_a3b NAME qwen4_35b_a3b)

gufo_extension_target(
  NAME gufo_qwen4_35b_a3b_hip
  SOURCES
    provider.cpp
    kernels/rocm/model_ops.hip.cpp
  LINK_LIBRARIES
    gufo_qwen4_35b_a3b
    gufo_ext_hip
    gufo_qwen_qwen4exp_engine
    gufo_qwen_qwen4exp_kernels
    hip::host
)
set_source_files_properties(kernels/rocm/model_ops.hip.cpp
  PROPERTIES LANGUAGE HIP)

if(TARGET gufo_qwen4_35b_a3b_hip)
  target_include_directories(gufo_qwen4_35b_a3b_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()
gufo_extension_export(TARGET gufo_qwen4_35b_a3b_hip NAME qwen4_35b_a3b_hip)

gufo_extension_target(
  NAME qwen4_35b_a3b_probe_test
  SOURCES tests/probe_test.cpp
  LINK_LIBRARIES gufo_qwen4_35b_a3b
)
if(TARGET qwen4_35b_a3b_probe_test)
  add_test(NAME qwen4_35b_a3b.probe COMMAND qwen4_35b_a3b_probe_test)
  set_tests_properties(qwen4_35b_a3b.probe PROPERTIES
    LABELS "cpu;qwen4_35b_a3b")
endif()
