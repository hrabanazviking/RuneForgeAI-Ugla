# Qwen4-35B-A3B model extension: this model's probe and ModelTraits
# (traits.cpp) bound to the shared qwen4exp family model layer
# (src/families/qwen/qwen4exp_model).
#
# Q4-010 fork adaptation (recorded in Q4-010_RECORD.md): upstream also
# links the shared engine (gufo_qwen_qwen4exp_engine_host on the host
# target; gufo_qwen_qwen4exp_engine + gufo_qwen_qwen4exp_kernels and the
# kernels/rocm/model_ops.hip.cpp operator table on the HIP target). The
# engine and kernels are later slices (Q4-012+), so those links and the
# operator table land with them; provider.cpp's HIP runner wiring is
# compiled only under ENGINE_ENABLE_HIP and joins at the same time.
#
# M5-unblock (2026-12-19): those links and the operator table land here.
# Without them the extension registered no text provider at all, so
# serve could not claim this model's GGUF (MC9-R's M5 preflight found
# the gap after the Flash-Next probe stopped mis-claiming the file).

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
  LINK_LIBRARIES
    gufo_qwen4_35b_a3b
    gufo_qwen_qwen4exp_engine
    hip::host
)

if(TARGET gufo_qwen4_35b_a3b_hip)
  gufo_extension_hip_sources(gufo_qwen4_35b_a3b_hip
    SOURCES
      kernels/rocm/model_ops.hip.cpp
  )
  target_compile_definitions(gufo_qwen4_35b_a3b_hip PUBLIC
    ENGINE_ENABLE_HIP=1)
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
