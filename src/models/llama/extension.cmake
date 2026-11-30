# Llama model extension (F1 skeleton: probe + config claim path only;
# weights binding is F2, forward is F3 -- see extension.cpp's named
# not-yet-implemented boundary).

gufo_extension_target(
  NAME gufo_llama
  SOURCES
    probe.cpp
    weights.cpp
    routes.cpp
    forward.cpp
    gpu_forward.cpp
    extension.cpp
    provider.cpp
    runner.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
    gufo_llama_config
    gufo_llama_text
    gufo_cache
)

if(TARGET gufo_llama)
  target_include_directories(gufo_llama PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
  if(ENGINE_ENABLE_HIP AND TARGET gufo_llama_kernels)
    target_link_libraries(gufo_llama PUBLIC gufo_llama_kernels)
    target_compile_definitions(gufo_llama PRIVATE ENGINE_ENABLE_HIP=1)
  endif()
endif()

set(GUFO_LLAMA_LIBRARIES
  gufo_llama
  gufo_llama_config
  gufo_llama_text
  CACHE INTERNAL "Llama libraries a test or tool links")
