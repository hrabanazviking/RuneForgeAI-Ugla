# Llama family libraries: small, acyclic, purpose-named layers that more
# than one Llama-architecture extension needs. F1 lands only the config
# layer; hip_common/kernels/text join it in later slices as the weights
# binding (F2) and forward (F3) land, each with its own library.json.
add_subdirectory(llama_config)
add_subdirectory(hip_common)
add_subdirectory(text)
if (ENGINE_ENABLE_HIP)
  add_subdirectory(kernels)
endif()

# The Llama family bundle, mirroring gufo::qwen_family: an experimental
# extension link target over the family libraries.
add_library(gufo_llama_family INTERFACE)
target_link_libraries(gufo_llama_family INTERFACE
  $<LINK_ONLY:gufo_llama_config>
  $<LINK_ONLY:gufo_llama_hip_common>
  $<LINK_ONLY:gufo_llama_text>)
if (ENGINE_ENABLE_HIP)
  target_link_libraries(gufo_llama_family INTERFACE
    $<LINK_ONLY:gufo_llama_kernels>)
endif()
add_library(gufo::llama_family ALIAS gufo_llama_family)
