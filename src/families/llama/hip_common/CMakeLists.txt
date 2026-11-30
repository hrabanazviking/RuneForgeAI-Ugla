# Llama-family HIP quant layer (F4): header-only, mirroring the qwen
# hip_common shape -- it compiles no object of its own, so every
# consumer compiles these headers with its own per-source options.
add_library(gufo_llama_hip_common INTERFACE)
target_include_directories(gufo_llama_hip_common INTERFACE ${PROJECT_SOURCE_DIR})
