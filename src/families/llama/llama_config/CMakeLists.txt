# CPU-only Llama GGUF configuration extraction. It links nothing but
# gufo_core's GGUF/config surface, so an ENGINE_ENABLE_HIP=OFF build
# compiles and tests it; that build is the gate proving config users
# never pull HIP.
add_library(gufo_llama_config STATIC llama_config.cpp)
target_include_directories(gufo_llama_config PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(gufo_llama_config PUBLIC gufo_core)
