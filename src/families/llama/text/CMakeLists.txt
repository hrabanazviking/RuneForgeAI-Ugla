# Llama-family text layer (F4): smollm BPE tokenizer + ChatML render.
add_library(gufo_llama_text STATIC tokenizer.cpp)
target_include_directories(gufo_llama_text PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(gufo_llama_text PUBLIC gufo_core)
