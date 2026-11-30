#include <gufo/ext/generated/llama_constants.hpp>
#include <gufo/ext/registry.hpp>

void llama_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_llama::kProvider_llama);
}
