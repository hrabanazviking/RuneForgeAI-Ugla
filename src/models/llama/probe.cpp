#include "src/models/llama/probe.hpp"

#include <filesystem>
#include <string>

#include "src/families/llama/llama_config/llama_config.hpp"

namespace gufo::models::llama {

bool ProbeLlamaGguf(const core::GgufReader& reader) {
  // M1: the same facts-derived admission covers mistral3 -- the
  // family's Mistral delta lands as a config variant (arch-prefixed
  // metadata, YaRN + temperature facts validated in IsValid), so this
  // one probe serves both arches and can never disagree with the
  // config machinery for either.
  // Facts-derived admission (the widening slice's rule, never a shape
  // list): arch llama iff the census facts are present + consistent --
  // embedding/layers/heads/kv/head_dim/ffn/rope all present; kv-heads
  // divide heads; head_dim exact. ExtractLlamaConfig states those rules
  // once (LlamaConfig::IsValid), so probe and config can never disagree.
  // Unlike the qwen3 dense probe there is NO head_dim dispatch-set
  // restriction here: the llama family has no forward kernel yet (F3
  // owns that question; head_dim 64 -- the SmolLM2 geometry -- is
  // recorded in the F1 record as an F3 inheritance, not refused here,
  // because refusing it would convert a not-yet-built kernel into a
  // false statement about the file).
  return ExtractLlamaConfig(reader).has_value();
}

bool ProbeLlama(std::string_view model_root) {
  try {
    std::filesystem::path p(model_root);
    if (!std::filesystem::exists(p)) return false;
    if (std::filesystem::is_regular_file(p)) {
      std::string err;
      auto reader = core::GgufReader::OpenFile(p.string(), &err);
      if (!reader) return false;
      return ProbeLlamaGguf(*reader);
    }
    return false;
  } catch (...) {
    return false;
  }
}

}  // namespace gufo::models::llama
