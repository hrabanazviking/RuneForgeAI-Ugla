// F4 stage 3: smollm BPE tokenizer parity corpus vs llama.cpp.
// Expected ids are the GENERATED fixture (tokenizer_corpus.inc):
// llama.cpp build dd6b945 /tokenize on the pinned IQ2_M file,
// add_special=false, parse_special=true. Byte-exact id parity is
// required on every row; any divergence fails by row (court law:
// a filed divergence class, never a silent tolerance).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/families/llama/text/tokenizer.hpp"

namespace {
bool g_failed = false;
void Expect(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what.c_str());
    g_failed = true;
  }
}
#include "tokenizer_corpus.inc"
}  // namespace

int main() {
  const char* dir = std::getenv("GUFO_LLAMA_FIXTURE_DIR");
  const std::string base = dir ? dir : "/home/volmarr/src/gufo-fixtures-models";
  std::string err;
  auto reader = gufo::core::GgufReader::OpenFile(
      base + "/SmolLM2-1.7B-Instruct-heretic.i1-IQ2_M.gguf", &err);
  if (!reader) {
    std::printf("skip: %s\n", err.c_str());
    return 77;
  }
  auto tok = gufo::llama_text::LlamaTokenizer::CreateFromGguf(*reader, &err);
  Expect(tok != nullptr, "tokenizer loads: " + err);
  if (!tok) return 1;
  Expect(tok->VocabSize() == 49152, "vocab 49152");
  std::size_t row_no = 0;
  for (const CorpusRow& row : kCorpus) {
    const std::vector<std::uint32_t> got = tok->Encode(row.text, true);
    if (got != row.ids) {
      std::printf("DIVERGENCE row %zu: got %zu ids, want %zu\n", row_no,
                  got.size(), row.ids.size());
      const std::size_t m = std::min(got.size(), row.ids.size());
      for (std::size_t i = 0; i < m; ++i) {
        if (got[i] != row.ids[i]) {
          std::printf("  first diff at %zu: got %u want %u\n", i, got[i],
                      row.ids[i]);
          break;
        }
      }
      Expect(false, "corpus row " + std::to_string(row_no) + " parity");
    }
    // Decode roundtrip must reproduce the text byte-exactly.
    Expect(tok->Decode(got) == std::string(row.text),
           "corpus row " + std::to_string(row_no) + " decode roundtrip");
    ++row_no;
  }
  std::printf("[tokenizer] corpus rows=%zu\n", row_no);
  // Chat template render: exact expected bytes for the pinned shape.
  const std::string rendered = tok->RenderChat(
      {{"user", "Hello, who are you?"}}, true, &err);
  const std::string want =
      "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, "
      "trained by Hugging Face<|im_end|>\n<|im_start|>user\nHello, who are "
      "you?<|im_end|>\n<|im_start|>assistant\n";
  Expect(rendered == want, "chat render exact: " + err);
  // The rendered chat text tokenizes exactly as corpus row 2 (same text).
  Expect(tok->Encode(rendered, true) == kCorpus[2].ids,
         "rendered chat == corpus row 2 ids");
  std::printf(g_failed ? "LLAMA TOKENIZER: FAIL\n" : "LLAMA TOKENIZER: PASS\n");
  return g_failed ? 1 : 0;
}
