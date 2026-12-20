// W6 (MC9) file-input tokenizer harness: the W4 S1.5 reference_probe
// --tokenize-only pattern, split to GgufReader + QwenTokenizer::
// CreateFromGguf ONLY (W4 S4.4: no ModelWeights::Bind, no NgramTable,
// no tensor load, no GPU). Modes:
//   count --model M --file F
//   make  --model M --body B --tail TF --target T --out O
// make: encode body+tail, truncate BODY token vector to T-tail tokens,
// append tail tokens (oracle tail inside budget, W4 S3.2 step 4), decode,
// write, re-encode the written text and assert count == T exactly.
// A small offset search around the splice absorbs any decode/re-encode
// merge at the body/tail boundary; the assert is on the final text.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/families/qwen/text/tokenizer.hpp"

namespace {
std::string ReadFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}
}  // namespace

int main(int argc, char** argv) {
  std::string mode, model, file, body, tail_path, out;
  long target = -1;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (i == 1) mode = a;
    else if (a == "--model") model = next();
    else if (a == "--file") file = next();
    else if (a == "--body") body = next();
    else if (a == "--tail") tail_path = next();
    else if (a == "--out") out = next();
    else if (a == "--target") target = std::atol(next().c_str());
    else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
  }
  if (model.empty()) { std::fprintf(stderr, "--model required\n"); return 2; }
  std::string error;
  auto reader = gufo::core::GgufReader::OpenFile(model, &error);
  if (!reader) { std::fprintf(stderr, "open failed: %s\n", error.c_str()); return 1; }
  auto tok = gufo::tokenization::QwenTokenizer::CreateFromGguf(*reader, &error);
  if (!tok) { std::fprintf(stderr, "tokenizer failed: %s\n", error.c_str()); return 1; }
  std::fprintf(stderr, "vocab=%zu eos=%u\n", tok->GetVocabSize(), tok->GetEosTokenId());

  if (mode == "count") {
    std::string text = ReadFile(file);
    auto ids = tok->Encode(text);
    std::printf("count %zu\n", ids.size());
    return 0;
  }
  if (mode == "make") {
    std::string body_text = ReadFile(body);
    std::string tail_text = ReadFile(tail_path);
    auto body_ids = tok->Encode(body_text);
    auto tail_ids = tok->Encode(tail_text);
    std::printf("body_tokens %zu tail_tokens %zu target %ld\n",
                body_ids.size(), tail_ids.size(), target);
    if (target <= (long)tail_ids.size()) { std::fprintf(stderr, "target <= tail\n"); return 1; }
    // Offset search: 0, +1, -1, +2, -2, ... (merge at splice can only
    // shrink the re-encoded count; split can grow it by a little).
    for (int mag = 0; mag <= 32; ++mag) {
      for (int sgn : (mag == 0 ? std::vector<int>{0} : std::vector<int>{1, -1})) {
        long off = (long)mag * sgn;
        long take = target - (long)tail_ids.size() + off;
        if (take < 0 || take > (long)body_ids.size()) continue;
        std::vector<gufo::tokenization::TokenId> combined(
            body_ids.begin(), body_ids.begin() + take);
        combined.insert(combined.end(), tail_ids.begin(), tail_ids.end());
        std::string text = tok->Decode(combined);
        auto re = tok->Encode(text);
        bool suffix_ok = text.size() >= tail_text.size() &&
            text.compare(text.size() - tail_text.size(), tail_text.size(), tail_text) == 0;
        if ((long)re.size() == target && suffix_ok) {
          std::ofstream o(out, std::ios::binary);
          o << text;
          o.close();
          std::printf("offset %ld body_take %ld final_count %zu bytes %zu suffix_ok 1\n",
                      off, take, re.size(), text.size());
          return 0;
        }
      }
    }
    std::fprintf(stderr, "no offset achieved exact target\n");
    return 1;
  }
  std::fprintf(stderr, "mode must be count|make\n");
  return 2;
}
