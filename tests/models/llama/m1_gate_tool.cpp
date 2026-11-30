// Slice M1 gate driver: an interactive line-protocol surface over
// the llama family's CPU and GPU forwards, driven by the gate
// orchestrator (which owns the llama.cpp oracle side). Not a ctest:
// a grading instrument, on the pattern of the campaign's bench
// tools. Protocol (stdin lines after startup):
//   feed <id>   decode one token, print the new frontier's stats
//   gen         greedy: feed the current argmax, print it + stats
//   quit
// Startup: m1_gate --model M --backend cpu|gpu --ctx N --ids F
// prefills the ids in F (whitespace-separated) and prints stats for
// the frontier. Stats line: "S argmax=<id> top=<id:logit,...x10>"
// (logits are raw, pre-softmax; the orchestrator computes log-probs).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/llama/forward.hpp"
#include "src/models/llama/gpu_forward.hpp"
#include "src/models/llama/weights.hpp"

namespace {
using namespace gufo::models::llama;

void PrintStats(const std::vector<float>& logits) {
  std::vector<std::uint32_t> idx(logits.size());
  for (std::uint32_t i = 0; i < idx.size(); ++i) idx[i] = i;
  std::partial_sort(idx.begin(), idx.begin() + 10, idx.end(),
                    [&](std::uint32_t a, std::uint32_t b) {
                      return logits[a] > logits[b];
                    });
  double mx = logits[idx[0]];
  double lse = mx;
  {
    double acc = 0.0;
    for (float v : logits) acc += std::exp(static_cast<double>(v) - mx);
    lse = mx + std::log(acc);
  }
  std::printf("S lse=%.6f argmax=%u top=", lse, idx[0]);
  for (int i = 0; i < 10; ++i) {
    std::printf("%s%u:%.6f", i ? "," : "", idx[i], logits[idx[i]]);
  }
  std::printf("\n");
  std::fflush(stdout);
}
}  // namespace

int main(int argc, char** argv) {
  std::string model, ids_path, backend = "cpu";
  std::uint32_t ctx = 0;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i];
    if (k == "--model") model = argv[i + 1];
    else if (k == "--ids") ids_path = argv[i + 1];
    else if (k == "--backend") backend = argv[i + 1];
    else if (k == "--ctx") ctx = std::strtoul(argv[i + 1], nullptr, 10);
  }
  std::string err;
  auto reader = gufo::core::GgufReader::OpenFile(model, &err);
  if (!reader) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
  auto weights = LlamaModelWeights::LoadFromGguf(*reader, &err);
  if (!weights) { std::fprintf(stderr, "bind: %s\n", err.c_str()); return 1; }
  std::vector<std::uint32_t> ids;
  {
    std::ifstream in(ids_path);
    std::uint32_t v;
    while (in >> v) ids.push_back(v);
  }
  if (ids.empty()) { std::fprintf(stderr, "no ids\n"); return 1; }
  const std::uint32_t use_ctx = ctx ? ctx : weights->config.context_length;
  std::unique_ptr<LlamaForward> cpu;
  std::unique_ptr<LlamaGpuForward> gpu;
  if (backend == "gpu") {
    gpu = std::make_unique<LlamaGpuForward>(*weights, use_ctx, &err);
    if (!gpu->Valid()) { std::fprintf(stderr, "gpu: %s\n", err.c_str()); return 1; }
  } else {
    cpu = std::make_unique<LlamaForward>(*weights, use_ctx);
  }
  std::vector<float> logits(weights->config.vocab_size);
  const bool ok = gpu ? gpu->Prefill(ids, logits, &err)
                      : cpu->Prefill(ids, logits, &err);
  if (!ok) { std::fprintf(stderr, "prefill: %s\n", err.c_str()); return 1; }
  PrintStats(logits);
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line == "quit") break;
    std::istringstream ss(line);
    std::string cmd;
    ss >> cmd;
    if (cmd == "feed") {
      std::uint32_t id = 0;
      ss >> id;
      const bool s = gpu ? gpu->DecodeStep(id, logits, &err)
                         : cpu->DecodeStep(id, logits, &err);
      if (!s) { std::fprintf(stderr, "feed: %s\n", err.c_str()); return 1; }
      PrintStats(logits);
    } else if (cmd == "gen") {
      const std::uint32_t id = static_cast<std::uint32_t>(
          std::max_element(logits.begin(), logits.end()) - logits.begin());
      const bool s = gpu ? gpu->DecodeStep(id, logits, &err)
                         : cpu->DecodeStep(id, logits, &err);
      if (!s) { std::fprintf(stderr, "gen: %s\n", err.c_str()); return 1; }
      std::printf("G token=%u\n", id);
      PrintStats(logits);
    }
  }
  return 0;
}
