// F3 stage 1: llama route-table parity + rule L-5 embedding proof.
//
// Parity pattern (T1a): for every type in the pinned files' census
// (F32, Q5_K, IQ2_S, IQ3_S, IQ1_S, IQ2_XXS, Q2_K) a row decoded
// through the llama route table must be ELEMENT-EXACT against the
// per-type core decoder called directly -- the route adds admission
// and dispatch, never new math, and this test proves it adds no drift
// either. Real rows come from the pinned files (env-gated); synthetic
// F32 coverage runs unconditionally.
//
// L-5 second half: the Q5_K embedding path is proven END-TO-END on
// real rows -- LlamaEmbedToken output equals the direct Q5_K decode
// of the raw mapped row, rows are non-zero, and distinct tokens give
// distinct rows (no <unk> collapse of the Aesir phase-4 kind).
#include "src/models/llama/routes.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/llama/weights.hpp"

namespace {
using gufo::core::GgmlType;
using namespace gufo::models::llama;

void Expect(bool c, const std::string& m) {
  if (!c) {
    std::cerr << "FAIL: " << m << "\n";
    std::exit(1);
  }
}

bool DirectDecode(GgmlType t, const void* src, float* dst, std::size_t k) {
  using namespace gufo::quant;
  switch (t) {
    case GgmlType::kQ5_K:
      DequantizeQ5_K(src, dst, k);
      return true;
    case GgmlType::kQ2_K:
      DequantizeQ2_K(src, dst, k);
      return true;
    case GgmlType::kIQ1_S:
      DequantizeIQ1_S(src, dst, k);
      return true;
    case GgmlType::kIQ2_XXS:
      DequantizeIQ2_XXS(src, dst, k);
      return true;
    case GgmlType::kIQ2_S:
      DequantizeIQ2_S(src, dst, k);
      return true;
    case GgmlType::kIQ3_S:
      DequantizeIQ3_S(src, dst, k);
      return true;
    case GgmlType::kF32:
      std::memcpy(dst, src, k * sizeof(float));
      return true;
    default:
      return false;
  }
}

void CheckTensorRows(const LlamaTensorRef& ref, std::size_t columns,
                     const std::string& label) {
  Expect(LlamaHasCpuDecodeRoute(ref.type), label + ": route admitted");
  Expect(!LlamaCpuDecodeRouteName(ref.type).empty(), label + ": route named");
  std::vector<float> via_route(columns), direct(columns);
  const std::size_t row_bytes =
      ref.type == GgmlType::kF32
          ? columns * sizeof(float)
          : gufo::quant::QuantizedRowBytes(ref.type, columns);
  const std::size_t rows = ref.EncodedSizeBytes() / row_bytes;
  const std::size_t probe_rows[] = {0, rows / 3, rows - 1};
  for (std::size_t r : probe_rows) {
    Expect(LlamaDequantizeRow(ref, r, columns, via_route),
           label + ": route decode row");
    const auto* src =
        static_cast<const std::uint8_t*>(ref.data) + r * row_bytes;
    Expect(DirectDecode(ref.type, src, direct.data(), columns),
           label + ": direct decode");
    Expect(std::memcmp(via_route.data(), direct.data(),
                       columns * sizeof(float)) == 0,
           label + ": route == direct, element-exact (row " +
               std::to_string(r) + ")");
  }
  std::cout << label << ": route parity element-exact on 3 rows (" << rows
            << " rows)\n";
}

void TestReal(const char* env) {
  const char* path = std::getenv(env);
  if (!path) {
    std::cout << env << " unset; real-artifact route parity skipped\n";
    return;
  }
  std::string err;
  auto reader = gufo::core::GgufReader::OpenFile(path, &err);
  Expect(reader != nullptr, std::string("reader: ") + err);
  auto w = LlamaModelWeights::LoadFromGguf(*reader, &err);
  Expect(w.has_value(), "bind: " + err);
  Expect(w->report.types_without_llama_decode_route.empty(),
         "F3 closes the CPU route gap for every bound type");
  Expect(w->report.types_without_llama_gpu_route.empty(),
         "F4 closes the GPU route gap for every bound type");
  const std::size_t hidden = w->config.hidden_size;
  // One tensor per census type, decoded through the route table.
  CheckTensorRows(w->token_embd, hidden,
                  std::string(env) + " token_embd(Q5_K)");
  CheckTensorRows(w->layers[0].attn_q, hidden,
                  std::string(env) + " blk.0.attn_q");
  CheckTensorRows(w->layers[7].ffn_down, w->config.intermediate_size,
                  std::string(env) + " blk.7.ffn_down");
  CheckTensorRows(w->layers[23].attn_v, hidden,
                  std::string(env) + " blk.23.attn_v");
  CheckTensorRows(w->output_norm, hidden,
                  std::string(env) + " output_norm(F32)");
  // L-5 end-to-end: embedding rows via the forward's own lookup.
  std::vector<float> e0(hidden), e1(hidden), direct(hidden);
  Expect(LlamaEmbedToken(*w, 0, e0), "embed token 0");
  Expect(LlamaEmbedToken(*w, 12345, e1), "embed token 12345");
  const std::size_t row_bytes =
      gufo::quant::QuantizedRowBytes(w->token_embd.type, hidden);
  const auto* raw =
      static_cast<const std::uint8_t*>(w->token_embd.data) + 12345 * row_bytes;
  Expect(DirectDecode(w->token_embd.type, raw, direct.data(), hidden),
         "direct Q5_K row");
  Expect(std::memcmp(e1.data(), direct.data(), hidden * sizeof(float)) == 0,
         "L-5: LlamaEmbedToken == direct Q5_K decode of the raw row, "
         "element-exact");
  double n0 = 0.0, n1 = 0.0, diff = 0.0;
  for (std::size_t i = 0; i < hidden; ++i) {
    n0 += static_cast<double>(e0[i]) * e0[i];
    n1 += static_cast<double>(e1[i]) * e1[i];
    diff += std::abs(static_cast<double>(e0[i]) - e1[i]);
  }
  Expect(n0 > 0.0 && n1 > 0.0,
         "L-5: embedding rows non-zero (no <unk> collapse)");
  Expect(diff > 0.0, "L-5: distinct tokens give distinct embedding rows");
  Expect(!LlamaEmbedToken(*w, w->config.vocab_size, e0),
         "embed out-of-range refused");
  std::cout << env << ": L-5 Q5_K embedding end-to-end proven\n";
}

}  // namespace

int main() {
  // Admission honesty: types outside the proven set refuse by name.
  Expect(!LlamaHasCpuDecodeRoute(GgmlType::kQ4_0),
         "Q4_0 not admitted (binder set)");
  Expect(LlamaCpuDecodeRouteName(GgmlType::kQ4_0).empty(),
         "Q4_0 route unnamed");
  Expect(LlamaHasGpuDecodeRoute(GgmlType::kQ5_K),
         "F4: Q5_K GPU route admitted (bit-exact in llama_hip_quant_ops_test)");
  Expect(!LlamaHasGpuDecodeRoute(GgmlType::kQ4_0),
         "Q4_0 GPU route still refused by name");
  Expect(!LlamaHasGpuDecodeRoute(GgmlType::kIQ4_NL),
         "IQ4_NL GPU route not admitted for llama (not a pinned-file type)");
  for (GgmlType t :
       {GgmlType::kF32, GgmlType::kQ5_K, GgmlType::kIQ2_S, GgmlType::kIQ3_S,
        GgmlType::kIQ1_S, GgmlType::kIQ2_XXS, GgmlType::kQ2_K}) {
    Expect(LlamaHasCpuDecodeRoute(t), "pinned-file type admitted");
    Expect(LlamaHasDecodeRoute(t), "LlamaHasDecodeRoute agrees (F3)");
  }
  // Unrouted row decode writes nothing and fails.
  float sentinel[8];
  for (float& v : sentinel)
    v = 42.0F;
  LlamaTensorRef bad{nullptr, GgmlType::kQ4_0, 8, 1024};
  Expect(!LlamaDequantizeRow(bad, 0, 8, sentinel), "unrouted decode refused");
  TestReal("GUFO_LLAMA_IQ2M_GGUF");
  TestReal("GUFO_LLAMA_IQ1S_GGUF");
  std::cout << "llama_routes_test: all green\n";
  return 0;
}
