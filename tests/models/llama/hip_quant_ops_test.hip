// F4 stage 1: parity battery for the llama family's own HIP Sub16
// decoders (src/families/llama/hip_common/quant_ops.hpp) and decode
// GEMV (src/families/llama/kernels), T1a pattern:
//   * element parity: GPU dequantize vs the CPU oracle
//     (quant::DequantizeRow) -- BIT-EXACT (max abs err 0 required) on
//     real rows sampled from both pinned SmolLM2 files + PRNG rows;
//   * decode GEMV parity: LaunchLlamaGemv vs a DequantizeRow-based
//     fp64 dot on rows assembled from real blocks.
// Types graded: the 7 pinned-file types (F32, Q5_K, IQ2_S, IQ3_S,
// IQ1_S, IQ2_XXS, Q2_K). Skips (77) with no GPU or missing fixtures.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/families/llama/hip_common/quant_ops.hpp"
#include "src/families/llama/kernels/ops.hpp"
#include "src/models/llama/weights.hpp"

namespace {
using gufo::core::GgmlType;
bool g_failed = false;
void Expect(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what.c_str());
    g_failed = true;
  }
}
// Core's QuantizedRowBytes returns 0 for the unquantized types (the
// F3 routes finding); size dense rows by element size instead.
std::size_t RowBytes(GgmlType type, std::size_t elems) {
  const std::size_t q = gufo::quant::QuantizedRowBytes(type, elems);
  if (q != 0) return q;
  return elems * sizeof(float);  // F32 (the only dense type graded)
}
std::uint32_t NextRandom(std::uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

bool CheckRowParity(GgmlType type, const void* host_row, std::size_t elems,
                    const std::string& label) {
  const std::size_t row_bytes = RowBytes(type, elems);
  std::vector<float> cpu(elems);
  if (!gufo::quant::DequantizeRow(type, host_row, cpu.data(), elems)) {
    Expect(false, label + ": CPU oracle refused");
    return false;
  }
  void* d_src = nullptr;
  float* d_out = nullptr;
  if (hipMalloc(&d_src, row_bytes) != hipSuccess ||
      hipMalloc(&d_out, elems * sizeof(float)) != hipSuccess) {
    Expect(false, label + ": hipMalloc");
    return false;
  }
  hipMemcpy(d_src, host_row, row_bytes, hipMemcpyHostToDevice);
  const bool launched =
      gufo::llama_hip::LaunchLlamaDequantize(d_src, type, elems, d_out, nullptr);
  std::vector<float> gpu(elems);
  hipMemcpy(gpu.data(), d_out, elems * sizeof(float), hipMemcpyDeviceToHost);
  hipFree(d_src);
  hipFree(d_out);
  Expect(launched, label + ": launcher admitted");
  double max_err = 0.0;
  for (std::size_t i = 0; i < elems; ++i) {
    max_err = std::max(
        max_err, static_cast<double>(std::abs(gpu[i] - cpu[i])));
  }
  std::printf("[parity] %s elems=%zu max_abs_err=%.9g\n", label.c_str(),
              elems, max_err);
  Expect(max_err == 0.0, label + ": bit-exact (max abs err 0)");
  return max_err == 0.0;
}

bool CheckGemvParity(GgmlType type, const void* host_w, std::size_t rows,
                     std::size_t k, const std::string& label) {
  const std::size_t row_bytes = RowBytes(type, k);
  std::vector<float> x(k);
  std::uint32_t rng = 0xC0FFEE;
  for (float& v : x) v = (NextRandom(rng) / 4294967296.0F) * 2.0F - 1.0F;
  std::vector<double> ref(rows, 0.0);
  std::vector<float> row(k);
  for (std::size_t r = 0; r < rows; ++r) {
    const auto* src = static_cast<const std::uint8_t*>(host_w) + r * row_bytes;
    if (!gufo::quant::DequantizeRow(type, src, row.data(), k)) return false;
    for (std::size_t i = 0; i < k; ++i) ref[r] += static_cast<double>(row[i]) * x[i];
  }
  void* d_w = nullptr;
  float* d_x = nullptr;
  float* d_y = nullptr;
  hipMalloc(&d_w, row_bytes * rows);
  hipMalloc(&d_x, k * sizeof(float));
  hipMalloc(&d_y, rows * sizeof(float));
  hipMemcpy(d_w, host_w, row_bytes * rows, hipMemcpyHostToDevice);
  hipMemcpy(d_x, x.data(), k * sizeof(float), hipMemcpyHostToDevice);
  const bool launched =
      gufo::llama_hip::LaunchLlamaGemv(d_w, type, d_x, rows, k, d_y, nullptr);
  std::vector<float> gpu(rows);
  hipMemcpy(gpu.data(), d_y, rows * sizeof(float), hipMemcpyDeviceToHost);
  hipFree(d_w);
  hipFree(d_x);
  hipFree(d_y);
  Expect(launched, label + ": GEMV launcher admitted");
  double max_rel = 0.0;
  for (std::size_t r = 0; r < rows; ++r) {
    const double denom = std::max(1.0, std::abs(ref[r]));
    max_rel = std::max(max_rel, std::abs(gpu[r] - ref[r]) / denom);
  }
  std::printf("[gemv] %s rows=%zu k=%zu max_rel_err=%.9g\n", label.c_str(),
              rows, k, max_rel);
  Expect(max_rel < 1e-4, label + ": GEMV parity within campaign tolerance");
  return max_rel < 1e-4;
}

int RunFile(const std::string& path) {
  std::string err;
  auto reader = gufo::core::GgufReader::OpenFile(path, &err);
  if (!reader) {
    std::printf("skip: cannot open %s (%s)\n", path.c_str(), err.c_str());
    return 77;
  }
  std::map<GgmlType, const gufo::core::GgufTensorInfo*> first_of_type;
  for (const auto& t : reader->GetTensors()) {
    if (t.dimensions.size() == 2 && !first_of_type.contains(t.type)) {
      first_of_type[t.type] = &t;
    }
  }
  const GgmlType wanted[] = {GgmlType::kF32,    GgmlType::kQ5_K,
                             GgmlType::kIQ2_S,  GgmlType::kIQ3_S,
                             GgmlType::kIQ1_S,  GgmlType::kIQ2_XXS,
                             GgmlType::kQ2_K,   GgmlType::kQ4_K,
                             GgmlType::kQ6_K};
  for (GgmlType type : wanted) {
    const auto it = first_of_type.find(type);
    if (it == first_of_type.end()) continue;
    const auto& t = *it->second;
    const std::size_t k = static_cast<std::size_t>(t.dimensions[0]);
    const std::size_t rows_avail = static_cast<std::size_t>(t.dimensions[1]);
    const std::string tn = std::string(gufo::core::ToString(type));
    Expect(gufo::models::llama::LlamaHasGpuDecodeRoute(type),
           tn + ": GPU route admitted");
    // Real rows: first, middle, last-ish (rows 0, 3, 17 of the tensor).
    const std::size_t row_bytes = RowBytes(type, k);
    for (std::size_t r : {0U, 3U, 17U}) {
      if (r >= rows_avail) continue;
      const auto* src = static_cast<const std::uint8_t*>(t.data) + r * row_bytes;
      CheckRowParity(type, src, k,
                     path + " " + std::string(t.name) + " row " +
                         std::to_string(r));
    }
    // GEMV over 8 real rows.
    CheckGemvParity(type, t.data, std::min<std::size_t>(8, rows_avail), k,
                    path + " " + std::string(t.name));
  }
  return 0;
}

int RunPrng() {
  const GgmlType types[] = {GgmlType::kQ5_K,   GgmlType::kIQ2_S,
                            GgmlType::kIQ3_S,  GgmlType::kIQ1_S,
                            GgmlType::kIQ2_XXS, GgmlType::kQ2_K,
                            GgmlType::kQ4_K,   GgmlType::kQ6_K};
  constexpr std::size_t kElems = 256;
  for (GgmlType type : types) {
    const std::size_t bytes = RowBytes(type, kElems);
    std::vector<std::uint8_t> buf(bytes);
    std::uint32_t rng = 0xBEE5;
    for (auto& b : buf) b = static_cast<std::uint8_t>(NextRandom(rng) & 0xFF);
    // Keep fp16 scale fields finite: zero the first two bytes' exponent
    // extremes by masking -- the oracle defines the semantics either
    // way; NaN scales would poison the comparison with NaN != NaN.
    // ggml block layouts all start with fp16 d (or d/dmin); clamp them
    // to a small finite value (1.0f16 = 0x3C00).
    if (bytes >= 2) {
      buf[0] = 0x00;
      buf[1] = 0x3C;
    }
    if ((type == GgmlType::kQ5_K) && bytes >= 4) {
      buf[2] = 0x00;
      buf[3] = 0x3C;
    }
    CheckRowParity(type, buf.data(), kElems,
                   std::string("prng ") + std::string(gufo::core::ToString(type)));
  }
  // F32 dense row: identity.
  std::vector<float> f32(256);
  std::uint32_t rng = 7;
  for (float& v : f32) v = (NextRandom(rng) / 4294967296.0F) - 0.5F;
  CheckRowParity(GgmlType::kF32, f32.data(), 256, "prng F32");
  return 0;
}
}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::printf("skip: no HIP device\n");
    return 77;
  }
  const char* dir = std::getenv("GUFO_LLAMA_FIXTURE_DIR");
  const std::string base =
      dir ? dir : "/home/volmarr/src/gufo-fixtures-models";
  int rc = 0;
  rc |= RunFile(base + "/SmolLM2-1.7B-Instruct-heretic.i1-IQ2_M.gguf");
  rc |= RunFile(base + "/SmolLM2-1.7B-Instruct-heretic.i1-IQ1_S.gguf");
  // M1: the Ministral file's Q4_K/Q6_K rows (incl. the Q6_K embedding
  // tensor's rows, graded via token_embd as a 2-D tensor) prove the
  // two new GPU routes bit-exact before admission stands.
  {
    const std::string mpath =
        base + "/ministral3/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf";
    FILE* f = std::fopen(mpath.c_str(), "rb");
    if (f) {
      std::fclose(f);
      RunFile(mpath);
    } else {
      std::printf("ministral3 fixture absent; Q4_K/Q6_K real-row parity skipped (PRNG rows still graded)\n");
    }
  }
  if (rc == 77 && g_failed == false) return 77;
  RunPrng();
  std::printf(g_failed ? "LLAMA HIP QUANT: FAIL\n" : "LLAMA HIP QUANT: PASS\n");
  return g_failed ? 1 : 0;
}
