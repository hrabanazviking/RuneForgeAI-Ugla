// F16-024 gate (GPU): the batched PLE prefill path
// (hip/ple_proj.hpp PleProjectPerLayerInputsBatched) against the
// sequential F16-023 path (PleProjectPerLayerInputs chunked at
// kMaxHalfGemvRows, exactly as the executor used to run every chunk).
// Checks: (1) at rows <= kMaxHalfGemvRows the batched entry delegates
// and is BIT-IDENTICAL to the sequential op; (2) at prefill widths
// (17 and the serve chunk 2048) every row's ple_in agrees with the
// sequential path at cosine >= 0.999 (the campaign device standard;
// the batched road narrows activations to binary16 and accumulates in
// the WMMA GEMM's order, as the executor's own binary16 prefill
// projections do); (3) the device gather at 2048 rows stays
// bit-identical to the host gather values. Prints per-shape timing
// of both projection paths (the profile the slice files).
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#include "hip/gemv.hpp"
#include "hip/ple_gather.hpp"
#include "hip/ple_proj.hpp"
#include "tests/check.hpp"
#include "tests/ple_proj_fixture.hpp"

inline void Req(bool c) { gemma4_test::Require(c, "ple_prefill_ops check failed"); }
using ple_proj_test::Fixture;
using ple_proj_test::MakeFixture;
namespace g4 = gufo::models::gemma4;
namespace rocm = gufo::models::gemma4::rocm;

#define HIP_CHECK(call)                                                     \
  do {                                                                      \
    const hipError_t err_ = (call);                                         \
    if (err_ != hipSuccess) {                                               \
      throw std::runtime_error(std::string("HIP error: ") +                 \
                               hipGetErrorString(err_));                    \
    }                                                                       \
  } while (0)

namespace {

template <class T>
T* Device(const T* host, std::size_t n) {
  T* ptr = nullptr;
  HIP_CHECK(hipMalloc(&ptr, n * sizeof(T)));
  if (n != 0) {
    HIP_CHECK(hipMemcpy(ptr, host, n * sizeof(T), hipMemcpyHostToDevice));
  }
  return ptr;
}

template <class T>
std::vector<T> Host(const T* dev, std::size_t n) {
  std::vector<T> out(n);
  HIP_CHECK(hipMemcpy(out.data(), dev, n * sizeof(T), hipMemcpyDeviceToHost));
  return out;
}

struct Dev {
  float* dx = nullptr;
  void* dw = nullptr;
  float* dn = nullptr;
  float* dr = nullptr;
  float* dscratch = nullptr;
  float* dseq = nullptr;
  float* dbat = nullptr;
  void* dhalf = nullptr;
  explicit Dev(const Fixture& f) {
    const std::size_t total = f.dims.Total();
    dx = Device(f.x0.data(), f.x0.size());
    dw = Device(f.weights.data(), f.weights.size());
    dn = Device(f.norm_weight.data(), f.norm_weight.size());
    dr = Device(f.ple_raw.data(), f.ple_raw.size());
    HIP_CHECK(hipMalloc(&dscratch, f.rows * total * sizeof(float)));
    HIP_CHECK(hipMalloc(&dseq, f.rows * total * sizeof(float)));
    HIP_CHECK(hipMalloc(&dbat, f.rows * total * sizeof(float)));
    HIP_CHECK(hipMalloc(&dhalf, f.rows * f.dims.hidden * sizeof(__half)));
  }
};

void RunSequential(const Fixture& f, const Dev& d, std::uint32_t rows) {
  const std::size_t total = f.dims.Total();
  for (std::uint32_t begin = 0; begin < rows;
       begin += rocm::kMaxHalfGemvRows) {
    const std::uint32_t chunk =
        std::min<std::uint32_t>(rocm::kMaxHalfGemvRows, rows - begin);
    const std::size_t off = std::size_t{begin} * total;
    Req(rocm::PleProjectPerLayerInputs(
        f.dims, d.dx + std::size_t{begin} * f.dims.hidden, d.dw, d.dn,
        d.dr + off, f.eps, chunk, d.dscratch + off, d.dseq + off, nullptr));
  }
}

void RunBatched(const Fixture& f, const Dev& d, std::uint32_t rows) {
  Req(rocm::PleProjectPerLayerInputsBatched(
      f.dims, d.dx, d.dw, d.dn, d.dr, f.eps, rows, d.dscratch, d.dbat,
      d.dhalf, nullptr));
}

void Compare(const Fixture& f, const Dev& d, std::uint32_t rows,
             bool bit_identical) {
  const std::size_t total = f.dims.Total();
  const std::vector<float> seq = Host(d.dseq, std::size_t{rows} * total);
  const std::vector<float> bat = Host(d.dbat, std::size_t{rows} * total);
  if (bit_identical) {
    Req(std::memcmp(seq.data(), bat.data(),
                        std::size_t{rows} * total * sizeof(float)) == 0);
    std::cout << "rows=" << rows << " bit-identical to sequential\n";
    return;
  }
  double worst_cos = 1.0;
  double max_abs = 0.0;
  for (std::uint32_t r = 0; r < rows; ++r) {
    const float* a = seq.data() + std::size_t{r} * total;
    const float* b = bat.data() + std::size_t{r} * total;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < total; ++i) {
      dot += static_cast<double>(a[i]) * b[i];
      na += static_cast<double>(a[i]) * a[i];
      nb += static_cast<double>(b[i]) * b[i];
      max_abs = std::max(max_abs,
                         static_cast<double>(std::fabs(a[i] - b[i])));
    }
    worst_cos = std::min(worst_cos, dot / std::sqrt(na * nb));
  }
  std::cout << "rows=" << rows << " worst_cosine=" << worst_cos
            << " max_abs=" << max_abs << "\n";
  Req(worst_cos >= 0.999);
}

template <class Fn>
double TimeMs(Fn&& fn, int iters) {
  hipEvent_t a, b;
  HIP_CHECK(hipEventCreate(&a));
  HIP_CHECK(hipEventCreate(&b));
  fn();
  HIP_CHECK(hipStreamSynchronize(nullptr));
  HIP_CHECK(hipEventRecord(a, nullptr));
  for (int i = 0; i < iters; ++i) fn();
  HIP_CHECK(hipEventRecord(b, nullptr));
  HIP_CHECK(hipStreamSynchronize(nullptr));
  float ms = 0.0F;
  HIP_CHECK(hipEventElapsedTime(&ms, a, b));
  HIP_CHECK(hipEventDestroy(a));
  HIP_CHECK(hipEventDestroy(b));
  return ms / iters;
}

}  // namespace

int main() {
  g4::PleProjDims dims;
  dims.hidden = 512;
  dims.ple_dim = 256;
  dims.layers = 4;
  constexpr std::uint32_t kRows = 2048;
  const Fixture f = MakeFixture(dims, kRows, 0xF16024U);
  const Dev d(f);
  for (const std::uint32_t rows :
       {16U, 17U, 64U, 512U, kRows}) {
    RunSequential(f, d, rows);
    RunBatched(f, d, rows);
    HIP_CHECK(hipStreamSynchronize(nullptr));
    Compare(f, d, rows, rows <= rocm::kMaxHalfGemvRows);
  }
  const double seq_ms = TimeMs([&] { RunSequential(f, d, kRows); }, 20);
  const double bat_ms = TimeMs([&] { RunBatched(f, d, kRows); }, 20);
  std::cout << "proj_2048 sequential_ms=" << seq_ms
            << " batched_ms=" << bat_ms << "\n";
  Req(bat_ms < seq_ms);
  // Gather at the serve chunk width: bit-identical to host values.
  {
    const std::uint32_t total = static_cast<std::uint32_t>(dims.Total());
    constexpr std::uint32_t kVocab = 64;
    std::vector<_Float16> table(std::size_t{kVocab} * total);
    std::uint32_t state = 0x6A77E3U;
    for (_Float16& v : table) {
      v = static_cast<_Float16>(
          ple_proj_test::LcgValue(state, -1.0F, 1.0F));
    }
    std::vector<std::int32_t> tokens(kRows);
    for (std::int32_t& t : tokens) {
      state = state * 1664525U + 1013904223U;
      t = static_cast<std::int32_t>((state >> 8) % kVocab);
    }
    auto* dtable = Device(table.data(), table.size());
    auto* dtokens = Device(tokens.data(), tokens.size());
    float* draw = nullptr;
    HIP_CHECK(hipMalloc(&draw, std::size_t{kRows} * total * sizeof(float)));
    Req(rocm::PleGatherPerLayerEmbeddings(
        dtable, gufo::core::GgmlType::kF16, dtokens, kRows, total, draw,
        nullptr));
    const std::vector<float> got = Host(draw, std::size_t{kRows} * total);
    for (std::uint32_t r = 0; r < kRows; ++r) {
      for (std::uint32_t i = 0; i < total; ++i) {
        const float want = static_cast<float>(
            table[std::size_t{tokens[r]} * total + i]);
        Req(got[std::size_t{r} * total + i] == want);
      }
    }
    std::cout << "gather_2048 bit-identical\n";
  }
  std::cout << "PLE_PREFILL_OPS_PASS\n";
  return 0;
}
