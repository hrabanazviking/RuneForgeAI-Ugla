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

  // F16-096: the fused-gather batched path must be BYTE-IDENTICAL to
  // gather + batched for every admitted table format, and must decline
  // narrow rows (the executor keeps the sequential road there).
  {
    const std::uint32_t total = static_cast<std::uint32_t>(f.dims.Total());
    constexpr std::uint32_t kVocab = 64;
    std::vector<std::int32_t> tokens(kRows);
    std::uint32_t state = 0xF16096U;
    for (std::int32_t& t : tokens) {
      state = state * 1664525U + 1013904223U;
      t = static_cast<std::int32_t>((state >> 8) % kVocab);
    }
    auto* dtokens = Device(tokens.data(), tokens.size());
    float* dfused = nullptr;
    HIP_CHECK(hipMalloc(&dfused, std::size_t{kRows} * total * sizeof(float)));
    auto check_format = [&](const void* table, gufo::core::GgmlType type,
                            const char* name) {
      Req(rocm::PleGatherPerLayerEmbeddings(table, type, dtokens, kRows,
                                            total, d.dr, nullptr));
      RunBatched(f, d, kRows);
      Req(rocm::PleProjectPerLayerInputsFused(
          f.dims, d.dx, d.dw, d.dn, table, type, dtokens, f.eps, kRows,
          d.dscratch, dfused, d.dhalf, nullptr));
      HIP_CHECK(hipStreamSynchronize(nullptr));
      const std::vector<float> bat = Host(d.dbat, std::size_t{kRows} * total);
      const std::vector<float> fus = Host(dfused, std::size_t{kRows} * total);
      Req(std::memcmp(bat.data(), fus.data(),
                      bat.size() * sizeof(float)) == 0);
      std::cout << "fused_" << name
                << "_2048 bit-identical to gather+batched\n";
    };
    std::vector<_Float16> table16(std::size_t{kVocab} * total);
    for (_Float16& v : table16) {
      v = static_cast<_Float16>(ple_proj_test::LcgValue(state, -1.0F, 1.0F));
    }
    auto* dt16 = Device(table16.data(), table16.size());
    check_format(dt16, gufo::core::GgmlType::kF16, "f16");
    std::vector<std::uint8_t> table8(std::size_t{kVocab} * (total / 32) * 34);
    for (std::uint8_t& b : table8) {
      state = state * 1664525U + 1013904223U;
      b = static_cast<std::uint8_t>((state >> 8) & 0xFF);
    }
    for (std::size_t blk = 0; blk < table8.size() / 34; ++blk) {
      table8[blk * 34] = 0x00;
      table8[blk * 34 + 1] = 0x38;  // d = 0.5 in binary16
    }
    auto* dt8 = Device(table8.data(), table8.size());
    check_format(dt8, gufo::core::GgmlType::kQ8_0, "q8_0");
    std::vector<std::uint8_t> table6(std::size_t{kVocab} * (total / 256) * 210);
    for (std::uint8_t& b : table6) {
      state = state * 1664525U + 1013904223U;
      b = static_cast<std::uint8_t>((state >> 8) & 0xFF);
    }
    for (std::size_t blk = 0; blk < table6.size() / 210; ++blk) {
      table6[blk * 210 + 208] = 0x00;
      table6[blk * 210 + 209] = 0x38;  // d = 0.5 in binary16
    }
    auto* dt6 = Device(table6.data(), table6.size());
    check_format(dt6, gufo::core::GgmlType::kQ6_K, "q6_k");
    Req(!rocm::PleProjectPerLayerInputsFused(
        f.dims, d.dx, d.dw, d.dn, dt16, gufo::core::GgmlType::kF16, dtokens,
        f.eps, 16, d.dscratch, dfused, d.dhalf, nullptr));
    std::cout << "fused_16 declined (sequential road kept)\n";
  }
  // F16-096 profile at the real E4B geometry (hidden 2560, ple_dim 256,
  // 42 layers, ple_total 10752) at the 2048-row serve chunk: the PLE
  // step-0+1 cost the gate divides by the pp2048 prefill time.
  {
    g4::PleProjDims rd;
    rd.hidden = 2560;
    rd.ple_dim = 256;
    rd.layers = 42;
    const Fixture rf = MakeFixture(rd, kRows, 0xF16096U);
    const Dev rdev(rf);
    const std::uint32_t rtotal = static_cast<std::uint32_t>(rd.Total());
    constexpr std::uint32_t kVocab = 64;
    std::vector<_Float16> table16(std::size_t{kVocab} * rtotal);
    std::uint32_t state = 0xF16096U;
    for (_Float16& v : table16) {
      v = static_cast<_Float16>(ple_proj_test::LcgValue(state, -1.0F, 1.0F));
    }
    std::vector<std::int32_t> tokens(kRows);
    for (std::int32_t& t : tokens) {
      state = state * 1664525U + 1013904223U;
      t = static_cast<std::int32_t>((state >> 8) % kVocab);
    }
    auto* dtable = Device(table16.data(), table16.size());
    auto* dtokens = Device(tokens.data(), tokens.size());
    float* dfused = nullptr;
    HIP_CHECK(hipMalloc(&dfused, std::size_t{kRows} * rtotal * sizeof(float)));
    auto gather = [&] {
      Req(rocm::PleGatherPerLayerEmbeddings(
          dtable, gufo::core::GgmlType::kF16, dtokens, kRows, rtotal,
          rdev.dr, nullptr));
    };
    auto batched = [&] {
      Req(rocm::PleProjectPerLayerInputsBatched(
          rd, rdev.dx, rdev.dw, rdev.dn, rdev.dr, rf.eps, kRows,
          rdev.dscratch, rdev.dbat, rdev.dhalf, nullptr));
    };
    auto fused = [&] {
      Req(rocm::PleProjectPerLayerInputsFused(
          rd, rdev.dx, rdev.dw, rdev.dn, dtable, gufo::core::GgmlType::kF16,
          dtokens, rf.eps, kRows, rdev.dscratch, dfused, rdev.dhalf,
          nullptr));
    };
    gather();
    batched();
    fused();
    HIP_CHECK(hipStreamSynchronize(nullptr));
    const std::vector<float> bat = Host(rdev.dbat, std::size_t{kRows} * rtotal);
    const std::vector<float> fus = Host(dfused, std::size_t{kRows} * rtotal);
    Req(std::memcmp(bat.data(), fus.data(), bat.size() * sizeof(float)) == 0);
    std::cout << "fused_real2048 bit-identical to gather+batched\n";
    const double g_ms = TimeMs(gather, 20);
    const double b_ms = TimeMs(batched, 20);
    const double gb_ms = TimeMs([&] { gather(); batched(); }, 20);
    const double fu_ms = TimeMs(fused, 20);
    std::cout << "real2048 gather_ms=" << g_ms << " batched_ms=" << b_ms
              << " gather+batched_ms=" << gb_ms << " fused_ms=" << fu_ms
              << "\n";
  }
  std::cout << "PLE_PREFILL_OPS_PASS\n";
  return 0;
}
