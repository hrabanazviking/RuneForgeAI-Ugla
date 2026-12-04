// F16-079: prefill/decode attention consistency for the gemma4
// extension. The house was bitten by prefill-right/decode-wrong (the
// silent no-op); consistency is a standing battery rule, not a
// memory. gemma4's Attention entry splits by row count: rows >
// kSplitRows (16) take the prefill road (binary16 WMMA for global
// layers), rows == 1 take the RowSplit decode road. This test runs
// the same sequence both ways over the same binary16 KV cache, for
// the admitted extension shapes -- sliding head_dim 256 (E4B shape,
// window 512 / ring 768, GQA 8/2 = G4, the F16-058 grouped RowSplit
// shape) and global head_dim 512 (32/4 production shape and an 8/2
// G4 shape) -- and requires per (layer, row) cosine 1.00 within the
// filed band (kCosGate; wider than the core band because the WMMA
// prefill road rounds Q and probabilities to binary16, the same
// rounding the suite's 1e-2 prefill error limit already files).
// "Layer" is an independent synthetic layer (own RNG stream, own
// cache). A silent no-op on either road fails the cosine outright
// (outputs are NaN-filled before every launch).
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <gufo/ext/experimental/hip_utils.hpp>

#include "hip/kernels.hpp"
#include "tests/check.hpp"

namespace k = gufo::models::gemma4::rocm;
using gemma4_test::Require;

namespace {

constexpr double kCosGate = 0.999;  // cosine 1.00 +/- band (WMMA road)
constexpr std::uint32_t kLayers = 3;
double worst_cos = 1.0;
std::string worst_tag;

std::uint16_t ToHalf(float x) {
  const _Float16 h = static_cast<_Float16>(x);
  std::uint16_t bits;
  std::memcpy(&bits, &h, 2);
  return bits;
}

template <class T>
T* Device(const std::vector<T>& host) {
  T* ptr = nullptr;
  HIP_CHECK(hipMalloc(&ptr, host.size() * sizeof(T) + 16));
  HIP_CHECK(hipMemcpy(ptr, host.data(), host.size() * sizeof(T),
                      hipMemcpyHostToDevice));
  return ptr;
}

struct Shape {
  std::uint32_t head_dim;
  std::uint32_t heads;
  std::uint32_t kv_heads;
  std::uint32_t rows;
  std::uint32_t first_position;
  std::uint32_t window;
  std::uint32_t ring;
  const char* name;
};

std::vector<float> RunRows(const Shape& s, const std::vector<float>& q,
                           const std::vector<std::uint16_t>& kc,
                           const std::vector<std::uint16_t>& vc,
                           std::uint32_t rows, std::uint32_t first_position,
                           std::uint32_t max_keys) {
  float* dq = Device(q);
  auto* dk = Device(kc);
  auto* dv = Device(vc);
  std::vector<float> out(std::size_t{rows} * s.heads * s.head_dim, NAN);
  float* dout = Device(out);
  std::vector<float> partials(
      k::AttentionPartialFloats(rows, s.heads, s.head_dim, max_keys));
  float* dpart = Device(partials);
  k::AttentionArgs a{};
  a.q = dq;
  a.k_cache = dk;
  a.v_cache = dv;
  a.out = dout;
  a.partials = dpart;
  a.rows = rows;
  a.heads = s.heads;
  a.kv_heads = s.kv_heads;
  a.head_dim = s.head_dim;
  a.first_position = first_position;
  a.shared_position = false;
  a.key_limit = std::numeric_limits<std::uint32_t>::max();
  a.window = s.window;
  a.ring = s.ring;
  k::Attention(a, nullptr);
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(out.data(), dout, out.size() * 4,
                      hipMemcpyDeviceToHost));
  for (void* p : {static_cast<void*>(dq), static_cast<void*>(dk),
                  static_cast<void*>(dv), static_cast<void*>(dout),
                  static_cast<void*>(dpart)}) {
    HIP_CHECK(hipFree(p));
  }
  return out;
}

double Cosine(const float* a, const float* b, std::size_t n) {
  double da = 0.0, db = 0.0, dd = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    da += static_cast<double>(a[i]) * a[i];
    db += static_cast<double>(b[i]) * b[i];
    dd += static_cast<double>(a[i]) * b[i];
  }
  return dd / std::sqrt(da * db);
}

void CheckShape(const Shape& s, std::mt19937& rng) {
  const std::uint32_t D = s.head_dim;
  const std::uint32_t last = s.first_position + s.rows - 1;
  const std::uint32_t max_keys = last + 1;
  const std::uint32_t slots = s.ring != 0 ? s.ring : max_keys;
  for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<float> q(std::size_t{s.rows} * s.heads * D);
    for (float& v : q) v = normal(rng) * 0.35F;
    std::vector<std::uint16_t> kc(std::size_t{slots} * s.kv_heads * D);
    std::vector<std::uint16_t> vc(kc.size());
    for (auto& v : kc) v = ToHalf(normal(rng));
    for (auto& v : vc) v = ToHalf(normal(rng));

    const auto pre = RunRows(s, q, kc, vc, s.rows, s.first_position,
                             max_keys);
    for (std::uint32_t r = 0; r < s.rows; ++r) {
      std::vector<float> q1(q.begin() + std::size_t{r} * s.heads * D,
                            q.begin() + std::size_t{r + 1} * s.heads * D);
      const auto dec = RunRows(s, q1, kc, vc, 1, s.first_position + r,
                               max_keys);
      for (float v : dec) {
        Require(std::isfinite(v),
                std::string(s.name) + ": decode row not finite");
      }
      const double c =
          Cosine(&pre[std::size_t{r} * s.heads * D], dec.data(),
                 std::size_t{s.heads} * D);
      const std::string tag = std::string(s.name) + " layer " +
                              std::to_string(layer) + " row " +
                              std::to_string(r);
      if (c < worst_cos) {
        worst_cos = c;
        worst_tag = tag;
      }
      Require(c >= kCosGate,
              tag + ": prefill/decode cosine " + std::to_string(c) +
                  " below gate " + std::to_string(kCosGate));
      for (std::uint32_t h = 0; h < s.heads; ++h) {
        const double ch = Cosine(
            &pre[(std::size_t{r} * s.heads + h) * D], &dec[h * D], D);
        if (ch < worst_cos) {
          worst_cos = ch;
          worst_tag = tag + " head " + std::to_string(h);
        }
        Require(ch >= kCosGate,
                tag + " head " + std::to_string(h) +
                    ": prefill/decode cosine " + std::to_string(ch) +
                    " below gate " + std::to_string(kCosGate));
      }
    }
    std::cout << s.name << " layer " << layer
              << ": prefill/decode rows agree, worst cosine so far "
              << worst_cos << " at " << worst_tag << '\n';
  }
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "SKIP: no HIP device\n";
    return 77;
  }
  return gemma4_test::Run([] {
    std::mt19937 rng(20261204);
    CheckShape({256, 8, 2, 40, 1000, 512, 768, "sliding-256 E4B G4"},
               rng);
    CheckShape({512, 32, 4, 40, 600, 0, 0, "global-512 32/4"}, rng);
    CheckShape({512, 8, 2, 33, 1500, 0, 0, "global-512 G4"}, rng);
    std::cout << "CONS79 gemma4 worst cosine " << worst_cos << " at "
              << worst_tag << " gate " << kCosGate << '\n';
    Require(worst_cos >= kCosGate, "gemma4 worst cosine below gate");
  });
}
