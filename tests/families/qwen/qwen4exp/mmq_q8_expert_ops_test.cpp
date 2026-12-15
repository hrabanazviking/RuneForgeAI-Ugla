// Q4-019 oracle + bench for the Q8_0 routed-expert GEMM/GEMV scope of
// the qwen4exp_mmq library ported in Q4-017.
//
// Q4-017/Q4-018 proved the dense Q8_0 GEMV/GEMM entries. This test
// grades the routed-expert entries at the real Qwen4-35B-A3B geometry
// (40 layers, hidden 2048, 256 experts / 8 used per token, expert_ff
// 512): gate/up site M=512 K=2048, down site M=2048 K=512. All 120
// routed-expert tensors of the artifact are Q8_0 in exactly these two
// shapes (QWEN4_ROADMAP census).
//
//   Leg A (ids oracle): qwen4exp_mmq_build_ids_maps vs the host
//     reference of upstream moe_ids_ops_test.cpp @ 3a21d3c3 (llama.cpp
//     mm_ids_helper contract), adapted from that test's 512-expert /
//     top-10 model to this model's 256 experts / top-8. Exact integer
//     equality of src1/dst/bounds, in both the pair view (si1=used,
//     sis1=1) and the down view (flattened slots, used=1) -- upstream's
//     own two views. Negative ids are counted below expert 0 and their
//     slots left zero; ids past the expert count are dropped.
//   Leg B (routed GEMM, prefill): qwen4exp_mmq_q8_0_moe_raw vs an FP64
//     reference over dequantized weights x raw F32 inputs, output
//     [n_tokens][used][M]; gate = upstream routed_wmma_ops_test.cpp's
//     filed MMQ tolerance: worst |err| < 1e-2 * reference scale (its
//     Ok(): mmq_vs_ref < 1e-2 * scale).
//   Leg C (routed GEMV, decode): qwen4exp_mmq_moe_vec (weight_type 8
//     = Q8_0, upstream WeightType) at 1 and 4 tokens vs the same FP64
//     reference and tolerance; plus batch consistency: the 4-token
//     result vs per-token launches, worst diff reported and graded at
//     the same 1e-2 relative tolerance (byte-exact count reported).
//   Leg D (bench): per-launch medians (launch + hipDeviceSynchronize),
//     printed, not gated.
//
// Scope honesty: upstream moe_epilogue_ops_test.cpp grades the engine
// epilogue kernels (qwen4exp_engine, Q4-028), not this library; the
// ids leg above is this slice's epilogue/ids oracle for the mmq tier,
// exactly the gate QWEN4_ROADMAP Q4-019 names. Fixture MakeQ8_0 and
// the ids Reference/MakeIds patterns are verbatim from upstream
// routed_wmma_ops_test.cpp / moe_ids_ops_test.cpp @ 3a21d3c3 (expert
// count / top-k adapted as noted in Leg A).
#include <gufo/ext/families/qwen/qwen4exp_mmq/qwen4exp_mmq.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
int g_checks = 0;
void Require(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) throw std::runtime_error(what);
}
void CheckHip(hipError_t e, const char* op) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string(op) + ": " + hipGetErrorString(e));
}
std::uint32_t NextRandom(std::uint32_t* state) noexcept {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}
float Uniform(std::uint32_t* state, float scale) {
  return scale * static_cast<float>(static_cast<int>(NextRandom(state) & 0xFFFFU) - 32768) / 32768.0F;
}
struct Experts { std::vector<std::uint8_t> packed; std::vector<float> values; };
// --- upstream fixture, verbatim from routed_wmma_ops_test.cpp @ 3a21d3c3 ---
Experts MakeQ8_0(std::size_t e, std::size_t m, std::size_t k, std::uint32_t seed) {
  Experts w;
  const std::size_t blocks = e * m * (k / 32);
  w.packed.resize(blocks * 34);
  w.values.resize(e * m * k);
  for (std::size_t b = 0; b < blocks; ++b) {
    std::uint8_t* blk = w.packed.data() + b * 34;
    const __half d = __float2half(Uniform(&seed, 0.02F) + 0.03F);
    std::memcpy(blk, &d, 2);
    const float df = __half2float(d);
    for (int j = 0; j < 32; ++j) {
      const auto q = static_cast<std::int8_t>(NextRandom(&seed) & 0xFF);
      blk[2 + j] = static_cast<std::uint8_t>(q);
      w.values[b * 32 + j] = df * static_cast<float>(q);
    }
  }
  return w;
}
// --- end upstream fixture ---
struct DevBuf {
  void* p = nullptr;
  explicit DevBuf(std::size_t bytes) { CheckHip(hipMalloc(&p, bytes + 4096), "hipMalloc"); }
  ~DevBuf() { (void)hipFree(p); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
};
template <typename T> void Up(DevBuf& d, const std::vector<T>& h) {
  CheckHip(hipMemcpy(d.p, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice), "upload");
}
template <typename T> std::vector<T> Down(const DevBuf& d, std::size_t n) {
  std::vector<T> h(n);
  CheckHip(hipMemcpy(h.data(), d.p, n * sizeof(T), hipMemcpyDeviceToHost), "download");
  return h;
}
constexpr int kExperts = 256;
constexpr int kUsed = 8;
constexpr int kQ8_0 = 8;  // upstream WeightType::kQ8_0
// Skewed top-k without replacement (upstream MakeIds pattern); every
// 16th token drops one slot (-1).
std::vector<std::int32_t> MakeIds(int n_tokens, std::uint32_t seed) {
  std::vector<std::int32_t> ids(std::size_t(n_tokens) * kUsed);
  for (int t = 0; t < n_tokens; ++t) {
    std::vector<std::int32_t> chosen;
    while (chosen.size() < kUsed) {
      const std::uint32_t r = NextRandom(&seed);
      const int e = static_cast<int>((r % 4 == 0 ? r / 4 : r / 8) % kExperts);
      if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) chosen.push_back(e);
    }
    if (t % 16 == 7) chosen[3] = -1;
    std::copy(chosen.begin(), chosen.end(), ids.begin() + std::size_t(t) * kUsed);
  }
  return ids;
}
struct Maps { std::vector<std::int32_t> src1, dst, bounds; };
// Host reference, verbatim logic from upstream moe_ids_ops_test.cpp
// (kExperts adapted 512 -> 256).
Maps Reference(const std::vector<std::int32_t>& ids, int n_tokens, int n_used, int si1, int sis1) {
  Maps m;
  const std::size_t rows = std::size_t(n_tokens) * n_used;
  m.src1.assign(rows, 0); m.dst.assign(rows, 0); m.bounds.assign(kExperts + 1, 0);
  std::vector<int> counts(kExperts, 0);
  int negatives = 0;
  for (int t = 0; t < n_tokens; ++t) for (int i = 0; i < n_used; ++i) {
    const std::int32_t e = ids[std::size_t(t) * si1 + i];
    if (e < 0) ++negatives; else if (e < kExperts) ++counts[e];
  }
  int running = negatives;
  for (int e = 0; e < kExperts; ++e) { m.bounds[e] = running; running += counts[e]; }
  m.bounds[kExperts] = running;
  std::vector<int> cursor(m.bounds.begin(), m.bounds.end() - 1);
  for (int t = 0; t < n_tokens; ++t) for (int i = 0; i < n_used; ++i) {
    const std::int32_t e = ids[std::size_t(t) * si1 + i];
    if (e < 0 || e >= kExperts) continue;
    const int pos = cursor[e]++;
    m.src1[pos] = t * sis1 + i % 1;
    m.dst[pos] = t * n_used + i;
  }
  return m;
}
Maps Build(const std::vector<std::int32_t>& ids, int n_tokens, int n_used, int si1, int sis1) {
  const std::size_t rows = std::size_t(n_tokens) * n_used;
  DevBuf di(ids.size() * 4), ds(rows * 4), dd(rows * 4), db((kExperts + 1) * 4);
  Up(di, ids);
  CheckHip(hipMemset(ds.p, 0, rows * 4), "memset");
  CheckHip(hipMemset(dd.p, 0, rows * 4), "memset");
  Require(qwen4exp_mmq_build_ids_maps(static_cast<const std::int32_t*>(di.p),
      static_cast<std::int32_t*>(ds.p), static_cast<std::int32_t*>(dd.p),
      static_cast<std::int32_t*>(db.p), kExperts, n_tokens, n_used, 1, si1, sis1, nullptr) == 0,
      "build_ids_maps failed");
  CheckHip(hipDeviceSynchronize(), "sync ids");
  Maps m; m.src1 = Down<std::int32_t>(ds, rows); m.dst = Down<std::int32_t>(dd, rows);
  m.bounds = Down<std::int32_t>(db, kExperts + 1);
  return m;
}
void LegA() {
  const auto ids = MakeIds(64, 0x1DEA5U);
  const Maps ref = Reference(ids, 64, kUsed, kUsed, 1);
  const Maps got = Build(ids, 64, kUsed, kUsed, 1);
  Require(got.src1 == ref.src1 && got.dst == ref.dst && got.bounds == ref.bounds, "ids pair view differs");
  std::cout << "ids pair view: identical (" << ref.bounds.back() << " routed rows)\n";
  const Maps refd = Reference(ids, 64 * kUsed, 1, 1, 1);
  const Maps gotd = Build(ids, 64 * kUsed, 1, 1, 1);
  Require(gotd.src1 == refd.src1 && gotd.dst == refd.dst && gotd.bounds == refd.bounds, "ids down view differs");
  std::cout << "ids down view: identical (" << refd.bounds.back() << " routed rows)\n";
}
// FP64 reference for one routed case; returns {worst_abs, scale}.
void RefCase(const Experts& w, const std::vector<float>& x, const std::vector<std::int32_t>& ids,
             int tokens, std::size_t m, std::size_t k, std::vector<double>& ref) {
  ref.assign(std::size_t(tokens) * kUsed * m, 0.0);
  for (int t = 0; t < tokens; ++t) for (int s = 0; s < kUsed; ++s) {
    const std::int32_t e = ids[std::size_t(t) * kUsed + s];
    if (e < 0) continue;
    const float* wv = w.values.data() + std::size_t(e) * m * k;
    const float* xv = x.data() + std::size_t(t) * k;
    double* rv = ref.data() + (std::size_t(t) * kUsed + s) * m;
    for (std::size_t r = 0; r < m; ++r) {
      double acc = 0;
      for (std::size_t j = 0; j < k; ++j) acc += double(wv[r * k + j]) * double(xv[j]);
      rv[r] = acc;
    }
  }
}
double Grade(const std::vector<float>& y, const std::vector<double>& ref, const char* what) {
  double worst = 0, scale = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    scale = std::max(scale, std::abs(ref[i]));
    worst = std::max(worst, std::abs(double(y[i]) - ref[i]));
  }
  const double rel = worst / scale;
  std::cout << what << ": worst_abs=" << worst << " scale=" << scale << " rel=" << rel << "\n";
  Require(rel < 1e-2, std::string(what) + " out of tolerance");
  g_checks += (int)ref.size();
  return rel;
}
struct Case { const Experts* w; DevBuf* dw; std::size_t m, k; };
void LegB(const Case& c, int tokens, std::uint32_t seed) {
  std::vector<float> x(std::size_t(tokens) * c.k);
  std::uint32_t st = seed;
  for (float& v : x) v = Uniform(&st, 2.0F);
  const auto ids = MakeIds(tokens, seed ^ 0xBEEFU);
  DevBuf dx(x.size() * 4), di(ids.size() * 4), dy(std::size_t(tokens) * kUsed * c.m * 4);
  Up(dx, x); Up(di, ids);
  CheckHip(hipMemset(dy.p, 0, std::size_t(tokens) * kUsed * c.m * 4), "memset out");
  Require(qwen4exp_mmq_q8_0_moe_raw(c.dw->p, static_cast<const float*>(dx.p),
      static_cast<const std::int32_t*>(di.p), static_cast<float*>(dy.p), (int)c.m, (int)c.k,
      tokens, kExperts, kUsed, nullptr) == 0, "q8_0_moe_raw failed");
  CheckHip(hipDeviceSynchronize(), "sync raw");
  const auto y = Down<float>(dy, std::size_t(tokens) * kUsed * c.m);
  std::vector<double> ref; RefCase(*c.w, x, ids, tokens, c.m, c.k, ref);
  Grade(y, ref, ("moe_raw tokens=" + std::to_string(tokens)).c_str());
}
void LegC(const Case& c, std::uint32_t seed) {
  for (int tokens : {1, 4}) {
    std::vector<float> x(std::size_t(tokens) * c.k);
    std::uint32_t st = seed ^ tokens;
    for (float& v : x) v = Uniform(&st, 2.0F);
    const auto ids = MakeIds(tokens, seed ^ 0xCAFEU);
    DevBuf dx(x.size() * 4), di(ids.size() * 4), dy(std::size_t(tokens) * kUsed * c.m * 4);
    Up(dx, x); Up(di, ids);
    CheckHip(hipMemset(dy.p, 0, std::size_t(tokens) * kUsed * c.m * 4), "memset out");
    Require(qwen4exp_mmq_moe_vec(kQ8_0, c.dw->p, static_cast<const float*>(dx.p),
        static_cast<const std::int32_t*>(di.p), static_cast<float*>(dy.p), (int)c.m, (int)c.k,
        tokens, kExperts, kUsed, nullptr) == 0, "moe_vec failed");
    CheckHip(hipDeviceSynchronize(), "sync vec");
    const auto y = Down<float>(dy, std::size_t(tokens) * kUsed * c.m);
    std::vector<double> ref; RefCase(*c.w, x, ids, tokens, c.m, c.k, ref);
    Grade(y, ref, ("moe_vec tokens=" + std::to_string(tokens)).c_str());
    if (tokens == 4) {
      double worst = 0; std::size_t exact = 0;
      for (int t = 0; t < 4; ++t) {
        DevBuf dx1(c.k * 4), di1(kUsed * 4), dy1(std::size_t(kUsed) * c.m * 4);
        std::vector<float> x1(x.begin() + std::size_t(t) * c.k, x.begin() + std::size_t(t + 1) * c.k);
        std::vector<std::int32_t> id1(ids.begin() + t * kUsed, ids.begin() + (t + 1) * kUsed);
        Up(dx1, x1); Up(di1, id1);
        Require(qwen4exp_mmq_moe_vec(kQ8_0, c.dw->p, static_cast<const float*>(dx1.p),
            static_cast<const std::int32_t*>(di1.p), static_cast<float*>(dy1.p), (int)c.m, (int)c.k,
            1, kExperts, kUsed, nullptr) == 0, "moe_vec single failed");
        CheckHip(hipDeviceSynchronize(), "sync vec1");
        const auto y1 = Down<float>(dy1, std::size_t(kUsed) * c.m);
        for (std::size_t i = 0; i < y1.size(); ++i) {
          const double d = std::abs(double(y[std::size_t(t) * kUsed * c.m + i]) - double(y1[i]));
          worst = std::max(worst, d); if (d == 0) ++exact;
        }
      }
      double scale = 0; for (double v : ref) scale = std::max(scale, std::abs(v));
      std::cout << "moe_vec batch-vs-single: worst=" << worst << " rel=" << worst / scale
                << " byte-exact " << exact << "/" << ref.size() << "\n";
      Require(worst / scale < 1e-2, "moe_vec batch consistency out of tolerance");
    }
  }
}
template <typename F> double Bench(F&& f, int reps) {
  f(); CheckHip(hipDeviceSynchronize(), "bench warm");
  std::vector<double> ts;
  for (int i = 0; i < reps; ++i) {
    const auto a = std::chrono::steady_clock::now();
    f(); CheckHip(hipDeviceSynchronize(), "bench sync");
    ts.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count());
  }
  std::sort(ts.begin(), ts.end());
  return ts[ts.size() / 2];
}
void LegD(const Case& gate, const Case& down) {
  const int tokens = 32;
  std::vector<float> x(std::size_t(tokens) * gate.k, 0.25F);
  const auto ids = MakeIds(tokens, 7);
  DevBuf dx(x.size() * 4), di(ids.size() * 4), dy(std::size_t(tokens) * kUsed * gate.m * 4);
  Up(dx, x); Up(di, ids);
  const double raw = Bench([&] { (void)qwen4exp_mmq_q8_0_moe_raw(gate.dw->p, static_cast<const float*>(dx.p), static_cast<const std::int32_t*>(di.p), static_cast<float*>(dy.p), (int)gate.m, (int)gate.k, tokens, kExperts, kUsed, nullptr); }, 20);
  std::cout << "bench moe_raw gate/up 512x2048 tokens=32: " << raw << " us\n";
  DevBuf dx1(gate.k * 4), di1(kUsed * 4), dy1(std::size_t(kUsed) * gate.m * 4);
  std::vector<float> x1(gate.k, 0.25F); std::vector<std::int32_t> id1(ids.begin(), ids.begin() + kUsed);
  Up(dx1, x1); Up(di1, id1);
  const double vec = Bench([&] { (void)qwen4exp_mmq_moe_vec(kQ8_0, gate.dw->p, static_cast<const float*>(dx1.p), static_cast<const std::int32_t*>(di1.p), static_cast<float*>(dy1.p), (int)gate.m, (int)gate.k, 1, kExperts, kUsed, nullptr); }, 50);
  std::cout << "bench moe_vec gate/up 512x2048 tokens=1: " << vec << " us\n";
  DevBuf dxd(std::size_t(tokens) * down.k * 4), dyd(std::size_t(tokens) * kUsed * down.m * 4);
  std::vector<float> xd(std::size_t(tokens) * down.k, 0.25F); Up(dxd, xd);
  const double rawd = Bench([&] { (void)qwen4exp_mmq_q8_0_moe_raw(down.dw->p, static_cast<const float*>(dxd.p), static_cast<const std::int32_t*>(di.p), static_cast<float*>(dyd.p), (int)down.m, (int)down.k, tokens, kExperts, kUsed, nullptr); }, 20);
  std::cout << "bench moe_raw down 2048x512 tokens=32: " << rawd << " us\n";
  DevBuf dxd1(down.k * 4), dyd1(std::size_t(kUsed) * down.m * 4);
  std::vector<float> xd1(down.k, 0.25F); Up(dxd1, xd1);
  const double vecd = Bench([&] { (void)qwen4exp_mmq_moe_vec(kQ8_0, down.dw->p, static_cast<const float*>(dxd1.p), static_cast<const std::int32_t*>(di1.p), static_cast<float*>(dyd1.p), (int)down.m, (int)down.k, 1, kExperts, kUsed, nullptr); }, 50);
  std::cout << "bench moe_vec down 2048x512 tokens=1: " << vecd << " us\n";
}
}  // namespace
int main() {
  try {
    Require(qwen4exp_mmq_init(0) == 0, "mmq init failed");
    LegA();
    const Experts wg = MakeQ8_0(kExperts, 512, 2048, 0x600D1U);
    DevBuf dwg(wg.packed.size()); Up(dwg, wg.packed);
    const Experts wd = MakeQ8_0(kExperts, 2048, 512, 0x600D2U);
    DevBuf dwd(wd.packed.size()); Up(dwd, wd.packed);
    Case gate{&wg, &dwg, 512, 2048}, down{&wd, &dwd, 2048, 512};
    std::cout << "-- gate/up 512x2048 --\n";
    LegB(gate, 8, 0xA11CEU); LegB(gate, 32, 0xA11CFU); LegC(gate, 0xB0BU);
    std::cout << "-- down 2048x512 --\n";
    LegB(down, 8, 0xD0011U); LegB(down, 32, 0xD0012U); LegC(down, 0xD0CEU);
    LegD(gate, down);
    std::cout << "PASS checks=" << g_checks << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cout << "FAIL: " << e.what() << " checks=" << g_checks << "\n";
    return 1;
  }
}
