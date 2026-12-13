// Divya R6 gate -- attention-aware KV retention pilot (SnapKV/H2O
// class), explicitly not KV quantisation. Deterministic CPU gate in
// the R1-R5 pattern: a synthetic attention-score fixture whose
// construction is stated below, graded against a full-KV oracle.
//
// Attribution (Divya study 08-ugla-applicability.md S4, R6 line):
// > This slice's attention-aware KV retention pilot tests the compression-fidelity axis of Divya Chukkapalli's (@divya0795) *Distributed Shared KV-Cache for LLM Workflows* companion (Distributed-Shared-KV-Cache-for-LLM-Workflows-Companion), whose evidence matrix classifies the selection-based compression systems evaluated here.
// Inventors: SnapKV (Li et al. 2024), H2O (Zhang et al. 2023),
// PyramidKV (Cai et al. 2024, named, not piloted), StreamingLLM
// (Xiao et al. 2023, sink + recent mandatory set).
//
// FIXTURE CONSTRUCTION (stated and sourced in shape): N = 4096
// positions, value_dim = 32. Each position has a TRUE importance
// mass m_i, built to the heavy-hitter shape the surveyed systems
// document (a few positions carry most attention; importance is
// clustered; the first positions act as attention sinks):
//   - background positions: m = 0.25
//   - 42 clusters at splitmix64-chosen centres (spacing >= 8):
//     centre m = 60, +/-1 m = 30, +/-2 m = 8
//   - sinks (positions 0..3): m = 200
// The selector never sees m. It sees OBSERVED scores
// s_i = m_i * (0.7 + 0.6 * u_i), u_i ~ Uniform[0,1) from the same
// deterministic splitmix64 stream (seed 0xD16A2026) -- multiplicative
// observation noise of +/-30%, the pilot's stand-in for an
// observation window that estimates importance imperfectly.
// Value vectors v_i are deterministic pseudo-random in [-1,1)^32
// from the same stream. The ORACLE grades with the true weights
// w_i = m_i / sum(m): full-KV output sum_i w_i v_i vs the retained
// set's renormalised output (GradeKvRetention).
//
// GRADING METRIC (stated, per the study S2.2 proof rule -- a
// fidelity ladder, oracle-graded, quality loss in numbers): per
// budget, retained oracle mass and relative output error
// ||retained - oracle||_2 / ||oracle||_2. ADOPT CRITERION,
// registered here before the run: a budget is an adopt-candidate
// only if retained_mass >= 0.95 AND relative_output_error <= 0.05
// under BOTH attention-aware strategies; anything else is REJECT
// for production adoption, and the pilot banks the numbers either
// way (a publishable negative, as the KV q8_0 rejection modelled).
// Capacity/speed figures use the header's sourced constants
// (MEMORY_BASELINE.md per-token KV costs; CENSUS_F16_DECODE.md
// depth-2048 attention shares) and are models, not measurements.

#include "src/cache/kv_retention_selection.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int g_failures = 0;
void Check(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what);
    ++g_failures;
  }
}
bool Near(double a, double b, double eps) { return std::fabs(a - b) <= eps; }

struct SplitMix64 {
  std::uint64_t state;
  std::uint64_t Next() {
    state += 0x9E3779B97F4A7C15ull;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  double Uniform01() {
    return static_cast<double>(Next() >> 11) * (1.0 / 9007199254740992.0);
  }
};

constexpr std::size_t kN = 4096;
constexpr std::size_t kDim = 32;

struct Fixture {
  std::vector<double> scores;   // observed, noisy
  std::vector<double> weights;  // true oracle weights, sum = 1
  std::vector<double> values;   // kN x kDim
};

Fixture BuildFixture() {
  Fixture f;
  std::vector<double> m(kN, 0.25);
  for (std::size_t i = 0; i < 4; ++i) m[i] = 200.0;
  SplitMix64 rng{0xD16A2026ull};
  std::vector<std::size_t> centres;
  while (centres.size() < 42) {
    const std::size_t c = 128 + static_cast<std::size_t>(rng.Uniform01() * (kN - 256));
    bool ok = true;
    for (std::size_t o : centres) {
      const std::size_t d = (c > o) ? c - o : o - c;
      if (d < 8) ok = false;
    }
    if (ok) centres.push_back(c);
  }
  for (std::size_t c : centres) {
    m[c] = 60.0;
    m[c - 1] = 30.0;
    m[c + 1] = 30.0;
    m[c - 2] = 8.0;
    m[c + 2] = 8.0;
  }
  double total = 0.0;
  for (double v : m) total += v;
  f.weights.resize(kN);
  for (std::size_t i = 0; i < kN; ++i) f.weights[i] = m[i] / total;
  f.scores.resize(kN);
  for (std::size_t i = 0; i < kN; ++i)
    f.scores[i] = m[i] * (0.7 + 0.6 * rng.Uniform01());
  f.values.resize(kN * kDim);
  for (double& v : f.values) v = rng.Uniform01() * 2.0 - 1.0;
  return f;
}

using gufo::cache::KvRetentionConfig;
using gufo::cache::KvRetentionStrategy;

struct LadderRow {
  std::size_t budget;
  double snap_mass, snap_err, h2o_mass, h2o_err;
  double stride_mass, stride_err, recent_mass, recent_err;
};

}  // namespace

int main() {
  using namespace gufo::cache;
  const Fixture f = BuildFixture();

  // Full budget is exact for every strategy.
  for (auto strategy : {KvRetentionStrategy::kSnapKvPooled,
                        KvRetentionStrategy::kH2oCumulative,
                        KvRetentionStrategy::kUniformStride,
                        KvRetentionStrategy::kRecentOnly}) {
    KvRetentionConfig cfg;
    cfg.budget = kN;
    const auto sel = SelectKvRetention(f.scores, cfg, strategy);
    Check(sel.retained.size() == kN, "full budget retains all positions");
    const auto grade = GradeKvRetention(f.weights, f.values, kDim, sel.retained);
    Check(Near(grade.retained_mass, 1.0, 1e-12), "full budget mass = 1");
    Check(Near(grade.relative_output_error, 0.0, 1e-12), "full budget error = 0");
  }

  // Determinism.
  {
    KvRetentionConfig cfg;
    cfg.budget = 512;
    const auto a = SelectKvRetention(f.scores, cfg, KvRetentionStrategy::kSnapKvPooled);
    const auto b = SelectKvRetention(f.scores, cfg, KvRetentionStrategy::kSnapKvPooled);
    Check(a.retained == b.retained, "selection is deterministic");
  }

  // Capacity / speed model hand-checks (sourced constants).
  Check(Near(KvBytesForRetained(32768, kZenKvBytesPerToken),
             4.50 * 1024.0 * 1024.0 * 1024.0, 1.0),
        "Zen full-KV at 32768 = 4.50 GiB (MEMORY_BASELINE)");
  Check(Near(KvBytesForRetained(32768, kSmolLm2KvBytesPerToken),
             12.0 * 1024.0 * 1024.0 * 1024.0, 1.0),
        "SmolLM2 full-KV at 32768 = 12.0 GiB (MEMORY_BASELINE)");
  Check(Near(ModelledDecodeSpeedup(1.0, kQwen3DecodeAttentionShareD2048), 1.0, 1e-12),
        "speedup at full retention = 1");
  Check(Near(ModelledDecodeSpeedup(0.25, kQwen3DecodeAttentionShareD2048),
             1.0 / (0.418 + 0.582 * 0.25), 1e-9),
        "speedup model matches hand derivation at 25%");

  // The ladder.
  const std::size_t budgets[3] = {2048, 1024, 512};
  std::vector<LadderRow> ladder;
  for (std::size_t budget : budgets) {
    KvRetentionConfig cfg;
    cfg.budget = budget;
    auto grade_of = [&](KvRetentionStrategy s, double& mass, double& err) {
      const auto sel = SelectKvRetention(f.scores, cfg, s);
      Check(sel.retained.size() == budget, "selection size = budget");
      // Sinks and the recent window are mandatory at these budgets.
      bool mandatory_ok = true;
      std::vector<char> in(kN, 0);
      for (std::size_t idx : sel.retained) in[idx] = 1;
      for (std::size_t i = 0; i < cfg.sink_tokens; ++i) mandatory_ok &= in[i] != 0;
      for (std::size_t i = kN - cfg.recent_tokens; i < kN; ++i) mandatory_ok &= in[i] != 0;
      Check(mandatory_ok, "sink + recent positions always retained");
      const auto g = GradeKvRetention(f.weights, f.values, kDim, sel.retained);
      mass = g.retained_mass;
      err = g.relative_output_error;
    };
    LadderRow row;
    row.budget = budget;
    grade_of(KvRetentionStrategy::kSnapKvPooled, row.snap_mass, row.snap_err);
    grade_of(KvRetentionStrategy::kH2oCumulative, row.h2o_mass, row.h2o_err);
    grade_of(KvRetentionStrategy::kUniformStride, row.stride_mass, row.stride_err);
    grade_of(KvRetentionStrategy::kRecentOnly, row.recent_mass, row.recent_err);
    ladder.push_back(row);
    // Attention-aware selection must dominate both controls on mass
    // and on output error at every budget: that is the pilot's
    // mechanism claim, and the fixture is built so it is testable.
    Check(row.snap_mass > row.stride_mass && row.snap_mass > row.recent_mass,
          "SnapKV mass dominates controls");
    Check(row.h2o_mass > row.stride_mass && row.h2o_mass > row.recent_mass,
          "H2O mass dominates controls");
    Check(row.snap_err < row.stride_err && row.snap_err < row.recent_err,
          "SnapKV error below controls");
    Check(row.h2o_err < row.stride_err && row.h2o_err < row.recent_err,
          "H2O error below controls");
  }
  // Ladder monotonicity for the attention-aware strategies.
  for (std::size_t i = 1; i < ladder.size(); ++i) {
    Check(ladder[i].snap_mass < ladder[i - 1].snap_mass, "SnapKV mass falls as budget shrinks");
    Check(ladder[i].h2o_mass < ladder[i - 1].h2o_mass, "H2O mass falls as budget shrinks");
    Check(ladder[i].snap_err >= ladder[i - 1].snap_err, "SnapKV error grows as budget shrinks");
    Check(ladder[i].h2o_err >= ladder[i - 1].h2o_err, "H2O error grows as budget shrinks");
  }

  std::printf("\nR6 FIDELITY LADDER (N=4096, oracle-graded; capacity at 32768 ctx)\n");
  std::printf("budget  strategy      mass     rel_err   ZenKV     SmolKV    speedup(lla/qwen3)\n");
  for (const LadderRow& row : ladder) {
    const double frac = static_cast<double>(row.budget) / static_cast<double>(kN);
    const double zen_gib = KvBytesForRetained(
        static_cast<std::size_t>(32768.0 * frac), kZenKvBytesPerToken) / 1073741824.0;
    const double smol_gib = KvBytesForRetained(
        static_cast<std::size_t>(32768.0 * frac), kSmolLm2KvBytesPerToken) / 1073741824.0;
    const double sp_llama = ModelledDecodeSpeedup(frac, kLlamaDecodeAttentionShareD2048);
    const double sp_qwen = ModelledDecodeSpeedup(frac, kQwen3DecodeAttentionShareD2048);
    auto print_row = [&](const char* name, double mass, double err) {
      std::printf("%-6zu  %-12s  %.4f   %.4f    %.3f GiB  %.3f GiB  %.3fx / %.3fx\n",
                  row.budget, name, mass, err, zen_gib, smol_gib, sp_llama, sp_qwen);
    };
    print_row("SnapKV", row.snap_mass, row.snap_err);
    print_row("H2O", row.h2o_mass, row.h2o_err);
    print_row("stride-ctl", row.stride_mass, row.stride_err);
    print_row("recent-ctl", row.recent_mass, row.recent_err);
    const bool adopt = row.snap_mass >= 0.95 && row.snap_err <= 0.05 &&
                       row.h2o_mass >= 0.95 && row.h2o_err <= 0.05;
    std::printf("%-6zu  VERDICT: %s (criterion: mass>=0.95 and rel_err<=0.05 under both attention-aware strategies)\n",
                row.budget, adopt ? "ADOPT-CANDIDATE" : "REJECT");
  }

  if (g_failures == 0) std::printf("\nALL CHECKS PASSED\n");
  return g_failures == 0 ? 0 : 1;
}
