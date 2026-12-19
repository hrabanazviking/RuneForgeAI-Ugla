// MC4-W16: budget-knob parsing/validation + C->R->T->S derivation.
//
// STATUS: CONTRACT TEST -- NOT registered in CMake yet. Two dependencies
// were still in flight when this file was written (verified on disk
// 2026-12-19 ~00:05 EST):
//   * MC4-W11 (knob + cap refresh) had produced no code: its worktree
//     ~/src/gufo-mc4-w11-knob was clean at f8f66f7a and no yrsa/mc4-*
//     branch existed on fork (git ls-remote). The parser cases below are
//     written against the contract API proposed here, which mirrors the
//     house parser ParseRamCacheOption (src/ext/text.hpp) exactly in
//     shape: std::optional<Options> ParseXOption(std::string_view,
//     std::string* error), errors naming the flag and the bad value.
//   * The derivation functions BudgetTargetBytes / BudgetHardStopBytes
//     DO exist as named in MC4-W12's worktree header
//     (~/src/gufo-mc4-w12-governor/src/mem/pressure_governor.hpp,
//     uncommitted at writing) -- those cases compile the moment W12's
//     files land on a branch this test can build against.
// Register this file (target mem_governor_budget_knob_test, labels
// cpu;mem) once W11's parser lands with this signature, or adjust the
// include/signature here to W11's landed names in one edit.
//
// CONTRACT API (proposed to W11, from W6-config recon + MC6 contract s5):
//   namespace gufo::ext {
//   struct MemoryBudgetOptions {
//     bool set{false};            // false = knob unset
//     std::size_t cap_bytes{0};   // the configured cap C, resolved
//   };
//   // gtt_total_bytes: GTT total for percent resolution; 0 = unknown,
//   // in which case a percent value is an error (never a silent guess).
//   std::optional<MemoryBudgetOptions> ParseMemoryBudgetOption(
//       std::string_view text, std::size_t gtt_total_bytes,
//       std::string* error);
//   }
// Semantics pinned by the cases below:
//   * bytes form: bare non-negative integer = C in bytes;
//   * percent form: "<n>%" with 1 <= n <= 100, resolved ONCE against
//     the GTT total, truncating like the house from_chars parsers;
//   * unset (flag absent) is NOT a parse case: MemoryBudgetOptions{}
//     has set == false, and the governor installs no cap -- today's
//     behaviour preserved bit-for-bit;
//   * an explicitly supplied zero, any negative, a percent over 100,
//     and any malformed value are REJECTED with an error naming
//     --memory-budget-bytes and the offending value (house style,
//     cf. ParseRamCacheOption's message).
//
// DERIVATION, BYTE-EXACT (Vince, binding): R = max(0.12*C, 6 GiB),
// T = C - R, S = C - 0.04*C. The expected constants below are the values
// the landed implementation's arithmetic produces: 0.12 and 0.04 are
// inexact doubles and the house cast truncates the product, so e.g.
// T(80 GiB) is 75591424410, ONE BYTE MORE than (size_t)(70.4 * 2^30)
// = 75591424409. (W12's own governor_test.cpp asserts the 70.4-product
// form; that assert and the implementation disagree by one byte --
// flagged in the W16 record for W12/coordinator arbitration. These
// cases assert the implementation's arithmetic, documented here.)

#include <cassert>
#include <cstddef>
#include <cstdio>
#include <string>

#include "src/ext/text.hpp"        // contract: ParseMemoryBudgetOption (W11)
#include "src/mem/pressure_governor.hpp"  // BudgetTargetBytes/HardStop (W12)
#include "src/mem/pressure_contract.hpp"    // MemoryGovernorConfig (W8 design)

namespace {
constexpr std::size_t kGiB = std::size_t{1} << 30;
int failures = 0;
void Expect(bool ok, const char* what) {
  if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++failures; }
}
using gufo::ext::MemoryBudgetOptions;
using gufo::ext::ParseMemoryBudgetOption;
using gufo::mem::BudgetHardStopBytes;
using gufo::mem::BudgetTargetBytes;
using gufo::mem::MemoryGovernorConfig;

void BytesForm() {
  std::string err;
  auto v = ParseMemoryBudgetOption("85899345920", 80 * kGiB, &err);
  Expect(v && v->set && v->cap_bytes == 80 * kGiB, "bytes form parses to C");
  auto one = ParseMemoryBudgetOption("1", 80 * kGiB, &err);
  Expect(one && one->cap_bytes == 1, "smallest byte value parses");
}

void PercentForm() {
  std::string err;
  auto v = ParseMemoryBudgetOption("80%", 80 * kGiB, &err);
  Expect(v && v->cap_bytes == 64 * kGiB, "80% of 80 GiB GTT = 64 GiB exactly");
  auto full = ParseMemoryBudgetOption("100%", 80 * kGiB, &err);
  Expect(full && full->cap_bytes == 80 * kGiB, "100% = whole GTT total");
  auto tiny = ParseMemoryBudgetOption("1%", 16 * kGiB, &err);
  Expect(tiny && tiny->cap_bytes == 171798691, "1% of 16 GiB truncates to 171798691");
  auto p95 = ParseMemoryBudgetOption("95%", 80 * kGiB, &err);
  Expect(p95 && p95->cap_bytes == 81604378624, "95% of 80 GiB byte-exact");
}

void UnsetPreservesToday() {
  MemoryBudgetOptions unset;
  Expect(!unset.set && unset.cap_bytes == 0, "default options = knob unset");
  // Governor-side consequence (tested for real in
  // governor_cap_refresh_test.cpp): no cap is issued for an unset knob,
  // so StateLedger stays at cap 0 = uncapped = pre-governor behaviour.
}

void Rejected() {
  const char* bad[] = {"0", "0%", "-1", "-5%", "101%", "1000%", "100.5%",
                       "", "abc", "12x", "80%%", "%", " 80", "80 ", "+80"};
  for (const char* text : bad) {
    std::string err;
    auto v = ParseMemoryBudgetOption(text, 80 * kGiB, &err);
    Expect(!v.has_value(), text);
    Expect(err.find("--memory-budget-bytes") != std::string::npos,
           "error names the flag");
    if (text[0] != '\0')
      Expect(err.find(text) != std::string::npos, "error quotes the bad value");
  }
  std::string err;
  auto nogtt = ParseMemoryBudgetOption("80%", 0, &err);
  Expect(!nogtt.has_value(), "percent with unknown GTT total is rejected, not guessed");
}

void DerivationByteExact() {
  // C = 80 GiB (the current machine limit): R = 10307921510 (0.12*C
  // truncated), T = 75591424410, S = 82463372084.
  Expect(BudgetTargetBytes(80 * kGiB) == 75591424410ULL, "T(80 GiB) byte-exact");
  Expect(BudgetHardStopBytes(80 * kGiB) == 82463372084ULL, "S(80 GiB) byte-exact");
  // C = 16 GiB (small): 0.12*C = 1.92 GiB < 6 GiB floor, so R = 6 GiB
  // exactly and T = 10 GiB exactly; S = C - 687194767.
  Expect(BudgetTargetBytes(16 * kGiB) == 10 * kGiB, "T(16 GiB): reserve floor binds");
  Expect(BudgetHardStopBytes(16 * kGiB) == 16492674417ULL, "S(16 GiB) byte-exact");
  // C = 1 TiB (huge): R = 131941395333, T = 967570232443,
  // S = 1055531162665.
  Expect(BudgetTargetBytes(std::size_t{1} << 40) == 967570232443ULL, "T(1 TiB) byte-exact");
  Expect(BudgetHardStopBytes(std::size_t{1} << 40) == 1055531162665ULL, "S(1 TiB) byte-exact");
  // Crossover: the 6 GiB floor stops binding at C = 50 GiB
  // (0.12 * 50 GiB = 6 GiB exactly); at 100 GiB the fraction binds.
  Expect(BudgetTargetBytes(50 * kGiB) == 44 * kGiB, "T(50 GiB): floor/fraction crossover");
  Expect(BudgetTargetBytes(100 * kGiB) == 94489280512ULL, "T(100 GiB) byte-exact");
  // Degenerate: a cap at or below the reserve floor leaves T = 0
  // (saturating, per the landed implementation's guard).
  Expect(BudgetTargetBytes(4 * kGiB) == 0, "T(4 GiB) saturates to 0");
}

// W8 joint design s7: ALL governor numbers live in ONE struct,
// MemoryGovernorConfig (src/mem/pressure_contract.hpp); the knob feeds
// it. Defaults pinned here so a drifted default fails loudly.
void ConfigDefaults() {
  MemoryGovernorConfig c;
  Expect(c.refresh_interval_ms == 250, "refresh default 250 ms");
  Expect(c.hysteresis_dwell_ms == 3000, "dwell default 3000 ms");
  Expect(c.max_state_wait_ms == 30000, "max_state_wait default 30000 ms");
  Expect(c.snapshot_stale_ms == 1000, "stale default 1000 ms");
  Expect(c.snapshot_stale_ms > c.refresh_interval_ms, "stale > refresh (W8 validation)");
  Expect(c.reserve_fraction == 0.12, "reserve fraction 0.12");
  Expect(c.reserve_floor_bytes == 6 * kGiB, "reserve floor 6 GiB");
  Expect(c.hard_stop_headroom_fraction == 0.04, "hard stop fraction 0.04");
  Expect(c.watch_exit_frac < c.watch_enter_frac, "watch exit < enter");
  Expect(c.shed1_exit_frac < c.shed1_enter_frac, "shed1 exit < enter");
  Expect(c.shed2_exit_frac < c.shed2_enter_frac, "shed2 exit < enter");
  Expect(c.thrash_rate_per_s == 50 && c.thrash_sustain_ms == 5000, "thrash defaults");
  Expect(c.evict_fault_count == 3 && c.evict_fault_window_ms == 10000, "evict defaults");
  Expect(c.shed_quantum_bytes == kGiB && c.shed_reevaluate_ms == 5000, "shed defaults");
  Expect(c.min_trim_tokens == 256, "min trim tokens 256");
  Expect(c.pass_width_floor == 128 && c.micro_batch_floor == 1, "actuator floors");
}
}  // namespace

int main() {
  BytesForm();
  PercentForm();
  UnsetPreservesToday();
  Rejected();
  DerivationByteExact();
  ConfigDefaults();
  if (failures != 0) { std::fprintf(stderr, "%d expectation(s) failed\n", failures); return 1; }
  std::printf("governor_budget_knob_test: all expectations passed\n");
  return 0;
}
