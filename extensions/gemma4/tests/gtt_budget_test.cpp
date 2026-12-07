#include "gtt_budget.hpp"

#include <cstdlib>
#include <string>

#include "tests/check.hpp"

namespace g4 = gufo::models::gemma4;
using gemma4_test::Require;

int main() {
  return gemma4_test::Run([] {
  // Fits: used + required + reserve == budget exactly is admitted.
  const g4::GttBudget budget{100, 10, false};
  const g4::GttRequirement fits{50, 30, 9};
  // 10 + 89 + 1 GiB reserve > 100, so shrink the reserve math by using a
  // budget that leaves room: budget 2 GiB, used 0, required 89 B.
  const g4::GttBudget room{(std::uint64_t{2} << 30), 0, false};
  Require(g4::GttAdmissionError("m.gguf", fits, room).empty(),
          "in-budget load must be admitted");
  // Over budget: the error names the model and every sized term.
  const std::string err = g4::GttAdmissionError("m.gguf", fits, budget);
  Require(!err.empty(), "over-budget load must fail admission");
  Require(err.find("GTT budget exceeded") != std::string::npos,
          "error names the GTT budget");
  Require(err.find("m.gguf") != std::string::npos, "error names the model");
  Require(err.find("89 B") != std::string::npos, "error sizes the total");
  Require(err.find("50 B") != std::string::npos, "error sizes the weights");
  Require(err.find("30 B") != std::string::npos, "error sizes the KV");
  Require(err.find("100 B") != std::string::npos, "error sizes the budget");
  // Env override: unset -> nullopt; valid bytes -> value; junk -> nullopt.
  unsetenv(g4::kGttBudgetEnv);
  Require(!g4::GttBudgetOverride().has_value(), "unset override is nullopt");
  setenv(g4::kGttBudgetEnv, "107374182400", 1);
  const auto parsed = g4::GttBudgetOverride();
  Require(parsed && *parsed == 107374182400ULL, "override parses bytes");
  setenv(g4::kGttBudgetEnv, "12x", 1);
  Require(!g4::GttBudgetOverride().has_value(), "junk override is nullopt");
  unsetenv(g4::kGttBudgetEnv);
  // On this machine class the sysfs budget must read back (gfx1151 Z13:
  // 100 GiB). Elsewhere (no DRM GTT node) ReadGttBudget may be nullopt
  // and admission is skipped by design; either outcome is acceptable
  // here, but a returned budget must be positive.
  if (const auto live = g4::ReadGttBudget()) {
    Require(live->budget_bytes > 0, "live budget is positive");
  }
  });
}
