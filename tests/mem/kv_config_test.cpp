// KV-01 config-surface battery (W19 section 2 / W12: config-validation
// unit cases). Policy clauses under test:
//   (1) The shipped defaults of the ONE MemoryGovernorConfig load and
//       validate at C = 80 GiB.
//   (2) Derived budget arithmetic is byte-exact against the Gate 0
//       frozen values: integer floor(C*pct/100); at C = 85899345920 B,
//       R = 10307921510 B, T = 75591424410 B, S = 82463372084 B.
//   (3) Every validation relation, violated in turn, fails naming the
//       field (FitSessions voice; NO clamping, NO silent fallback).
//   (4) GUFO_MEMORY_* env twins apply (CLI > env > default is serve's
//       wiring; here: env fills the config), and a malformed env value
//       fails naming the VARIABLE.
// Fixture: plain struct manipulation + setenv; deterministic, no clock.
// Pass criterion: every Check below passes; exit code 0.
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>

#include "src/cli/memory_env.hpp"
#include "src/mem/memory_governor_config.hpp"

namespace {
int failures = 0;
void Check(bool ok, const std::string& name) {
  std::cout << (ok ? "PASS " : "FAIL ") << name << "\n";
  if (!ok) ++failures;
}
bool FailsNaming(const gufo::mem::MemoryGovernorConfig& cfg,
                 std::uint64_t c, const std::string& needle) {
  std::string err;
  return !gufo::mem::ValidateMemoryGovernorConfig(cfg, c, &err) &&
         err.find(needle) != std::string::npos;
}
constexpr std::uint64_t kC80 = 85899345920ULL;  // 80 GiB
}  // namespace

int main() {
  using gufo::mem::MemoryGovernorConfig;
  using gufo::mem::DeriveMemoryBudget;
  using gufo::mem::ValidateMemoryGovernorConfig;

  // (2) byte-exact derivation at C = 80 GiB (frozen Gate 0 values).
  {
    MemoryGovernorConfig cfg;
    const auto b = DeriveMemoryBudget(kC80, cfg);
    Check(b.r_bytes == 10307921510ULL, "R at 80 GiB byte-exact");
    Check(b.t_bytes == 75591424410ULL, "T(80 GiB)=75591424410 frozen");
    Check(b.s_bytes == 82463372084ULL, "S(80 GiB)=82463372084 frozen");
    // Reserve-floor branch: small C where 0.12*C < 6 GiB takes the floor.
    const auto small = DeriveMemoryBudget(40ULL << 30, cfg);
    Check(small.r_bytes == 6442450944ULL, "reserve floor branch at 40 GiB");
    Check(small.t_bytes == (40ULL << 30) - 6442450944ULL, "T at 40 GiB");
  }
  // (1) shipped defaults validate.
  {
    MemoryGovernorConfig cfg;
    std::string err;
    Check(ValidateMemoryGovernorConfig(cfg, kC80, &err),
          "shipped defaults load at C=80 GiB: " + err);
    Check(ValidateMemoryGovernorConfig(cfg, 0, &err),
          "shipped defaults load with knob unset");
    Check(cfg.dtype_q8_fraction == 0.80 && cfg.dtype_q4_fraction == 0.88,
          "dtype fraction defaults 0.80/0.88");
    Check(cfg.shed_quantum_bytes == 1073741824ULL &&
              cfg.shed_reevaluate_ms == 5000,
          "shed defaults 1 GiB / 5000 ms");
    Check(cfg.trim_overage_num == 1 && cfg.trim_overage_den == 3 &&
              cfg.min_trim_tokens == 256,
          "trim defaults exact 1/3, min 256 tokens");
  }
  // (3) each relation violated in turn fails naming the field.
  {
    MemoryGovernorConfig c;
    c.watch_exit_frac = 0.90;
    Check(FailsNaming(c, kC80, "watch_exit_fraction"), "exit>=enter fails");
    c = MemoryGovernorConfig{}; c.dtype_q8_fraction = 0.90;
    Check(FailsNaming(c, kC80, "dtype_q8_fraction"), "q8>=q4 fails");
    c = MemoryGovernorConfig{}; c.dtype_q4_fraction = 0.93;
    Check(FailsNaming(c, kC80, "dtype_q4_fraction"), "q4>=shed1 enter fails");
    c = MemoryGovernorConfig{}; c.shed_quantum_bytes = 1073741824ULL + 1024;
    Check(FailsNaming(c, kC80, "shed_quantum_bytes"), "non-page-multiple quantum fails");
    c = MemoryGovernorConfig{}; c.shed_quantum_bytes = (20ULL << 30);
    Check(FailsNaming(c, kC80, "shed_quantum_bytes"), "quantum > T/4 fails");
    c = MemoryGovernorConfig{}; c.shed_quantum_bytes = 0;
    Check(FailsNaming(c, kC80, "shed_quantum_bytes"), "quantum 0 fails");
    c = MemoryGovernorConfig{}; c.trim_overage_num = 2; c.trim_overage_den = 1;
    Check(FailsNaming(c, kC80, "trim"), "trim fraction > 1 fails");
    c = MemoryGovernorConfig{}; c.min_trim_tokens = 0;
    Check(FailsNaming(c, kC80, "min_trim_tokens"), "min trim 0 fails");
    c = MemoryGovernorConfig{}; c.snapshot_stale_ms = 250;
    Check(FailsNaming(c, kC80, "snapshot_stale_ms"), "stale<=refresh fails");
    c = MemoryGovernorConfig{}; c.reserve_floor_bytes = kC80;
    Check(FailsNaming(c, kC80, "reserve_floor_bytes"), "floor >= C fails");
  }
  // (4) env twins: valid values apply; malformed fails naming the variable.
  {
    setenv("GUFO_MEMORY_KV_SHED_STEP_BYTES", "2147483648", 1);
    setenv("GUFO_MEMORY_KV_UNSUPPORTED_ACTION", "queue", 1);
    setenv("GUFO_MEMORY_TRIM_OVERAGE_FRACTION", "1/3", 1);
    MemoryGovernorConfig cfg;
    std::string err;
    Check(gufo::cli::ApplyMemoryEnv(&cfg, &err), "env twins apply: " + err);
    Check(cfg.shed_quantum_bytes == 2147483648ULL, "env shed step applied");
    Check(cfg.kv_unsupported_action == gufo::mem::KvUnsupportedAction::kQueue,
          "env unsupported=queue applied");
    unsetenv("GUFO_MEMORY_KV_SHED_STEP_BYTES");
    unsetenv("GUFO_MEMORY_KV_UNSUPPORTED_ACTION");
    unsetenv("GUFO_MEMORY_TRIM_OVERAGE_FRACTION");
    setenv("GUFO_MEMORY_KV_SHED_STEP_BYTES", "lots", 1);
    MemoryGovernorConfig bad;
    err.clear();
    Check(!gufo::cli::ApplyMemoryEnv(&bad, &err) &&
              err.find("GUFO_MEMORY_KV_SHED_STEP_BYTES") != std::string::npos,
          "malformed env fails naming the variable");
    unsetenv("GUFO_MEMORY_KV_SHED_STEP_BYTES");
  }
  std::cout << (failures == 0 ? "ALL PASS" : "FAILURES") << " failures="
            << failures << "\n";
  return failures == 0 ? 0 : 1;
}
