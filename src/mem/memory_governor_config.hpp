#ifndef GUFO_MEM_MEMORY_GOVERNOR_CONFIG_HPP_
#define GUFO_MEM_MEMORY_GOVERNOR_CONFIG_HPP_

// MemoryGovernorConfig -- the ONE config struct for the M4 pressure
// governor (MC4 core, MC5 ladder, MC6 KV policies). Gate 0 ruling 7:
// exactly one struct, one budget knob; every threshold, quantum,
// fraction and interval for M4 lives here and NOWHERE else -- no
// threshold literal may appear in governor, ladder or KV-policy code.
//
// This header carries the full field set: MC4/MC5-owned fields (budget,
// rung fractions, dwell, tripwires, floors) with the defaults frozen by
// the W8 joint contract / W10 section 5, plus the MC6 KV-owned fields
// (KV-01, W19 section 2): dtype fractions, unsupported-dtype action,
// shed quantum / re-evaluate interval, trim overage rational, minimum
// trim tokens, and the working-set floor fields (W11 section 3.4).
//
// Validation (ValidateMemoryGovernorConfig) runs once at startup in
// the FitSessions voice: every violated relation fails naming the
// field, its value, the derived numbers and the remedy. NO clamping,
// NO silent fallback (W11 section 2 rule 6).
//
// Budget arithmetic is integer-only (Gate 0 byte-exact ruling): every
// percentage is floor(C*pct/100) computed as (C/100)*pct +
// ((C%100)*pct)/100. R = max(floor(C*12/100), 6 GiB), T = C - R,
// S = C - floor(C*4/100). At C = 80 GiB = 85899345920 B:
// T = 75591424410 B, S = 82463372084 B (frozen values, unit-pinned).

#include <cstdint>
#include <string>

#include "src/mem/ledger.hpp"  // kPageBytes
#include "src/mem/pressure_contract.hpp"

namespace gufo::mem {

/// What an admission does when NO servable KV dtype exists at or
/// below the ladder's demand. Since the M5 second-blocker ruling,
/// AdmissionDtype capability-gates the demand to the highest
/// supported dtype, so this action is reachable only when even fp16
/// is unsupported (a build that cannot serve at all). The gated
/// admission itself is never silent: the stamp, the charge and the
/// once-per-admission rung-skip log all name the admitted dtype.
enum class KvUnsupportedAction { kRefuse, kQueue };

struct MemoryGovernorConfig {
  // ---- MC4-owned: the ONE budget knob (P4) -------------------------------
  std::uint64_t memory_budget_bytes = 0;  // C; 0 = unset = no budget imposed
  double reserve_fraction = 0.12;         // of C
  std::uint64_t reserve_floor_bytes = 6442450944ULL;  // 6 GiB
  double hard_stop_headroom_fraction = 0.04;          // of C; S = C - this*C
  // ---- MC5-owned: ladder fractions (of T) --------------------------------
  double watch_enter_frac = 0.85;
  double watch_exit_frac = 0.78;
  double shed1_enter_frac = 0.92;
  double shed1_exit_frac = 0.82;
  double shed2_enter_frac = 0.95;
  double shed2_exit_frac = 0.85;
  std::uint32_t hysteresis_dwell_ms = 3000;
  std::uint32_t governor_refresh_interval_ms = 250;  // range 100-1000
  std::uint32_t snapshot_stale_ms = 1000;            // > refresh interval
  double thrash_rate_per_s = 50.0;
  std::uint32_t thrash_sustain_ms = 5000;
  std::uint32_t evict_fault_count = 3;
  std::uint32_t evict_fault_window_ms = 10000;
  std::uint32_t thrash_max_gap_ms = 500;  // governor tripwire gap (B1 field, converged here)
  std::uint32_t max_state_wait_ms = 30000;  // MC4 pause-wait bound
  // ---- D1 admission lease freshness interlock (Strix study) --------------
  // Lease window for NEW high-cost admissions (src/mem/admission_lease.hpp):
  // a governor snapshot older than this grants no new high-cost work,
  // whatever rung it froze at. Must exceed the refresh interval so a
  // healthy governor never lets the lease lapse between refreshes.
  std::uint32_t admission_lease_freshness_ms = 5000;
  // High-cost size test: a forecast strictly greater than this fraction
  // of the snapshot target T is high-cost (class-flagged work -- new
  // session / model load / large KV growth -- is high-cost regardless).
  double admission_high_cost_fraction = 0.05;  // of T
  // ---- D5 pressure behaviour / op-rate budget / GPU circuit (Strix) ------
  // Operation-rate budget (src/mem/op_rate_budget.hpp): per-class token
  // bucket capacity (burst size, ops) and refill rate (ops/s) for the
  // three governed memory-op classes. All six must be positive: a zero
  // capacity refuses every burst and a zero refill never refills, both
  // of which would be silent policy, not configuration.
  std::uint32_t op_rate_migration_capacity = 64;
  std::uint32_t op_rate_migration_refill_per_s = 32;
  std::uint32_t op_rate_registration_capacity = 128;
  std::uint32_t op_rate_registration_refill_per_s = 64;
  std::uint32_t op_rate_map_unmap_capacity = 256;
  std::uint32_t op_rate_map_unmap_refill_per_s = 128;
  // GPU admission circuit (src/mem/gpu_admission_circuit.hpp): a fence
  // frozen with work outstanding for this long is a VERIFIED wedge
  // (below it, only suspected); after progress resumes, it must hold
  // for the close dwell before the circuit closes.
  std::uint32_t gpu_wedge_stall_bound_ms = 10000;
  std::uint32_t gpu_circuit_close_dwell_ms = 5000;
  std::uint32_t baseline_pass_width = 1024;   // MC5 ladder cap baselines (B1 fields, converged here)
  std::uint32_t baseline_micro_batch = 8;
  std::uint64_t promise_cap_quantum_bytes = std::uint64_t{64} << 20;  // cap re-issue grid (wiring fields, converged here)
  std::uint32_t promise_cap_raise_quanta = 4;
  std::uint32_t pass_width_floor = 128;     // MC5-owned
  std::uint32_t micro_batch_floor = 1;      // MC5-owned
  // ---- MC6 KV-owned fields (KV-01) ---------------------------------------
  double dtype_q8_fraction = 0.80;  // of T: usage >= this stamps q8_0
  double dtype_q4_fraction = 0.88;  // of T: usage >= this stamps q4_0
  KvUnsupportedAction kv_unsupported_action = KvUnsupportedAction::kRefuse;
  std::uint64_t shed_quantum_bytes = 1073741824ULL;  // 1 GiB fixed step
  std::uint32_t shed_reevaluate_ms = 5000;
  std::uint32_t trim_overage_num = 1;  // exact rational 1/3 -- no float
  std::uint32_t trim_overage_den = 3;
  std::uint32_t min_trim_tokens = 256;
  // Working-set floor fields (W11 section 3.4 / W08 section 6):
  std::uint32_t working_set_min_tokens = 8192;
  std::uint32_t working_set_decode_lead_tokens = 1024;
  std::uint32_t min_working_set_suffix_tokens = 4096;  // tier-C placeholder
};

/// Derived budget for a configured cap C (Gate 0 integer floor rule).
struct DerivedMemoryBudget {
  std::uint64_t c_bytes = 0;
  std::uint64_t r_bytes = 0;
  std::uint64_t t_bytes = 0;
  std::uint64_t s_bytes = 0;
};

[[nodiscard]] inline std::uint64_t FloorPercentOf(std::uint64_t c,
                                                  std::uint64_t pct) {
  return (c / 100) * pct + ((c % 100) * pct) / 100;
}

[[nodiscard]] inline DerivedMemoryBudget DeriveMemoryBudget(
    std::uint64_t c_bytes, const MemoryGovernorConfig& cfg) {
  DerivedMemoryBudget b;
  b.c_bytes = c_bytes;
  const std::uint64_t frac_r = FloorPercentOf(c_bytes, 12);
  b.r_bytes = frac_r > cfg.reserve_floor_bytes ? frac_r
                                               : cfg.reserve_floor_bytes;
  b.t_bytes = c_bytes > b.r_bytes ? c_bytes - b.r_bytes : 0;
  b.s_bytes = c_bytes - FloorPercentOf(c_bytes, 4);
  return b;
}

/// Startup validation in the FitSessions voice. Returns true when the
/// config is usable; on false, *error names the field, the offending
/// value, the derived numbers and the remedy. c_bytes is the resolved
/// budget C (0 = knob unset: T-dependent checks are then skipped, and
/// the governor imposes no budget -- today's behaviour, bit-for-bit).
[[nodiscard]] inline bool ValidateMemoryGovernorConfig(
    const MemoryGovernorConfig& cfg, std::uint64_t c_bytes,
    std::string* error) {
  auto fail = [error](const std::string& msg) {
    if (error) *error = msg;
    return false;
  };
  auto num = [](double v) { return std::to_string(v); };
  auto u64 = [](std::uint64_t v) { return std::to_string(v); };
  if (!(cfg.reserve_fraction > 0.0 && cfg.reserve_fraction < 0.5))
    return fail("memory config invalid: reserve_fraction=" +
                num(cfg.reserve_fraction) +
                " must be in (0, 0.5); remedy: set "
                "--memory-reserve-fraction to a value in (0, 0.5)");
  if (!(cfg.hard_stop_headroom_fraction > 0.0 &&
        cfg.hard_stop_headroom_fraction < cfg.reserve_fraction))
    return fail("memory config invalid: hard_stop_headroom_fraction=" +
                num(cfg.hard_stop_headroom_fraction) +
                " must be in (0, reserve_fraction=" +
                num(cfg.reserve_fraction) +
                "); remedy: lower --memory-hard-stop-headroom-fraction "
                "below the reserve fraction so S sits above T");
  struct FracPair { const char* lo_name; double lo; const char* hi_name; double hi; };
  const FracPair pairs[] = {
      {"watch_exit_fraction", cfg.watch_exit_frac, "watch_enter_fraction", cfg.watch_enter_frac},
      {"shed1_exit_fraction", cfg.shed1_exit_frac, "shed1_enter_fraction", cfg.shed1_enter_frac},
      {"shed2_exit_fraction", cfg.shed2_exit_frac, "shed2_enter_fraction", cfg.shed2_enter_frac},
  };
  for (const auto& p : pairs) {
    if (!(p.lo > 0.0 && p.lo < p.hi && p.hi < 1.0))
      return fail(std::string("memory config invalid: ") + p.lo_name + "=" +
                  num(p.lo) + " must satisfy 0 < " + p.lo_name + " < " +
                  p.hi_name + "=" + num(p.hi) +
                  " < 1 (exit < enter for every rung pair, or the ladder "
                  "is a ratchet); remedy: fix the rung fractions");
  }
  if (!(cfg.watch_enter_frac < cfg.shed1_enter_frac &&
        cfg.shed1_enter_frac < cfg.shed2_enter_frac))
    return fail("memory config invalid: rung enter fractions must satisfy "
                "watch_enter_fraction=" + num(cfg.watch_enter_frac) +
                " < shed1_enter_fraction=" + num(cfg.shed1_enter_frac) +
                " < shed2_enter_fraction=" + num(cfg.shed2_enter_frac) +
                "; remedy: order the enter fractions");
  if (!(cfg.dtype_q8_fraction > 0.0 &&
        cfg.dtype_q8_fraction < cfg.dtype_q4_fraction))
    return fail("memory config invalid: dtype_q8_fraction=" +
                num(cfg.dtype_q8_fraction) +
                " must be in (0, dtype_q4_fraction=" +
                num(cfg.dtype_q4_fraction) +
                "); remedy: set --memory-dtype-q8-at below "
                "--memory-dtype-q4-at");
  if (!(cfg.dtype_q4_fraction < cfg.shed1_enter_frac))
    return fail("memory config invalid: dtype_q4_fraction=" +
                num(cfg.dtype_q4_fraction) +
                " must be < shed1_enter_fraction=" +
                num(cfg.shed1_enter_frac) +
                " (a q4 threshold at/above SHED_1 enter is dead "
                "configuration); remedy: lower --memory-dtype-q4-at");
  if (cfg.governor_refresh_interval_ms < 100 ||
      cfg.governor_refresh_interval_ms > 1000)
    return fail("memory config invalid: governor_refresh_interval_ms=" +
                u64(cfg.governor_refresh_interval_ms) +
                " must be in [100, 1000]; remedy: set "
                "--memory-governor-interval-ms in that range");
  if (cfg.snapshot_stale_ms <= cfg.governor_refresh_interval_ms)
    return fail("memory config invalid: snapshot_stale_ms=" +
                u64(cfg.snapshot_stale_ms) +
                " must be > governor_refresh_interval_ms=" +
                u64(cfg.governor_refresh_interval_ms) +
                "; remedy: raise --memory-snapshot-stale-ms");
  if (cfg.thrash_rate_per_s <= 0.0 || cfg.thrash_sustain_ms == 0 ||
      cfg.evict_fault_count == 0 || cfg.evict_fault_window_ms == 0)
    return fail("memory config invalid: thrash/evict-fault fields must be "
                "positive (thrash_rate_per_s=" + num(cfg.thrash_rate_per_s) +
                ", thrash_sustain_ms=" + u64(cfg.thrash_sustain_ms) +
                ", evict_fault_count=" + u64(cfg.evict_fault_count) +
                ", evict_fault_window_ms=" +
                u64(cfg.evict_fault_window_ms) +
                "); remedy: restore positive tripwire values");
  if (cfg.max_state_wait_ms == 0)
    return fail("memory config invalid: max_state_wait_ms=0 is invalid "
                "(bounded means bounded); remedy: set "
                "--memory-max-state-wait-ms above 0");
  if (cfg.admission_lease_freshness_ms == 0 ||
      cfg.admission_lease_freshness_ms <= cfg.governor_refresh_interval_ms)
    return fail("memory config invalid: admission_lease_freshness_ms=" +
                u64(cfg.admission_lease_freshness_ms) +
                " must be > governor_refresh_interval_ms=" +
                u64(cfg.governor_refresh_interval_ms) +
                " (a lease window at or below the refresh interval lapses "
                "between healthy refreshes); remedy: raise "
                "--memory-admission-lease-freshness-ms");
  if (!(cfg.admission_high_cost_fraction > 0.0 &&
        cfg.admission_high_cost_fraction <= 1.0))
    return fail("memory config invalid: admission_high_cost_fraction=" +
                num(cfg.admission_high_cost_fraction) +
                " must be in (0, 1]; remedy: set "
                "--memory-admission-high-cost-fraction in that range");
  if (cfg.op_rate_migration_capacity == 0 ||
      cfg.op_rate_migration_refill_per_s == 0 ||
      cfg.op_rate_registration_capacity == 0 ||
      cfg.op_rate_registration_refill_per_s == 0 ||
      cfg.op_rate_map_unmap_capacity == 0 ||
      cfg.op_rate_map_unmap_refill_per_s == 0)
    return fail(
        "memory config invalid: op_rate_* capacity/refill fields "
        "must all be positive (a zero capacity refuses every burst "
        "and a zero refill never refills); remedy: restore positive "
        "operation-rate budget values");
  if (cfg.gpu_wedge_stall_bound_ms == 0 || cfg.gpu_circuit_close_dwell_ms == 0)
    return fail("memory config invalid: gpu_wedge_stall_bound_ms=" +
                u64(cfg.gpu_wedge_stall_bound_ms) +
                " and gpu_circuit_close_dwell_ms=" +
                u64(cfg.gpu_circuit_close_dwell_ms) +
                " must be positive; remedy: restore positive GPU circuit "
                "timings");
  if (cfg.pass_width_floor == 0 || cfg.micro_batch_floor == 0)
    return fail("memory config invalid: pass_width_floor=" +
                u64(cfg.pass_width_floor) + " and micro_batch_floor=" +
                u64(cfg.micro_batch_floor) +
                " must be >= 1; remedy: raise the floors");
  if (cfg.shed_quantum_bytes == 0)
    return fail("memory config invalid: shed_quantum_bytes=0; remedy: set "
                "--memory-shed-quantum-bytes above 0");
  if (cfg.shed_quantum_bytes % kPageBytes != 0)
    return fail("memory config invalid: shed_quantum_bytes=" +
                u64(cfg.shed_quantum_bytes) +
                " is not a multiple of the state page size kPageBytes=" +
                u64(kPageBytes) +
                " (a step that is not a whole number of pages cannot be "
                "shed exactly); remedy: round --memory-shed-quantum-bytes "
                "to a page multiple");
  if (cfg.shed_reevaluate_ms == 0)
    return fail("memory config invalid: shed_reevaluate_ms=0; remedy: set "
                "--memory-shed-reevaluate-ms above 0");
  if (cfg.trim_overage_den == 0 || cfg.trim_overage_num == 0 ||
      cfg.trim_overage_num > cfg.trim_overage_den)
    return fail("memory config invalid: trim overage fraction " +
                u64(cfg.trim_overage_num) + "/" +
                u64(cfg.trim_overage_den) +
                " must satisfy 0 < num <= den; remedy: set "
                "--memory-trim-overage-fraction to a fraction in (0, 1]");
  if (cfg.min_trim_tokens == 0)
    return fail("memory config invalid: min_trim_tokens=0; remedy: set "
                "--memory-min-trim-tokens to at least 1");
  if (cfg.working_set_min_tokens == 0)
    return fail("memory config invalid: working_set_min_tokens=0; remedy: "
                "set --memory-working-set-min-tokens above 0");
  if (c_bytes != 0) {
    const DerivedMemoryBudget b = DeriveMemoryBudget(c_bytes, cfg);
    if (cfg.reserve_floor_bytes >= c_bytes)
      return fail("memory config invalid: reserve_floor_bytes=" +
                  u64(cfg.reserve_floor_bytes) +
                  " must be < budget C=" + u64(c_bytes) +
                  "; remedy: lower --memory-reserve-floor-bytes or raise "
                  "--memory-budget-bytes");
    if (cfg.shed_quantum_bytes > b.t_bytes / 4)
      return fail("memory config invalid: shed_quantum_bytes=" +
                  u64(cfg.shed_quantum_bytes) +
                  " exceeds T/4 where T=" + u64(b.t_bytes) +
                  " is derived from C=" + u64(c_bytes) +
                  " (a step larger than a quarter of the target is "
                  "shed-to-target wearing a step's clothes); remedy: "
                  "lower --memory-shed-quantum-bytes or raise "
                  "--memory-budget-bytes");
  }
  return true;
}

}  // namespace gufo::mem

#endif  // GUFO_MEM_MEMORY_GOVERNOR_CONFIG_HPP_
