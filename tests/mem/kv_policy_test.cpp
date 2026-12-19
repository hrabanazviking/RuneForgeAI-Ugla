// KV-02 pure policy-core battery (W12 sections 2.1-2.3, CPU, fake clock).
// Policy clauses under test, each stated before its cases:
//  DTYPE (W07 2.2 / W10 4.1): first-match -- stale/invalid refuses;
//    usage >= S refuses; admission_hold refuses (all retryable VALUES);
//    rung==kShed2 stamps q4_0 REGARDLESS of usage; >= 0.88*T q4_0;
//    >= 0.80*T q8_0; else fp16; comparisons are >=; NO hysteresis here.
//    F11: an unsupported decided dtype is recorded dtype_supported=false
//    with the dtype itself unchanged (no substitution).
//  ROW BYTES (W07 1.3): GGML blocks -- q8_0 34 B/32, q4_0 18 B/32,
//    fp16 2 B/value; 0 for unrepresentable rows.
//  SHED (W08 2.2 / W10 4.2): fixed quantum from config, NO target
//    parameter anywhere (shape asserted by static_assert below);
//    rung in {SHED_1, SHED_2} or the pause-wait escalation; slot==kShed;
//    >= shed_reevaluate_ms since the last step else kRefusedTooSoon;
//    stale input refuses kRefusedStaleSnapshot and the decision carries
//    snapshot_seq (F6); nothing above the floor => kNoSheddableKv;
//    tier_c_available is always false in M4 v1 (Gate 0 ruling 8).
//  TRIM DECISION (W10 4.3 / W09 3; decision ONLY -- Gate 0: no trim
//    rung ships in v1): tokens = ceil(overage_above_T * num/den) bytes
//    at the session's bytes/token, capped at trimmable; LAST-resort
//    preconditions incl. shed-attempted bookkeeping as an explicit
//    input; < min_trim_tokens => kRefusedBelowMinimum.
//    Pre-registered small-overage rounding table (num/den = 1/3,
//    bytes_per_token = 1, min_trim_tokens = 1):
//      overage_bytes: 1 2 3 4 5 6 7
//      tokens_to_drop: 1 1 1 2 2 2 3     (ceil(overage/3))
//    Zero case: usage = 0.95*T at SHED_2 entry => overage above T = 0
//    => tokens_to_drop = 0 and status kRefusedBelowMinimum (W14 2.2).
// Fixture: synthetic HeadroomSnapshot values on a fake steady_clock
// time base; T/S are the Gate 0 frozen bytes at C = 80 GiB.
// Pass criterion: every Check passes; exit code 0.
#include <chrono>
#include <cstdint>
#include <iostream>
#include <string>
#include <type_traits>

#include "src/mem/kv_dtype_policy.hpp"
#include "src/mem/kv_shed_policy.hpp"
#include "src/mem/kv_trim_policy.hpp"

// No-target shape (W08 2.2 barrier 1 / W12 2.2 case f): there is no way
// to construct a shed evaluation carrying a byte target.
template <typename T>
concept HasTargetBytes = requires(T t) { t.target_bytes; };
template <typename T>
concept HasBytesToShed = requires(T t) { t.bytes_to_shed; };
template <typename T>
concept HasUsageBytes = requires(T t) { t.usage_bytes; };
template <typename T>
concept HasDeficitBytes = requires(T t) { t.deficit_bytes; };
static_assert(!HasTargetBytes<gufo::mem::ShedContext>);
static_assert(!HasBytesToShed<gufo::mem::ShedContext>);
static_assert(!HasUsageBytes<gufo::mem::ShedContext>);
static_assert(!HasDeficitBytes<gufo::mem::ShedContext>);

namespace {
int failures = 0;
void Check(bool ok, const std::string& name) {
  std::cout << (ok ? "PASS " : "FAIL ") << name << "\n";
  if (!ok) ++failures;
}
using namespace gufo::mem;
using Clock = std::chrono::steady_clock;
constexpr std::uint64_t kT = 75591424410ULL;
constexpr std::uint64_t kS = 82463372084ULL;
const auto kNow = Clock::time_point{} + std::chrono::hours(1);

HeadroomSnapshot Snap(double frac, std::uint64_t usage) {
  HeadroomSnapshot s;
  s.sequence = 7;
  s.sampled_at = kNow;
  s.target_t_bytes = kT;
  s.hard_stop_s_bytes = kS;
  s.usage_bytes = usage;
  s.usage_fraction_of_t = frac;
  return s;
}
int Rank(KvDtype d) {  // precision rank: fp16 > q8_0 > q4_0
  return d == KvDtype::kFp16 ? 2 : d == KvDtype::kQ8_0 ? 1 : 0;
}
}  // namespace

int main() {
  MemoryGovernorConfig cfg;
  KvDtypeSupport all{true, true, true};
  KvDtypeSupport fp16_only{true, false, false};

  // ROW BYTES
  Check(KvRowBytes(KvDtype::kFp16, 512) == 1024, "rowbytes fp16 512");
  Check(KvRowBytes(KvDtype::kQ8_0, 512) == 544, "rowbytes q8_0 512 = 544");
  Check(KvRowBytes(KvDtype::kQ4_0, 512) == 288, "rowbytes q4_0 512 = 288");
  Check(KvRowBytes(KvDtype::kQ8_0, 32) == 34, "rowbytes q8_0 32 = 34");
  Check(KvRowBytes(KvDtype::kQ4_0, 32) == 18, "rowbytes q4_0 32 = 18");
  Check(KvRowBytes(KvDtype::kQ8_0, 48) == 0, "rowbytes q8_0 48 unrepresentable");
  Check(KvRowBytes(KvDtype::kQ4_0, 48) == 0, "rowbytes q4_0 48 unrepresentable");

  // DTYPE decision table (usage bytes track the fraction of T)
  auto at = [&](double frac, PressureRung rung, bool hold,
                const KvDtypeSupport& sup) {
    auto s = Snap(frac, static_cast<std::uint64_t>(frac * kT));
    return AdmissionDtype(s, rung, hold, cfg, sup, kNow);
  };
  Check(at(0.50, PressureRung::kNormal, false, all).dtype == KvDtype::kFp16,
        "dtype 0.50T normal = fp16");
  Check(at(0.7999, PressureRung::kWatch, false, all).dtype == KvDtype::kFp16,
        "dtype 0.7999T = fp16");
  Check(at(0.80, PressureRung::kWatch, false, all).dtype == KvDtype::kQ8_0,
        "dtype exactly 0.80T = q8_0 (>= boundary)");
  Check(at(0.85, PressureRung::kShed1, false, all).dtype == KvDtype::kQ8_0,
        "dtype 0.85T = q8_0");
  Check(at(0.8799, PressureRung::kShed1, false, all).dtype == KvDtype::kQ8_0,
        "dtype 0.8799T = q8_0");
  Check(at(0.88, PressureRung::kShed1, false, all).dtype == KvDtype::kQ4_0,
        "dtype exactly 0.88T = q4_0 (>= boundary)");
  Check(at(0.50, PressureRung::kShed2, false, all).dtype == KvDtype::kQ4_0,
        "dtype SHED_2 at 0.50T = q4_0 (override)");
  Check(at(0.90, PressureRung::kShed2, false, all).dtype == KvDtype::kQ4_0,
        "dtype SHED_2 at 0.90T = q4_0");
  // Refusals are values.
  {
    auto s = Snap(0.50, kT / 2); s.sequence = 0;
    Check(AdmissionDtype(s, PressureRung::kNormal, false, cfg, all, kNow)
                  .status == AdmissionStatus::kRefusedStaleSnapshot,
          "dtype seq 0 refuses stale");
    auto old = Snap(0.50, kT / 2);
    Check(AdmissionDtype(old, PressureRung::kNormal, false, cfg, all,
                         kNow + std::chrono::milliseconds(1001))
                  .status == AdmissionStatus::kRefusedStaleSnapshot,
          "dtype stale by age refuses");
    auto hs = Snap(1.10, kS);
    Check(AdmissionDtype(hs, PressureRung::kShed2, false, cfg, all, kNow)
                  .status == AdmissionStatus::kRefusedHardStop,
          "dtype usage >= S refuses hard stop");
    Check(at(0.50, PressureRung::kNormal, true, all).status ==
              AdmissionStatus::kRefusedHeld,
          "dtype admission_hold refuses held");
  }
  // F11 REVISED (M5 second-blocker ruling): the demand is capability-
  // gated inside AdmissionDtype -- the admitted dtype is the highest
  // servable dtype at or below the demand, the demand is recorded,
  // and the gate step is flagged. The rung lights up unchanged when
  // the probe reports support (the full-support table above).
  {
    const auto d = at(0.50, PressureRung::kShed2, false, fp16_only);
    Check(d.status == AdmissionStatus::kAdmitted &&
              d.demanded_dtype == KvDtype::kQ4_0 &&
              d.dtype == KvDtype::kFp16 && d.dtype_supported &&
              d.capability_gated,
          "F11r SHED_2 q4_0 demand gated to fp16 under fp16-only probe");
    const auto d85 = at(0.85, PressureRung::kShed1, false, fp16_only);
    Check(d85.demanded_dtype == KvDtype::kQ8_0 &&
              d85.dtype == KvDtype::kFp16 && d85.dtype_supported &&
              d85.capability_gated,
          "F11r q8_0 demand at 0.85T gated to fp16");
    const auto ok = at(0.50, PressureRung::kNormal, false, fp16_only);
    Check(ok.dtype == KvDtype::kFp16 && ok.dtype_supported &&
              ok.demanded_dtype == KvDtype::kFp16 && !ok.capability_gated,
          "F11r fp16 demand under fp16-only probe is not a gate step");
    // Partial support: q8_0 servable, q4_0 not -- a q4_0 demand lands
    // on q8_0, the highest servable dtype at or below the demand.
    const KvDtypeSupport q8_only{true, true, false};
    const auto part = at(0.90, PressureRung::kShed1, false, q8_only);
    Check(part.demanded_dtype == KvDtype::kQ4_0 &&
              part.dtype == KvDtype::kQ8_0 && part.dtype_supported &&
              part.capability_gated,
          "F11r q4_0 demand gated to q8_0 under q8-only probe");
    const auto part2 = at(0.50, PressureRung::kShed2, false, q8_only);
    Check(part2.demanded_dtype == KvDtype::kQ4_0 &&
              part2.dtype == KvDtype::kQ8_0 && part2.capability_gated,
          "F11r SHED_2 q4_0 demand gated to q8_0 under q8-only probe");
    // Full support: no gate step anywhere (the demand IS the stamp).
    const auto full = at(0.90, PressureRung::kShed1, false, all);
    Check(full.demanded_dtype == KvDtype::kQ4_0 &&
              full.dtype == KvDtype::kQ4_0 && !full.capability_gated,
          "F11r full support: demanded == admitted, no gate step");
    // No servable dtype at all: the residue keeps dtype_supported
    // false for the KV-03 refuse/queue gate -- the only case it sees.
    const KvDtypeSupport none{false, false, false};
    const auto dead = at(0.85, PressureRung::kShed1, false, none);
    Check(dead.status == AdmissionStatus::kAdmitted &&
              !dead.dtype_supported,
          "F11r no servable dtype: dtype_supported stays false");
  }
  // Monotonicity sweep under NORMAL (no oscillation bands).
  {
    bool mono = true;
    int prev = 3;
    for (int i = 0; i <= 1000; ++i) {
      const double f = i / 1000.0;
      const int r = Rank(at(f, PressureRung::kNormal, false, all).dtype);
      if (r > prev) mono = false;
      prev = r;
    }
    Check(mono, "dtype monotonicity sweep 0..T");
  }

  // SHED decisions
  auto shed_ctx = [&](PressureRung rung) {
    ShedContext c;
    c.rung = rung;
    c.slot = ActuationSlot::kShed;
    c.now = kNow;
    c.sheddable_above_floor_bytes = 1ULL << 30;
    return c;
  };
  {
    auto snap = Snap(0.93, static_cast<std::uint64_t>(0.93 * kT));
    auto c = shed_ctx(PressureRung::kShed1); c.snapshot = &snap;
    const auto d = ShedStep(c, cfg);
    Check(d.status == ShedStatus::kShed &&
              d.quantum_bytes == 1073741824ULL,
          "shed quantum exactness: exactly the configured 1 GiB");
    Check(d.snapshot_seq == 7, "shed decision carries snapshot_seq (F6)");
    Check(!d.tier_c_available, "shed tier_c=unavailable in v1");
    // 5 s gate: 4999 ms refuses, exactly 5000 ms permits.
    c.has_last_step = true; c.last_step_at = kNow - std::chrono::milliseconds(4999);
    Check(ShedStep(c, cfg).status == ShedStatus::kRefusedTooSoon,
          "shed at +4999 ms refuses too soon");
    c.last_step_at = kNow - std::chrono::milliseconds(5000);
    Check(ShedStep(c, cfg).status == ShedStatus::kShed,
          "shed at exactly +5000 ms permitted");
    // Floor refusal.
    auto c2 = shed_ctx(PressureRung::kShed2); c2.snapshot = &snap;
    c2.sheddable_above_floor_bytes = 0;
    Check(ShedStep(c2, cfg).status == ShedStatus::kNoSheddableKv,
          "shed floor refusal = kNoSheddableKv");
    // Wrong rung / no slot / stale / escalation.
    auto c3 = shed_ctx(PressureRung::kWatch); c3.snapshot = &snap;
    Check(ShedStep(c3, cfg).status == ShedStatus::kRefusedWrongRung,
          "shed at WATCH refuses wrong rung");
    c3.pause_wait_escalation = true;
    Check(ShedStep(c3, cfg).status == ShedStatus::kShed,
          "shed pause-wait escalation permits at WATCH");
    auto c4 = shed_ctx(PressureRung::kShed1); c4.snapshot = &snap;
    c4.slot = ActuationSlot::kCapChange;
    Check(ShedStep(c4, cfg).status == ShedStatus::kRefusedNoSlot,
          "shed without slot refuses");
    auto stale = Snap(0.93, 1); stale.sequence = 0;
    auto c5 = shed_ctx(PressureRung::kShed1); c5.snapshot = &stale;
    Check(ShedStep(c5, cfg).status == ShedStatus::kRefusedStaleSnapshot,
          "shed stale snapshot refuses (F6)");
  }

  // TRIM decisions (decision only; no executor exists in this slice)
  auto evidence_ok = [] {
    TrimExhaustionEvidence e;
    e.rung = PressureRung::kShed2;
    e.rung_available = true;
    e.admission_hold = true;
    e.pause_bound_available = true;
    e.pause_bound_exceeded = true;
    e.ladder_publication_available = true;
    e.pass_width_rung_applied = true;
    e.micro_batch_rung_applied = true;
    e.reclaim_available = true;
    e.reclaim_attempted_this_episode = true;
    e.reclaim_under_delivered = true;
    e.shed_record_available = true;
    e.shed_attempted_since_shed2_entry = true;
    e.last_shed_freed_bytes = 0;
    e.last_shed_no_sheddable = true;
    e.shed_victims_exhausted = true;
    e.shed_reevaluate_window_elapsed = true;
    e.admission_dtype_available = true;
    e.admission_dtype_in_force = KvDtype::kQ4_0;
    e.fresh_snapshot_available = true;
    e.snapshot_after_last_shed = true;
    return e;
  };
  {
    // One-third arithmetic: overage 3 GiB at 23232 B/token.
    auto snap = Snap(1.05, kT + (3ULL << 30));
    TrimSessionView sess{23232, 1000000};
    const auto d = DecideTrim(snap, evidence_ok(), ActuationSlot::kTrim,
                              sess, cfg, kNow);
    const std::uint64_t expect = ((3ULL << 30) + 2) / 3 / 23232;
    Check(d.status == TrimStatus::kTrim && d.tokens_to_drop == expect,
          "trim one-third of 3 GiB overage at 23232 B/token");
    Check(d.overage_bytes == (3ULL << 30), "trim overage reported");
    // Cap at trimmable.
    TrimSessionView small{23232, 300};
    const auto capped = DecideTrim(snap, evidence_ok(), ActuationSlot::kTrim,
                                   small, cfg, kNow);
    Check(capped.status == TrimStatus::kTrim &&
              capped.tokens_to_drop == 300,
          "trim capped at trimmable tokens");
    // Small-overage rounding table (pre-registered in the header).
    MemoryGovernorConfig arith = cfg; arith.min_trim_tokens = 1;
    const std::uint64_t table[][2] = {{1,1},{2,1},{3,1},{4,2},{5,2},{6,2},{7,3}};
    bool table_ok = true;
    for (const auto& row : table) {
      auto s2 = Snap(1.0, kT + row[0]);
      TrimSessionView one{1, 1000000};
      const auto dd = DecideTrim(s2, evidence_ok(), ActuationSlot::kTrim,
                                 one, arith, kNow);
      if (dd.status != TrimStatus::kTrim || dd.tokens_to_drop != row[1])
        table_ok = false;
    }
    Check(table_ok, "trim small-overage rounding table ceil(overage/3)");
    // Zero case: SHED_2 entry at 0.95*T -- overage above T is 0.
    auto zero = Snap(0.95, static_cast<std::uint64_t>(0.95 * kT));
    const auto zd = DecideTrim(zero, evidence_ok(), ActuationSlot::kTrim,
                               sess, cfg, kNow);
    Check(zd.overage_bytes == 0 && zd.tokens_to_drop == 0 &&
              zd.status == TrimStatus::kRefusedBelowMinimum,
          "trim zero at SHED_2 entry (usage 0.95T, overage 0)");
    // LAST-resort ordering: no shed attempt yet => not last resort.
    auto ev = evidence_ok(); ev.shed_attempted_since_shed2_entry = false;
    Check(DecideTrim(snap, ev, ActuationSlot::kTrim, sess, cfg, kNow)
                  .status == TrimStatus::kRefusedNotLastResort,
          "trim refused while shed not yet attempted");
    // Wrong rung / no slot / stale.
    auto ev2 = evidence_ok(); ev2.rung = PressureRung::kShed1;
    Check(DecideTrim(snap, ev2, ActuationSlot::kTrim, sess, cfg, kNow)
                  .status == TrimStatus::kRefusedWrongRung,
          "trim at SHED_1 refuses wrong rung");
    Check(DecideTrim(snap, evidence_ok(), ActuationSlot::kShed, sess, cfg,
                     kNow).status == TrimStatus::kRefusedNoSlot,
          "trim without trim slot refuses");
    auto stale = Snap(1.05, kT + (3ULL << 30)); stale.sequence = 0;
    Check(DecideTrim(stale, evidence_ok(), ActuationSlot::kTrim, sess, cfg,
                     kNow).status == TrimStatus::kRefusedStaleSnapshot,
          "trim stale snapshot refuses");
    // Below minimum with shipped config: tiny overage at big bytes/token.
    auto tiny = Snap(1.0, kT + 1000);
    Check(DecideTrim(tiny, evidence_ok(), ActuationSlot::kTrim, sess, cfg,
                     kNow).status == TrimStatus::kRefusedBelowMinimum,
          "trim below min_trim_tokens refuses");
  }
  std::cout << (failures == 0 ? "ALL PASS" : "FAILURES") << " failures="
            << failures << "\n";
  return failures == 0 ? 0 : 1;
}
