// KV-07 trim-scaffolding battery (W12 section 2.3 adapted to
// scaffolding; Gate 0 ruling 8: NO trim rung in M4 v1 -- decisions
// only, never executed). Policy clauses under test, pre-registered:
//  1. One-third arithmetic: quantum = ceil(overage/3) computed once
//     from the fresh snapshot (exact rational from config), incl. the
//     1/2/3/4 B rounding table and the zero-overage-at-SHED_2-entry
//     case (usage 0.95*T => overage 0 => quantum ZERO, honest zero).
//  2. Exhaustion evidence (W09 section 2): EACH missing or false
//     condition blocks the decision with kRefusedNotLastResort,
//     tested one by one; unknown never defaults to exhausted -- a
//     null producer assembles as unavailable and blocks.
//  3. Assembly reads real producer shapes: ladder caps from
//     LadderOutput (never inferred), shed record filled from a real
//     KvShedder ShedStepResult (KV-05/KV-06's record shape).
//  4. Working-set floor: floor = pinned + max(current turn,
//     uncheckpointed tail, min suffix 8192), always >= need_tokens();
//     floor outranks quantum (clamp), and a session at its floor
//     refuses kRefusedAtWorkingSetFloor.
//  5. No-loop: one decision per evidence set; a second decision over
//     the same snapshot sequence refuses kRefusedNeedsFreshSnapshot;
//     a NEW snapshot sequence re-opens the question.
//  6. Fail-if-silent visibility gate: every decision/refusal passed
//     to the emitter produces exactly one event=kv_trim_decision line
//     carrying executed=0 and notice_state=no_channel; a decision
//     made WITHOUT emitting leaves the emitter short, and the gate
//     Check below FAILS on that mismatch (assertion, not print). No
//     line may claim a sent notice or an executed trim.
// Fixture: synthetic snapshots on a fake clock; T = Gate 0 frozen
// bytes at C = 80 GiB. Pass criterion: every Check passes.
#include <chrono>
#include <cstdint>
#include <iostream>
#include <string>

#include "src/cli/serve/kv_shed.hpp"
#include "src/cli/serve/kv_trim_scaffolding.hpp"
#include "src/mem/kv_trim_policy.hpp"

namespace {
int failures = 0;
void Check(bool ok, const std::string& name) {
  std::cout << (ok ? "PASS " : "FAIL ") << name << "\n";
  if (!ok) ++failures;
}
using namespace gufo::mem;
using Clock = std::chrono::steady_clock;
constexpr std::uint64_t kT = 75591424410ULL;
const auto kNow = Clock::time_point{} + std::chrono::hours(1);

HeadroomSnapshot Snap(std::uint64_t usage, std::uint64_t seq = 7) {
  HeadroomSnapshot s;
  s.sequence = seq;
  s.sampled_at = kNow;
  s.target_t_bytes = kT;
  s.usage_bytes = usage;
  return s;
}

// Full producer set, all present and satisfied.
struct Producers {
  LadderOutput ladder;
  ReclaimAttemptRecord reclaim;
  ShedAttemptRecord shed;
  bool pause_bound = true;
  bool deadlock = false;
  KvDtype dtype = KvDtype::kQ4_0;
  bool window_elapsed = true;
  Producers() {
    ladder.rung = PressureRung::kShed2;
    ladder.admission_hold = true;
    ladder.pass_width_cap = 128;
    ladder.micro_batch_cap = 1;
    reclaim.attempted = true;
    reclaim.requested_bytes = 4ULL << 30;
    reclaim.freed_bytes = 1ULL << 30;  // under-delivered
    reclaim.reclaimable_bytes_now = 0;
    shed.attempted = true;
    shed.freed_bytes = 0;
    shed.no_sheddable = true;
    shed.victims_exhausted = true;
    shed.snapshot_sequence = 6;  // snapshot seq 7 is fresher
    shed.evaluated_at = kNow - std::chrono::seconds(6);
  }
  TrimEvidenceInputs Inputs(const HeadroomSnapshot& s) const {
    TrimEvidenceInputs in;
    in.snapshot = &s;
    in.ladder = &ladder;
    in.reclaim = &reclaim;
    in.shed = &shed;
    in.pause_bound_exceeded = &pause_bound;
    in.all_paused_deadlock_imminent = &deadlock;
    in.admission_dtype_in_force = &dtype;
    in.shed_reevaluate_window_elapsed = &window_elapsed;
    return in;
  }
};
}  // namespace

int main() {
  MemoryGovernorConfig cfg;
  auto snap = Snap(kT + (3ULL << 30));
  TrimSessionView sess;
  sess.bytes_per_token = 23232;
  sess.trimmable_tokens = 1000000;

  // -- 1. Arithmetic -------------------------------------------------------
  {
    Producers p;
    auto e = AssembleTrimExhaustionEvidence(p.Inputs(snap));
    auto d = DecideTrim(snap, e, ActuationSlot::kTrim, sess, cfg, kNow);
    Check(d.status == TrimStatus::kTrim, "full evidence grants decision");
    Check(d.quantum_bytes == ((3ULL << 30) + 2) / 3,
          "quantum = ceil(3 GiB overage / 3) computed once");
    Check(d.tokens_to_drop == d.quantum_bytes / 23232,
          "tokens = quantum at session bytes/token");
    // Rounding table at 1 B/token, min 1 token.
    MemoryGovernorConfig arith = cfg;
    arith.min_trim_tokens = 1;
    TrimSessionView one;
    one.bytes_per_token = 1;
    one.trimmable_tokens = 1000000;
    const std::uint64_t table[][2] = {{1,1},{2,1},{3,1},{4,2},{5,2},{6,2},{7,3}};
    bool ok = true;
    for (const auto& row : table) {
      auto s2 = Snap(kT + row[0]);
      auto dd = DecideTrim(s2, e, ActuationSlot::kTrim, one, arith, kNow);
      if (dd.status != TrimStatus::kTrim || dd.tokens_to_drop != row[1] ||
          dd.quantum_bytes != row[1])
        ok = false;
    }
    Check(ok, "1/2/3/4 B rounding table (ceil overage/3)");
    // Zero overage at SHED_2 entry: usage 0.95*T is BELOW T.
    auto zero = Snap(static_cast<std::uint64_t>(0.95 * kT));
    auto zd = DecideTrim(zero, e, ActuationSlot::kTrim, sess, cfg, kNow);
    Check(zd.overage_bytes == 0 && zd.quantum_bytes == 0 &&
              zd.tokens_to_drop == 0 &&
              zd.status == TrimStatus::kRefusedBelowMinimum,
          "zero overage at SHED_2 entry: quantum is honest zero");
  }

  // -- 2. Each evidence condition blocks, one by one -----------------------
  {
    auto blocked = [&](const std::string& name, Producers p) {
      auto e = AssembleTrimExhaustionEvidence(p.Inputs(snap));
      auto d = DecideTrim(snap, e, ActuationSlot::kTrim, sess, cfg, kNow);
      Check(d.status == TrimStatus::kRefusedNotLastResort, name);
    };
    { Producers p; p.ladder.admission_hold = false;
      blocked("blocked: admission_hold false", p); }
    { Producers p; p.pause_bound = false;  // deadlock also false
      blocked("blocked: neither pause-bound nor deadlock", p); }
    { Producers p; p.ladder.pass_width_cap.reset();
      blocked("blocked: pass-width halving not in publication", p); }
    { Producers p; p.ladder.micro_batch_cap.reset();
      blocked("blocked: micro-batch halving not in publication", p); }
    { Producers p; p.reclaim.attempted = false;
      blocked("blocked: reclaim not attempted", p); }
    { Producers p; p.reclaim.freed_bytes = p.reclaim.requested_bytes;
      p.reclaim.reclaimable_bytes_now = 5;
      blocked("blocked: reclaim delivered in full, more reclaimable", p); }
    { Producers p; p.shed.attempted = false;
      blocked("blocked: no shed step evaluated", p); }
    { Producers p; p.shed.no_sheddable = false;
      p.shed.freed_bytes = cfg.shed_quantum_bytes;  // full step freed
      blocked("blocked: last shed step freed a full quantum", p); }
    { Producers p; p.shed.victims_exhausted = false;
      blocked("blocked: shed victims not exhausted", p); }
    { Producers p; p.window_elapsed = false;
      blocked("blocked: shed re-evaluate window not elapsed", p); }
    { Producers p; p.dtype = KvDtype::kQ8_0;
      blocked("blocked: admission dtype in force is q8_0, not q4_0", p); }
    { Producers p; p.shed.snapshot_sequence = 7;  // not fresher than shed
      blocked("blocked: snapshot not fresh after last shed", p); }
    // Unknown never defaults to exhausted: null producers block.
    { Producers p;
      TrimEvidenceInputs in = p.Inputs(snap);
      in.ladder = nullptr;
      auto e = AssembleTrimExhaustionEvidence(in);
      Check(!e.ladder_publication_available && !e.rung_available,
            "null ladder assembles unavailable");
      Check(DecideTrim(snap, e, ActuationSlot::kTrim, sess, cfg, kNow)
                .status == TrimStatus::kRefusedNotLastResort,
            "blocked: ladder publication unavailable"); }
    { Producers p;
      TrimEvidenceInputs in = p.Inputs(snap);
      in.reclaim = nullptr;
      auto e = AssembleTrimExhaustionEvidence(in);
      Check(DecideTrim(snap, e, ActuationSlot::kTrim, sess, cfg, kNow)
                .status == TrimStatus::kRefusedNotLastResort,
            "blocked: reclaim record unavailable"); }
    { Producers p;
      TrimEvidenceInputs in = p.Inputs(snap);
      in.admission_dtype_in_force = nullptr;
      auto e = AssembleTrimExhaustionEvidence(in);
      Check(DecideTrim(snap, e, ActuationSlot::kTrim, sess, cfg, kNow)
                .status == TrimStatus::kRefusedNotLastResort,
            "blocked: admission dtype unavailable"); }
    { Producers p;
      TrimEvidenceInputs in = p.Inputs(snap);
      in.pause_bound_exceeded = nullptr;
      in.all_paused_deadlock_imminent = nullptr;
      auto e = AssembleTrimExhaustionEvidence(in);
      Check(DecideTrim(snap, e, ActuationSlot::kTrim, sess, cfg, kNow)
                .status == TrimStatus::kRefusedNotLastResort,
            "blocked: pause-bound producer unavailable"); }
    // Deadlock-imminent alone satisfies (b).
    { Producers p; p.pause_bound = false; p.deadlock = true;
      auto e = AssembleTrimExhaustionEvidence(p.Inputs(snap));
      Check(DecideTrim(snap, e, ActuationSlot::kTrim, sess, cfg, kNow)
                .status == TrimStatus::kTrim,
            "all-paused deadlock imminent satisfies relief condition"); }
  }

  // -- 3. Shed record consumed from a real KvShedder step ------------------
  {
    gufo::server::KvShedder shedder(
        gufo::server::ShedConfigFrom(cfg));
    gufo::server::ShedEvaluation eval;
    eval.rung = PressureRung::kShed2;
    eval.evaluated_at = kNow - std::chrono::seconds(6);
    auto result = shedder.ShedOneStep(eval, {});  // no victims at all
    Check(result.executed, "real shedder step executed (zero victims)");
    ShedAttemptRecord rec;
    rec.attempted = result.executed;
    rec.freed_bytes = result.released_bytes;
    rec.no_sheddable = result.outcome != gufo::server::ShedOutcome::kShed;
    rec.victims_exhausted =
        result.outcome == gufo::server::ShedOutcome::kNoVictims;
    rec.snapshot_sequence = 6;
    rec.evaluated_at = eval.evaluated_at;
    Producers p;
    p.shed = rec;
    auto e = AssembleTrimExhaustionEvidence(p.Inputs(snap));
    Check(e.shed_record_available && e.shed_attempted_since_shed2_entry &&
              e.shed_victims_exhausted,
          "shed evidence assembled from KvShedder ShedStepResult");
    Check(DecideTrim(snap, e, ActuationSlot::kTrim, sess, cfg, kNow)
              .status == TrimStatus::kTrim,
          "decision grants on the real shed record");
  }

  // -- 4. Working-set floor -------------------------------------------------
  {
    Producers p;
    auto e = AssembleTrimExhaustionEvidence(p.Inputs(snap));
    TrimSessionView s;
    s.bytes_per_token = 23232;
    s.pinned_tokens = 100;
    s.position_tokens = 20000;
    s.current_turn_tokens = 9000;   // dominates tail and min suffix
    s.uncheckpointed_tail_tokens = 5000;
    s.need_tokens = 1000;
    auto d = DecideTrim(snap, e, ActuationSlot::kTrim, s, cfg, kNow);
    Check(d.floor_tokens == 100 + 9000, "floor = pinned + current turn");
    Check(d.trimmable_tokens == 20000 - 9100,
          "trimmable derived above the floor");
    // need_tokens outranks: floor >= need always.
    s.need_tokens = 15000;
    d = DecideTrim(snap, e, ActuationSlot::kTrim, s, cfg, kNow);
    Check(d.floor_tokens == 15000, "floor >= need_tokens()");
    // Min suffix 8192 binds when turn and tail are smaller.
    s.need_tokens = 0;
    s.current_turn_tokens = 100;
    s.uncheckpointed_tail_tokens = 100;
    d = DecideTrim(snap, e, ActuationSlot::kTrim, s, cfg, kNow);
    Check(d.floor_tokens == 100 + 8192, "floor = pinned + min suffix 8192");
    // Clamp: quantum wants more than trimmable => clamped at trimmable.
    TrimSessionView small;
    small.bytes_per_token = 1;
    small.pinned_tokens = 0;
    small.position_tokens = 8192 + 300;
    small.current_turn_tokens = 0;
    small.uncheckpointed_tail_tokens = 0;
    auto cd = DecideTrim(snap, e, ActuationSlot::kTrim, small, cfg, kNow);
    Check(cd.status == TrimStatus::kTrim && cd.tokens_to_drop == 300,
          "quantum clamped at trimmable (floor outranks quantum)");
    // At the floor: refuse kRefusedAtWorkingSetFloor.
    small.position_tokens = 8192;
    auto fd = DecideTrim(snap, e, ActuationSlot::kTrim, small, cfg, kNow);
    Check(fd.status == TrimStatus::kRefusedAtWorkingSetFloor &&
              fd.tokens_to_drop == 0,
          "session at floor refuses kRefusedAtWorkingSetFloor");
  }

  // -- 5. No-loop ------------------------------------------------------------
  {
    Producers p;
    auto e = AssembleTrimExhaustionEvidence(p.Inputs(snap));
    TrimDecisionGate gate;
    auto d1 = DecideTrimOnce(gate, snap, e, ActuationSlot::kTrim, sess,
                             cfg, kNow);
    Check(d1.status == TrimStatus::kTrim, "first decision on evidence set");
    auto d2 = DecideTrimOnce(gate, snap, e, ActuationSlot::kTrim, sess,
                             cfg, kNow);
    Check(d2.status == TrimStatus::kRefusedNeedsFreshSnapshot,
          "second decision on same snapshot refuses (no-loop)");
    auto fresh = Snap(kT + (3ULL << 30), 8);
    p.shed.snapshot_sequence = 7;
    auto e2 = AssembleTrimExhaustionEvidence(p.Inputs(fresh));
    auto d3 = DecideTrimOnce(gate, fresh, e2, ActuationSlot::kTrim, sess,
                             cfg, kNow);
    Check(d3.status == TrimStatus::kTrim,
          "new snapshot + full re-evaluation re-opens the question");
  }

  // -- 6. Fail-if-silent visibility gate -------------------------------------
  {
    Producers p;
    auto e = AssembleTrimExhaustionEvidence(p.Inputs(snap));
    gufo::server::TrimDecisionEmitter emitter;
    gufo::server::TrimDecisionContext ctx;
    ctx.session_id = 42;
    ctx.request_id = 7;
    ctx.pinned_tokens = 100;
    ctx.reason = "pause_bound_exceeded";
    std::uint64_t decisions_made = 0;
    auto grant = DecideTrim(snap, e, ActuationSlot::kTrim, sess, cfg, kNow);
    ++decisions_made;
    emitter.Emit(snap, grant, ctx);
    auto refusal = DecideTrim(snap, e, ActuationSlot::kShed, sess, cfg,
                              kNow);
    ++decisions_made;
    emitter.Emit(snap, refusal, ctx);
    // THE GATE: decisions without their line fail here, by assertion.
    Check(emitter.log_lines().size() == decisions_made &&
              emitter.AllDecisionsVisible(),
          "every decision/refusal emitted exactly one line");
    const std::string& g = emitter.log_lines()[0];
    Check(g.rfind("event=kv_trim_decision", 0) == 0 &&
              g.find("executed=0") != std::string::npos &&
              g.find("decision=granted") != std::string::npos &&
              g.find("notice_state=no_channel") != std::string::npos &&
              g.find("quantum_bytes=") != std::string::npos,
          "grant line carries the decision shape + notice gap");
    const std::string& r = emitter.log_lines()[1];
    Check(r.find("decision=refused") != std::string::npos &&
              r.find("refusal=no_slot") != std::string::npos,
          "refusal line carries its refusal value");
    bool honest = true;
    for (const auto& line : emitter.log_lines())
      if (line.find("notice_sent") != std::string::npos ||
          line.find("context_trimmed") != std::string::npos ||
          line.find("executed=1") != std::string::npos)
        honest = false;
    Check(honest, "no line claims a sent notice or an executed trim");
    Check(emitter.refusals() == 1, "refusal counter beside the lines");
    // A decision made but NOT emitted is visible as a shortfall: the
    // gate comparison above is exactly what catches it.
    gufo::server::TrimDecisionEmitter silent;
    Check(silent.log_lines().size() != decisions_made,
          "un-emitted decisions leave the emitter short (gate catches)");
  }

  std::cout << (failures == 0 ? "ALL PASS" : "FAILURES") << " failures="
            << failures << "\n";
  return failures == 0 ? 0 : 1;
}
