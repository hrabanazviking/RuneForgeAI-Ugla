// KV-08 scheduler wiring battery (W19 section KV-08 own battery).
//
// Policy clauses under test, pre-registered before the first run:
//  1. Slot exclusivity: a cap change and a shed never coincide in a
//     turn -- when the ladder publication's caps change, the turn is
//     a cap slot and the shed executor is NOT called.
//  2. Entry-turn cap-only: the turn that enters SHED_1/SHED_2 never
//     sheds; shed becomes eligible the NEXT turn.
//  3. Deadline behaviour under a fake clock: frozen clock => no
//     second shed ever; a 1 h jump => at most one step per evaluation.
//  4. Idle-branch evaluation: EvaluateTurn is the same entry point the
//     idle branch calls; a due evaluation while "idle" sheds.
//  5. Stale snapshot => no shed, and event=governor_snapshot_stale is
//     emitted once per episode (not per turn).
//  6. Knob unset (null provider) => wiring inactive: no executor
//     calls, no log lines, counters all zero.
//  7. Provider unavailable (no live feed in this lineage) => same.
//  8. Escalation token: one shed step at WATCH/NORMAL via
//     RequestEscalationShed; a non-executed step is a counted refusal
//     with the shedder's own semantics.
//  9. KV-07 producers: an executed step at SHED_2 fills the
//     shed-attempt-since-SHED_2-entry record; NoteAdmissionDtype
//     publishes the dtype in force (absent before the first note).
// Fixture: synthetic publications through the injection seam (W12
// precedent) and a counting fake executor; steady_clock time points
// are constructed, never slept on. No GPU, no world reads.
#include <chrono>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>

#include "src/cli/serve/kv_scheduler_wiring.hpp"

namespace {
using namespace gufo::server;
using namespace std::chrono;
using gufo::mem::KvDtype;
using gufo::mem::MemoryGovernorConfig;
using gufo::mem::PressureRung;

int failures = 0;
void Check(bool ok, const std::string& what) {
  std::cout << (ok ? "PASS " : "FAIL ") << what << '\n';
  if (!ok) ++failures;
}

struct FakeProvider : GovernorSnapshotProvider {
  GovernorPublication pub;
  [[nodiscard]] GovernorPublication Latest() override { return pub; }
};

struct FakeExecutor {
  int calls = 0;
  bool executed = true;
  std::uint64_t released = 1ull << 30;
  bool last_escalation = false;
  KvShedExecution Run(PressureRung, steady_clock::time_point, bool esc) {
    ++calls;
    last_escalation = esc;
    KvShedExecution out;
    out.executed = executed;
    out.released_bytes = executed ? released : 0;
    out.no_sheddable = false;
    out.victims_exhausted = false;
    return out;
  }
};

GovernorPublication Pub(std::uint64_t seq, PressureRung rung,
                        steady_clock::time_point at,
                        std::uint32_t pass_cap = 0, bool caps = false) {
  GovernorPublication p;
  p.available = true;
  p.snapshot.sequence = seq;
  p.snapshot.sampled_at = at;
  p.snapshot.target_t_bytes = 100;
  p.snapshot.hard_stop_s_bytes = 1000;
  p.ladder.rung = rung;
  p.ladder.snapshot_sequence = seq;
  if (caps) p.ladder.pass_width_cap = pass_cap;
  return p;
}

}  // namespace

int main() {
  const auto t0 = steady_clock::time_point{} + seconds(100000);
  MemoryGovernorConfig cfg;  // stale 1000 ms, re-evaluate 5000 ms

  // Case 6: knob unset.
  {
    FakeExecutor ex;
    KvSchedulerWiring w(cfg, nullptr,
                        [&](auto r, auto n, bool e) { return ex.Run(r, n, e); });
    Check(!w.configured(), "knob-unset wiring is unconfigured");
    const auto r = w.EvaluateTurn(t0);
    Check(r.action == KvTurnAction::kInactive && ex.calls == 0 &&
              w.log_lines().empty() && w.counters().shed_steps == 0,
          "knob-unset: zero behaviour change");
  }
  // Case 7: provider unavailable.
  {
    auto prov = std::make_shared<FakeProvider>();  // available=false
    FakeExecutor ex;
    KvSchedulerWiring w(cfg, prov,
                        [&](auto r, auto n, bool e) { return ex.Run(r, n, e); });
    const auto r = w.EvaluateTurn(t0);
    Check(r.action == KvTurnAction::kNone && ex.calls == 0 &&
              w.log_lines().empty(),
          "provider unavailable: no shed, no log lines");
  }
  // Cases 1+2+3+4: entry cap-only, cap-change slot, deadline, idle.
  {
    auto prov = std::make_shared<FakeProvider>();
    FakeExecutor ex;
    KvSchedulerWiring w(cfg, prov,
                        [&](auto r, auto n, bool e) { return ex.Run(r, n, e); });
    prov->pub = Pub(1, PressureRung::kShed1, t0, 256, true);
    auto r = w.EvaluateTurn(t0);
    Check(r.action == KvTurnAction::kCapSlot && ex.calls == 0,
          "entry turn is cap-only (no shed)");
    prov->pub = Pub(2, PressureRung::kShed1, t0 + milliseconds(10), 256, true);
    r = w.EvaluateTurn(t0 + milliseconds(10));
    Check(r.action == KvTurnAction::kShedExecuted && ex.calls == 1,
          "turn after entry sheds once");
    Check(w.counters().shed_steps == 1 &&
              w.counters().shed_bytes == (1ull << 30),
          "decision counters record the step");
    // A cap change on a later turn takes the slot: no shed that turn.
    prov->pub = Pub(3, PressureRung::kShed1, t0 + seconds(6), 128, true);
    r = w.EvaluateTurn(t0 + seconds(6));
    Check(r.action == KvTurnAction::kCapSlot && ex.calls == 1,
          "cap-change turn: shed never coincides");
    // Frozen clock (deadline armed at the +6s turn's next step window
    // is irrelevant -- no step ran there; freeze at a shed turn):
    prov->pub = Pub(4, PressureRung::kShed1, t0 + seconds(7), 128, true);
    r = w.EvaluateTurn(t0 + seconds(7));
    Check(ex.calls == 2, "first shed after cap slot executes");
    prov->pub = Pub(5, PressureRung::kShed1, t0 + seconds(7), 128, true);
    r = w.EvaluateTurn(t0 + seconds(7));
    Check(ex.calls == 2 && r.action == KvTurnAction::kNone,
          "frozen clock: no second shed ever");
    prov->pub = Pub(6, PressureRung::kShed1, t0 + hours(1), 128, true);
    r = w.EvaluateTurn(t0 + hours(1));
    Check(ex.calls == 3 && r.action == KvTurnAction::kShedExecuted,
          "1h jump: at most one step per evaluation");
    // Idle-branch evaluation is the same entry point: due + idle sheds.
    prov->pub = Pub(7, PressureRung::kShed1, t0 + hours(2), 128, true);
    r = w.EvaluateTurn(t0 + hours(2));  // the idle branch calls this
    Check(ex.calls == 4, "idle-branch evaluation sheds when due");
  }
  // Case 5: staleness, once per episode.
  {
    auto prov = std::make_shared<FakeProvider>();
    FakeExecutor ex;
    KvSchedulerWiring w(cfg, prov,
                        [&](auto r, auto n, bool e) { return ex.Run(r, n, e); });
    prov->pub = Pub(1, PressureRung::kShed1, t0, 256, true);
    w.EvaluateTurn(t0);  // entry turn, cap slot, no shed
    prov->pub = Pub(2, PressureRung::kShed1, t0, 256, true);
    auto r = w.EvaluateTurn(t0 + seconds(10));  // sampled_at = t0: stale
    Check(r.stale && ex.calls == 0, "stale snapshot: no shed");
    w.EvaluateTurn(t0 + seconds(10) + milliseconds(100));
    Check(w.log_lines().size() == 1 &&
              w.log_lines()[0].find("event=governor_snapshot_stale") == 0,
          "stale event once per episode");
    prov->pub = Pub(3, PressureRung::kShed1, t0 + seconds(30), 256, true);
    w.EvaluateTurn(t0 + seconds(30));  // fresh: episode ends
    prov->pub = Pub(4, PressureRung::kShed1, t0 + seconds(30), 256, true);
    w.EvaluateTurn(t0 + seconds(40));  // stale again: new episode
    Check(w.log_lines().size() == 2, "second stale episode logs again");
  }
  // Case 8+9: escalation + KV-07 producers.
  {
    auto prov = std::make_shared<FakeProvider>();
    FakeExecutor ex;
    KvSchedulerWiring w(cfg, prov,
                        [&](auto r, auto n, bool e) { return ex.Run(r, n, e); });
    Check(!w.dtype_in_force().has_value(),
          "dtype in force absent before first admission");
    prov->pub = Pub(1, PressureRung::kWatch, t0);
    w.EvaluateTurn(t0);  // entry turn at WATCH
    Check(w.RequestEscalationShed(t0 + milliseconds(10)) &&
              ex.calls == 1 && ex.last_escalation,
          "escalation token: one step at WATCH");
    ex.executed = false;  // shedder refuses (its own deadline)
    Check(!w.RequestEscalationShed(t0 + milliseconds(20)) &&
              w.counters().shed_refusals == 1,
          "escalation refusal: same semantics, counted");
    ex.executed = true;
    prov->pub = Pub(2, PressureRung::kShed2, t0 + seconds(11));
    w.EvaluateTurn(t0 + milliseconds(30));  // SHED_2 entry (cap slot)
    Check(!w.shed_attempt_since_shed2_entry().attempted,
          "no shed attempted yet since SHED_2 entry");
    prov->pub = Pub(3, PressureRung::kShed2, t0 + seconds(11) + milliseconds(10));
    const auto r = w.EvaluateTurn(t0 + seconds(11) + milliseconds(10));
    Check(r.action == KvTurnAction::kShedExecuted &&
              w.shed_attempt_since_shed2_entry().attempted &&
              w.shed_attempt_since_shed2_entry().snapshot_sequence == 3,
          "SHED_2 shed fills the KV-07 attempt record");
    w.NoteAdmissionDtype(KvDtype::kQ4_0);
    Check(w.dtype_in_force() == KvDtype::kQ4_0,
          "dtype in force publishes the stamped dtype");
  }
  std::cout << (failures == 0 ? "ALL PASS" : "FAILURES") << '\n';
  return failures == 0 ? 0 : 1;
}
