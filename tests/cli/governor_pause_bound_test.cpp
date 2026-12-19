// MC4-W16: bounded pause-wait tests (P6 first step; W8 design s6, W9 recon).
//
// STATUS: CONTRACT TEST -- NOT registered in CMake yet. Verified on disk
// 2026-12-19 ~00:05 EST: MC4-W13 (bounded pause-wait impl) had produced
// no code -- its worktree ~/src/gufo-mc4-w13-pausewait was clean at
// f8f66f7a and no yrsa/mc4-* branch existed on fork (git ls-remote).
//
// WHY THESE CASES DRIVE A PREDICATE, NOT THE SCHEDULER: W7-testinfra s2
// established there is NO fake-clock seam in the scheduler today --
// text_generation_scheduler.hpp:79 hard-aliases
// Clock = std::chrono::steady_clock, and the scheduler test's fakes
// (FakeControl/FakeState/FakeRunner) live inside the single TU
// text_generation_scheduler_test.cpp. The bound decision itself,
// however, is a pure function of (wait_start, now, bound), and W8 s8
// sanctions policy-struct millisecond fields as the test pattern. The
// cases below therefore drive the decision through time_points built
// from a fixed epoch -- a fake clock at the deepest seam that can exist
// before W13 lands -- against this PROPOSED SEAM, which W13 is asked to
// provide in text_generation_scheduler.hpp (or an equivalent pure
// helper; adjust the include/name here in one edit when W13 lands):
//
//   bool StateWaitBoundExceeded(std::chrono::steady_clock::time_point
//                                   wait_start,
//                               std::chrono::steady_clock::time_point now,
//                               std::chrono::milliseconds bound) noexcept;
//   // bound == 0 => disabled => always false. Expiry is >= bound
//   // (W9 s5). wait_start accumulates from the FIRST pause (W9 s1).
//
// ESCALATION-ORDER CASES (scheduler level) are specified in the comment
// block at the bottom with their exact assertions; they enable when W13
// exposes the paused-scan hook. They are NOT compiled and NOT claimed
// as run. Escalation order (W8 s6, binding): (1) re-extend once via
// ExtendState/ReclaimState; (2) lossless tail trim of all sessions
// (ReclaimState step 1); (3) drop idle frontiers cheapest-first
// (ReclaimState step 2) -- steps 2-3 issued as ONE ShedStep carrying
// MC4's pause-wait escalation token; (4) honest retryable failure:
// youngest paused request shed via PreemptForState semantics
// (kMemoryPressure, HTTP 503, Retry-After: 1). Trimming the victim to
// its last checkpoint is explicitly NOT a step (W9 s3).
//
// GAP (W8 open question Q8): the escalation token's shape is UNSETTLED
// (bool on the call vs distinct entry point; W8 notes a forgeable plain
// bool in a public header is suspect). Per coordinator instruction this
// file tests the BEHAVIOUR (a shed step is requestable at kNormal/
// kWatch only under the token) only in specification form below, and
// records the unsettled shape as a gap -- it does not invent one.

#include <cassert>
#include <chrono>
#include <cstdio>

#include "src/cli/serve/text_generation_scheduler.hpp"  // proposed seam (W13)

namespace {
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
int failures = 0;
void Expect(bool ok, const char* what) {
  if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++failures; }
}
// The fake clock: every instant is the epoch plus a scripted offset.
Clock::time_point At(std::chrono::milliseconds offset) {
  return Clock::time_point{} + offset;
}

void PastBoundEscalates() {
  // Paused at t=1000 ms, bound 30000 ms (W8 default max_state_wait):
  // at t=31001 ms the wait is past the bound.
  Expect(gufo::server::StateWaitBoundExceeded(At(1000ms), At(31001ms), 30000ms),
         "wait past max_state_wait exceeds the bound");
  Expect(gufo::server::StateWaitBoundExceeded(At(1000ms), At(31000ms), 30000ms),
         "wait exactly at the bound exceeds it (>=, W9 s5)");
}

void ResumedBeforeBoundUntouched() {
  Expect(!gufo::server::StateWaitBoundExceeded(At(1000ms), At(30999ms), 30000ms),
         "1 ms before the bound: not exceeded");
  Expect(!gufo::server::StateWaitBoundExceeded(At(1000ms), At(1000ms), 30000ms),
         "zero wait: not exceeded");
}

void BoundZeroDisables() {
  // House convention (W8 s6): bound 0 = disabled when no budget knob
  // policy default applies -- an unbounded wait is then today's
  // behaviour, never an instant escalation.
  Expect(!gufo::server::StateWaitBoundExceeded(At(0ms), At(3600000ms), 0ms),
         "bound 0 disables the check even after an hour");
}

void WaitAccumulatesFromFirstPause() {
  // A request that fails re-extension keeps its ORIGINAL
  // memory_wait_start (W9 s1): two 20 s pauses under a 30 s bound
  // exceed it, even though neither pause alone does.
  Expect(gufo::server::StateWaitBoundExceeded(At(0ms), At(40000ms), 30000ms),
         "accumulated wait from first pause exceeds the bound");
}
}  // namespace

int main() {
  PastBoundEscalates();
  ResumedBeforeBoundUntouched();
  BoundZeroDisables();
  WaitAccumulatesFromFirstPause();
  if (failures != 0) { std::fprintf(stderr, "%d expectation(s) failed\n", failures); return 1; }
  std::printf("governor_pause_bound_test: all expectations passed\n");
  return 0;
}

// ---------------------------------------------------------------------
// SCHEDULER-LEVEL CASES -- SPECIFICATION ONLY (not compiled, not run).
// Enable inside text_generation_scheduler_test.cpp's fakes (or a W13
// hook) when the bound lands. Exact assertions:
//
// S1 Past-bound escalation sheds with a retryable failure:
//    Two shared-state requests (FakeControl pattern of
//    TestSharedStatePausesThenPreempts); the younger pauses and stays
//    paused past max_state_wait with no trim available (ReclaimState
//    can free nothing). Assert: the shed request completes with
//    TextGenerationErrorCode::kMemoryPressure, retryable() == true
//    (HTTP 503 surface), state_preemptions increments by 1, and the
//    older request is UNAFFECTED (still decoding / completes).
// S2 Shed attempt precedes failure: same setup but an idle session's
//    frontier IS droppable; at bound expiry the frontier drop frees
//    enough for extension. Assert: the paused request RESUMES
//    (state_resumed logged), no request fails, no preemption counted.
// S3 Resumed before the bound is untouched: pressure clears at
//    bound - epsilon. Assert: request completes normally, zero
//    state_wait_bounds increments, zero preemptions attributable.
// S4 All-paused deadlock still preempts youngest as today: ALL
//    running requests paused (the sched:2600-2605 path). Assert the
//    existing behaviour is unchanged: youngest (max id) preempted
//    immediately -- NOT after max_state_wait -- with kMemoryPressure.
// S5 Exactly one bound line per escalation: capture the "memory"
//    component log during S1 and S2. Assert exactly ONE line matching
//    event=state_wait_bound_exceeded for the escalated request id,
//    with fields in LogStateWait order and action=preempted (S1, Warn)
//    / action=reclaimed (S2, Info), bound_ms == max_state_wait, and
//    victim_request present iff action=preempted (W8 s6 format).
// S6 Escalation token behaviour (Q8 -- shape UNSETTLED, gap recorded):
//    at rung kNormal/kWatch, a ShedStep WITHOUT MC4's token is refused
//    (MC6 kRefusedWrongRung semantics); WITH the token, exactly one
//    shed step is requestable for the bound-expired request. The call
//    shape is asserted only after W8 Q8 is answered; no shape is
//    assumed here.
// ---------------------------------------------------------------------
