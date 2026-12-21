// D3 retirement ack: initiation charges pending, only free/fence ack credits.
#include "src/mem/retirement_ack.hpp"

#include <cassert>
#include <cstdint>

#include "src/mem/pressure_governor.hpp"
namespace {
using namespace gufo::mem;
constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;
using Clock = std::chrono::steady_clock;
HeadroomSnapshot Snap(std::uint64_t seq, std::uint64_t T, std::uint64_t u,
                      Clock::time_point at) {
  HeadroomSnapshot s;
  s.sequence = seq;
  s.sampled_at = at;
  s.target_t_bytes = T;
  s.usage_bytes = u;
  return s;
}
void PendingChargedUntilAck() {
  RetirementAckLedger l;
  auto tok = l.BeginRetirement(34 * kGiB, 7);
  assert(tok.valid());
  auto c = l.Counters();
  assert(c.pending_retirement_bytes == 34 * kGiB &&
         c.acknowledged_credit_bytes == 0 && c.pending_count == 1);
  assert(!l.GenerationRetirementConfirmed(7));
  // non-sources never ack
  for (auto src : {RetirementAckSource::kEvictionIntent,
                   RetirementAckSource::kSessionTtlExpiry,
                   RetirementAckSource::kEndpointTimeout,
                   RetirementAckSource::kCancellation}) {
    auto r = l.Acknowledge(tok, src);
    assert(!r.acked() &&
           r.status == RetirementAckStatus::kRefusedNonCreditingSource);
  }
  c = l.Counters();
  assert(c.pending_retirement_bytes == 34 * kGiB &&
         c.acknowledged_credit_bytes == 0 && c.refused_ack_count == 4);
  auto r = l.Acknowledge(tok, RetirementAckSource::kFreeSuccess);
  assert(r.acked() && r.credited_bytes == 34 * kGiB);
  c = l.Counters();
  assert(c.pending_retirement_bytes == 0 &&
         c.acknowledged_credit_bytes == 34 * kGiB && c.acknowledged_count == 1);
  assert(l.GenerationRetirementConfirmed(7));
  // duplicate credits nothing
  auto d = l.Acknowledge(tok, RetirementAckSource::kFenceSuccess);
  assert(!d.acked() && d.status == RetirementAckStatus::kRefusedDuplicate);
  assert(l.Counters().acknowledged_credit_bytes == 34 * kGiB);
}
void StaleAndUnknownRefused() {
  RetirementAckLedger l;
  auto tok = l.BeginRetirement(8 * kGiB, 3);
  RetirementToken stale = tok;
  stale.generation = 2;
  auto r = l.Acknowledge(stale, RetirementAckSource::kFreeSuccess);
  assert(!r.acked() &&
         r.status == RetirementAckStatus::kRefusedStaleGeneration);
  assert(l.Counters().pending_retirement_bytes == 8 * kGiB);
  RetirementToken unk{999, 3, 8 * kGiB};
  assert(!l.Acknowledge(unk, RetirementAckSource::kFreeSuccess).acked());
  RetirementToken wrong = tok;
  wrong.bytes = 1;
  assert(l.Acknowledge(wrong, RetirementAckSource::kFreeSuccess).status ==
         RetirementAckStatus::kRefusedBytesMismatch);
  // generation isolation: acking gen3 does not confirm gen4
  auto t4 = l.BeginRetirement(8 * kGiB, 4);
  assert(l.Acknowledge(tok, RetirementAckSource::kFenceSuccess).acked());
  assert(l.GenerationRetirementConfirmed(3));
  assert(!l.GenerationRetirementConfirmed(4));
  assert(l.PendingBytesForGeneration(4) == 8 * kGiB);
  (void)t4;
}
void GovernorDrivesD2Flag() {
  PressureGovernor gov;
  const auto t0 = Clock::time_point{} + std::chrono::seconds(1000);
  gov.Evaluate(Snap(1, 100 * kGiB, 30 * kGiB, t0), t0);
  PhaseForecastInputs in;
  in.incremental_device_weights_bytes = 30 * kGiB;
  in.kv_reservation_bytes = 4 * kGiB;
  in.old_generation_weights_bytes = 28 * kGiB;
  in.old_generation_caches_bytes = 6 * kGiB;
  // headroom 70 GiB: unconfirmed peak 68 fits? 30+4+34=68 <=70 admits but
  // charged reported; use tighter T to prove drop: evaluate T=100 usage 40 ->
  // headroom 60, 68 refuses, 34 admits after ack
  gov.Evaluate(Snap(2, 100 * kGiB, 40 * kGiB, t0), t0);
  auto before = gov.CheckPhaseAdmissionForGeneration(in, 9, true, t0);
  assert(!before.admitted() &&
         before.old_generation_charged_bytes == 34 * kGiB);
  auto tok = gov.BeginRetirement(34 * kGiB, 9);
  assert(gov.RetirementAccounting().pending_retirement_bytes == 34 * kGiB);
  assert(!gov.CheckPhaseAdmissionForGeneration(in, 9, true, t0).admitted());
  assert(gov.AcknowledgeRetirement(tok, RetirementAckSource::kCancellation)
             .status == RetirementAckStatus::kRefusedNonCreditingSource);
  assert(!gov.CheckPhaseAdmissionForGeneration(in, 9, true, t0).admitted());
  assert(gov.AcknowledgeRetirement(tok, RetirementAckSource::kFenceSuccess)
             .acked());
  auto after = gov.CheckPhaseAdmissionForGeneration(in, 9, true, t0);
  assert(after.admitted() && after.old_generation_charged_bytes == 0);
  auto c = gov.RetirementAccounting();
  assert(c.pending_retirement_bytes == 0 &&
         c.acknowledged_credit_bytes == 34 * kGiB);
}
}  // namespace
int main() {
  PendingChargedUntilAck();
  StaleAndUnknownRefused();
  GovernorDrivesD2Flag();
  return 0;
}
