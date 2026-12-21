#ifndef GUFO_MEM_RETIREMENT_ACK_HPP_
#define GUFO_MEM_RETIREMENT_ACK_HPP_

// Retirement acknowledgement (Strix study, slice D3, 2026-12-21).
// CONTRACT (study s1 + Ugla dossier item 3, verbatim obligations):
//  "Credit retirement only on successful free/fence, not eviction
//   intent, session TTL, or endpoint timeout"; "Pending free:
//   Submitted or queued for retirement; fence not complete. Still
//   charged. Never treat cancellation as free memory"; "Disposable
//   cache: Credit only after reclaim acknowledgement".
// NON-SOURCES (never produce an ack, never credit): eviction intent,
// session TTL expiry, endpoint timeout, cancellation. They are named
// as RetirementAckSource values so a caller cannot silently map them
// onto success: Acknowledge() refuses them by value.
// KEYING (MimirAlloc C1/C4 shape): every retirement is keyed by
// (retirement_id, generation, bytes). retirement_id is ledger-issued,
// monotonic from 1 (0 = invalid). An ack must present the exact token
// issued at initiation; a duplicate ack credits nothing further, a
// token whose generation/bytes do not match the ledger entry is a
// stale/forged ack and is refused, and an ack for one generation can
// never credit another generation's bytes.
// COUNTERS: pending_retirement_bytes (still charged) and
// acknowledged_credit_bytes (credited, cumulative) are distinct and
// never blur: Begin adds to pending only; a successful ack moves
// exactly the token bytes from pending to acknowledged, exactly once.
// CALLER HOOK: retirements whose actual free happens outside src/mem
// (e.g. KvShedder / ComponentTextCache::ReclaimState in cli/serve)
// must call Acknowledge(token, kFreeSuccess) ONLY after that free has
// actually succeeded (ReclaimState returned true), or
// Acknowledge(token, kFenceSuccess) after the fence completes. This
// header never fakes the signal from inside.
#include <cstdint>
#include <string_view>
#include <vector>
namespace gufo::mem {
enum class RetirementAckSource {
  kFreeSuccess,
  kFenceSuccess,
  kEvictionIntent,
  kSessionTtlExpiry,
  kEndpointTimeout,
  kCancellation
};
[[nodiscard]] constexpr bool IsCreditingRetirementSource(
    RetirementAckSource s) noexcept {
  return s == RetirementAckSource::kFreeSuccess ||
         s == RetirementAckSource::kFenceSuccess;
}
[[nodiscard]] constexpr std::string_view RetirementAckSourceName(
    RetirementAckSource s) noexcept {
  switch (s) {
    case RetirementAckSource::kFreeSuccess:
      return "free_success";
    case RetirementAckSource::kFenceSuccess:
      return "fence_success";
    case RetirementAckSource::kEvictionIntent:
      return "eviction_intent";
    case RetirementAckSource::kSessionTtlExpiry:
      return "session_ttl_expiry";
    case RetirementAckSource::kEndpointTimeout:
      return "endpoint_timeout";
    case RetirementAckSource::kCancellation:
      return "cancellation";
  }
  return "unknown";
}
struct RetirementToken {
  std::uint64_t retirement_id = 0;
  std::uint64_t generation = 0;
  std::uint64_t bytes = 0;
  [[nodiscard]] bool valid() const noexcept {
    return retirement_id != 0 && bytes != 0;
  }
};
enum class RetirementAckStatus {
  kAcked,
  kRefusedNonCreditingSource,
  kRefusedDuplicate,
  kRefusedStaleGeneration,
  kRefusedUnknownRetirement,
  kRefusedBytesMismatch
};
[[nodiscard]] constexpr std::string_view RetirementAckStatusName(
    RetirementAckStatus s) noexcept {
  switch (s) {
    case RetirementAckStatus::kAcked:
      return "retirement_acked";
    case RetirementAckStatus::kRefusedNonCreditingSource:
      return "retirement_ack_refused_non_crediting_source";
    case RetirementAckStatus::kRefusedDuplicate:
      return "retirement_ack_refused_duplicate";
    case RetirementAckStatus::kRefusedStaleGeneration:
      return "retirement_ack_refused_stale_generation";
    case RetirementAckStatus::kRefusedUnknownRetirement:
      return "retirement_ack_refused_unknown";
    case RetirementAckStatus::kRefusedBytesMismatch:
      return "retirement_ack_refused_bytes_mismatch";
  }
  return "retirement_ack_unknown";
}
struct RetirementAckResult {
  RetirementAckStatus status = RetirementAckStatus::kRefusedUnknownRetirement;
  std::uint64_t credited_bytes = 0;
  [[nodiscard]] bool acked() const noexcept {
    return status == RetirementAckStatus::kAcked;
  }
  [[nodiscard]] std::string_view reason() const noexcept {
    return RetirementAckStatusName(status);
  }
};
struct RetirementCounters {
  std::uint64_t pending_retirement_bytes = 0;
  std::uint64_t acknowledged_credit_bytes = 0;
  std::uint64_t pending_count = 0;
  std::uint64_t acknowledged_count = 0;
  std::uint64_t refused_ack_count = 0;
};
class RetirementAckLedger {
public:
  [[nodiscard]] RetirementToken BeginRetirement(
      std::uint64_t bytes, std::uint64_t generation) noexcept {
    if (bytes == 0)
      return {};
    RetirementToken t;
    t.retirement_id = next_id_++;
    t.generation = generation;
    t.bytes = bytes;
    entries_.push_back(Entry{t, false});
    pending_bytes_ += bytes;
    ++pending_count_;
    return t;
  }
  RetirementAckResult Acknowledge(const RetirementToken& token,
                                  RetirementAckSource source) noexcept {
    if (!IsCreditingRetirementSource(source)) {
      ++refused_;
      return {RetirementAckStatus::kRefusedNonCreditingSource, 0};
    }
    for (auto& e : entries_) {
      if (e.token.retirement_id != token.retirement_id)
        continue;
      if (e.token.generation != token.generation) {
        ++refused_;
        return {RetirementAckStatus::kRefusedStaleGeneration, 0};
      }
      if (e.token.bytes != token.bytes) {
        ++refused_;
        return {RetirementAckStatus::kRefusedBytesMismatch, 0};
      }
      if (e.acked) {
        ++refused_;
        return {RetirementAckStatus::kRefusedDuplicate, 0};
      }
      e.acked = true;
      pending_bytes_ -= e.token.bytes;
      --pending_count_;
      acked_bytes_ += e.token.bytes;
      ++acked_count_;
      return {RetirementAckStatus::kAcked, e.token.bytes};
    }
    ++refused_;
    return {RetirementAckStatus::kRefusedUnknownRetirement, 0};
  }
  [[nodiscard]] RetirementCounters Counters() const noexcept {
    return {pending_bytes_, acked_bytes_, pending_count_, acked_count_,
            refused_};
  }
  [[nodiscard]] std::uint64_t PendingBytesForGeneration(
      std::uint64_t g) const noexcept {
    std::uint64_t s = 0;
    for (auto& e : entries_)
      if (!e.acked && e.token.generation == g)
        s += e.token.bytes;
    return s;
  }
  [[nodiscard]] std::uint64_t AckedBytesForGeneration(
      std::uint64_t g) const noexcept {
    std::uint64_t s = 0;
    for (auto& e : entries_)
      if (e.acked && e.token.generation == g)
        s += e.token.bytes;
    return s;
  }
  [[nodiscard]] bool GenerationRetirementConfirmed(
      std::uint64_t g) const noexcept {
    bool any = false;
    for (auto& e : entries_) {
      if (e.token.generation != g)
        continue;
      any = true;
      if (!e.acked)
        return false;
    }
    return any;
  }

private:
  struct Entry {
    RetirementToken token;
    bool acked;
  };
  std::vector<Entry> entries_;
  std::uint64_t next_id_ = 1;
  std::uint64_t pending_bytes_ = 0;
  std::uint64_t acked_bytes_ = 0;
  std::uint64_t pending_count_ = 0;
  std::uint64_t acked_count_ = 0;
  std::uint64_t refused_ = 0;
};
}  // namespace gufo::mem
#endif
