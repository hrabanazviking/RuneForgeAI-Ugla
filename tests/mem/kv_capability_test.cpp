// KQ-5 per-key KV capability record battery (roadmap section 6.4).
// Pure CPU: proves (a) legacy KvDtypeSupport derivation from the
// record -- a dtype is supported iff its (k=v=dtype) TRUNK key is
// QUALIFIED, no lesser state counts; (b) per-key independence --
// one family QUALIFIED says nothing about another family, another
// context limit, or a split (k != v) stamp; (c) MTP/draft key
// independence -- a qualified draft key never leaks into trunk
// support, and trunk qualification never qualifies the draft key.
// Pass criterion: every Check passes; exit code 0.
#include "src/mem/kv_capability.hpp"

#include <cstdint>
#include <iostream>
#include <string>
#include <unordered_map>

namespace {
int failures = 0;
void Check(bool ok, const std::string& name) {
  std::cout << (ok ? "PASS " : "FAIL ") << name << "\n";
  if (!ok)
    ++failures;
}

using gufo::mem::CapabilityState;
using gufo::mem::KVCapabilityKey;
using gufo::mem::KVCapabilityKeyHash;
using gufo::mem::KvCapabilityRecord;
using gufo::mem::KvDtype;
using gufo::mem::KvExecutionMode;

KVCapabilityKey Prototype(const std::string& family) {
  return KVCapabilityKey{.family = family,
                         .architecture = "state-abi-v1",
                         .kv_dim = 512,
                         .head_dim = 256,
                         .kv_heads = 2,
                         .qualified_context_limit = 32768};
}
}  // namespace

int main() {
  const auto proto_a = Prototype("family-a");
  const auto proto_b = Prototype("family-b");

  // Key equality / hash: identical keys hash equal; every field is
  // part of the identity (a different context limit is a different
  // key -- qualification at 32k says nothing about 128k).
  {
    std::unordered_map<KVCapabilityKey, int, KVCapabilityKeyHash> map;
    map[gufo::mem::TrunkKey(proto_a, KvDtype::kFp16)] = 1;
    Check(map.count(gufo::mem::TrunkKey(proto_a, KvDtype::kFp16)) == 1,
          "key_hash_equal_keys");
    auto longer = proto_a;
    longer.qualified_context_limit = 131072;
    Check(gufo::mem::TrunkKey(longer, KvDtype::kFp16) !=
              gufo::mem::TrunkKey(proto_a, KvDtype::kFp16),
          "key_context_limit_is_identity");
    Check(gufo::mem::MtpKey(proto_a, KvDtype::kFp16) !=
              gufo::mem::TrunkKey(proto_a, KvDtype::kFp16),
          "key_execution_mode_is_identity");
  }

  // Empty record: nothing is qualified, derivation is all-false.
  {
    KvCapabilityRecord record;
    Check(
        !record.Query(gufo::mem::TrunkKey(proto_a, KvDtype::kFp16)).has_value(),
        "absent_key_has_no_state");
    const auto support = gufo::mem::DeriveSupport(record, proto_a);
    Check(!support.fp16 && !support.q8_0 && !support.q4_0,
          "derive_empty_record_all_false");
  }

  // Derivation: only QUALIFIED trunk (k=v) keys count. family-a:
  // fp16 QUALIFIED, q8_0 merely EXPERIMENTAL, q4_0 BLOCKED.
  KvCapabilityRecord record;
  record.Set(gufo::mem::TrunkKey(proto_a, KvDtype::kFp16),
             CapabilityState::kQualified);
  record.Set(gufo::mem::TrunkKey(proto_a, KvDtype::kQ8_0),
             CapabilityState::kExperimental);
  record.Set(gufo::mem::TrunkKey(proto_a, KvDtype::kQ4_0),
             CapabilityState::kBlocked);
  {
    const auto support = gufo::mem::DeriveSupport(record, proto_a);
    Check(support.fp16 && !support.q8_0 && !support.q4_0,
          "derive_only_qualified_counts");
    Check(record.Query(gufo::mem::TrunkKey(proto_a, KvDtype::kQ8_0)) ==
              CapabilityState::kExperimental,
          "query_returns_recorded_state");
  }
  // Moving q8_0 to QUALIFIED flips exactly that one flag.
  record.Set(gufo::mem::TrunkKey(proto_a, KvDtype::kQ8_0),
             CapabilityState::kQualified);
  {
    const auto support = gufo::mem::DeriveSupport(record, proto_a);
    Check(support.fp16 && support.q8_0 && !support.q4_0,
          "derive_follows_state_change");
  }
  // A REGRESSED key stops counting (qualification revoked).
  record.Set(gufo::mem::TrunkKey(proto_a, KvDtype::kQ8_0),
             CapabilityState::kRegressed);
  Check(!gufo::mem::DeriveSupport(record, proto_a).q8_0,
        "derive_regressed_not_supported");

  // Per-key independence: family-b has no entries; family-a's
  // qualification must not leak across the family field.
  {
    const auto support_b = gufo::mem::DeriveSupport(record, proto_b);
    Check(!support_b.fp16 && !support_b.q8_0 && !support_b.q4_0,
          "per_family_independence");
  }
  // Split stamps (k != v) are their own keys: qualifying the split
  // key (q8 K, fp16 V) does not qualify the pure q8_0 trunk key.
  {
    auto split = gufo::mem::TrunkKey(proto_b, KvDtype::kQ8_0);
    split.v_dtype = KvDtype::kFp16;
    record.Set(split, CapabilityState::kQualified);
    Check(!gufo::mem::DeriveSupport(record, proto_b).q8_0,
          "split_stamp_does_not_qualify_pure");
    Check(record.IsQualified(split), "split_stamp_is_its_own_key");
  }
  // Context-limit independence: qualifying family-b fp16 at 32k does
  // not qualify it at 128k.
  {
    record.Set(gufo::mem::TrunkKey(proto_b, KvDtype::kFp16),
               CapabilityState::kQualified);
    auto longer = proto_b;
    longer.qualified_context_limit = 131072;
    Check(gufo::mem::DeriveSupport(record, proto_b).fp16,
          "qualified_at_own_context");
    Check(!gufo::mem::DeriveSupport(record, longer).fp16,
          "context_limit_independence");
  }

  // MTP independence, both directions: a QUALIFIED draft key does
  // not enter trunk derivation, and a QUALIFIED trunk key leaves
  // the draft key exactly as recorded (here: UNIMPLEMENTED, the
  // state KQ-5 seeds for every MTP key).
  {
    KvCapabilityRecord mtp;
    mtp.Set(gufo::mem::MtpKey(proto_a, KvDtype::kQ8_0),
            CapabilityState::kQualified);
    mtp.Set(gufo::mem::MtpKey(proto_a, KvDtype::kFp16),
            CapabilityState::kUnimplemented);
    const auto support = gufo::mem::DeriveSupport(mtp, proto_a);
    Check(!support.q8_0 && !support.fp16, "mtp_never_leaks_into_trunk");
    mtp.Set(gufo::mem::TrunkKey(proto_a, KvDtype::kFp16),
            CapabilityState::kQualified);
    Check(gufo::mem::DeriveSupport(mtp, proto_a).fp16,
          "trunk_qualifies_independently");
    Check(mtp.Query(gufo::mem::MtpKey(proto_a, KvDtype::kFp16)) ==
              CapabilityState::kUnimplemented,
          "trunk_does_not_qualify_mtp");
    Check(gufo::mem::MtpKey(proto_a, KvDtype::kFp16).execution_mode ==
              KvExecutionMode::kMtpDraft,
          "mtp_key_shape");
  }

  std::cout << (failures == 0 ? "ALL PASS\n" : "FAILURES\n");
  return failures == 0 ? 0 : 1;
}
