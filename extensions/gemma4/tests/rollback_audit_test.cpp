// F16-110: speculative state rollback audit — the audit table's gate and
// the sparse-index audit check, with fault injection.
//
// Three legs:
//  1. The audit table as filed: every family that engages speculation in
//     this tree passes the audit gate (no kMissing cell); llama's row is
//     kRefused (it refuses at its own load surface); loom's row is
//     kDelegated (package-internal, the record's named gap — counted as
//     neither covered nor missing).
//  2. Fault injection on the table: corrupting ONE state type of a
//     covered family to kMissing makes the audit gate refuse speculation
//     loudly, naming the family and the corrupted state type.
//  3. Fault injection on the live sparse index: a prompt-lookup index
//     built by correct speculative rollback (only committed tokens are
//     ever indexed) passes AuditLookupIndex; an index corrupted by one
//     rejected draft token — the exact leak a broken rollback would
//     produce — is caught by the audit's checks.
#include "rollback_audit.hpp"

#include <cstdint>
#include <string>
#include <vector>

#include "tests/check.hpp"

namespace g4 = gufo::models::gemma4;
namespace audit = g4::rollback_audit;
using gemma4_test::Require;

namespace {

const audit::FamilyCoverage* FindRow(const char* family) {
  for (const auto& row : audit::kRollbackAudit) {
    if (std::string(row.family) == family) return &row;
  }
  return nullptr;
}

void CheckTable() {
  for (const auto& row : audit::kRollbackAudit) {
    if (std::string(row.family) == "loom") continue;  // delegated, leg 1c
    Require(!audit::SpeculationRefusal(row).has_value(),
            std::string("audit gate refuses covered family ") + row.family);
  }
  const auto* llama = FindRow("llama");
  Require(llama != nullptr, "llama row present");
  for (const auto state : llama->states) {
    Require(state == audit::Coverage::kRefused, "llama row is kRefused");
  }
  const auto* loom = FindRow("loom");
  Require(loom != nullptr, "loom row present");
  for (const auto state : loom->states) {
    Require(state == audit::Coverage::kDelegated, "loom row is kDelegated");
  }
  Require(!audit::SpeculationRefusal(*loom).has_value(),
          "delegated is a named gap, not a proven kMissing");
}

void CheckTableFaultInjection() {
  const auto* gemma4 = FindRow("gemma4");
  Require(gemma4 != nullptr, "gemma4 row present");
  // Corrupt one state type: the sparse index.
  audit::FamilyCoverage corrupted = *gemma4;
  corrupted.states[static_cast<std::size_t>(audit::StateType::kSparseIndex)] =
      audit::Coverage::kMissing;
  const auto refusal = audit::SpeculationRefusal(corrupted);
  Require(refusal.has_value(), "corrupted row must be refused");
  Require(refusal->find("gemma4") != std::string::npos,
          "refusal names the family");
  Require(refusal->find("sparse index") != std::string::npos,
          "refusal names the corrupted state type");
  // And a second corruption point: recurrent state on the hybrid family.
  const auto* qwen38 = FindRow("qwen38_flash_next");
  Require(qwen38 != nullptr, "qwen38 row present");
  audit::FamilyCoverage corrupted38 = *qwen38;
  corrupted38.states[static_cast<std::size_t>(
      audit::StateType::kRecurrentState)] = audit::Coverage::kMissing;
  const auto refusal38 = audit::SpeculationRefusal(corrupted38);
  Require(refusal38.has_value() &&
              refusal38->find("recurrent state") != std::string::npos,
          "refusal names the corrupted recurrent state");
}

// A committed history with a 16-token phrase stated twice, and a probe
// tail that continues it a third time: the lookup must find the phrase.
std::vector<std::int32_t> CommittedHistory() {
  std::vector<std::int32_t> tokens;
  for (int rep = 0; rep < 2; ++rep) {
    for (std::int32_t t = 40; t < 56; ++t) tokens.push_back(t);
  }
  return tokens;
}

void CheckLookupIndex() {
  const std::vector<std::int32_t> committed = CommittedHistory();
  const std::vector<std::int32_t> probe{40, 41, 42, 43, 44, 45,
                                        46, 47, 48, 49, 50, 51};
  using Lookup = g4::lookup::PromptLookup<>;

  // Correct speculative rollback: drafts are proposed from the committed
  // history plus the uncommitted tail, verified, and only the committed
  // tokens are ever indexed. The index passes the audit.
  Lookup sound;
  sound.BeginRequest();
  sound.Extend(committed);
  const auto match = sound.Find(committed, probe);
  Require(match.length >= Lookup::kMinMatch,
          "fixture history must produce a lookup match");
  Require(!audit::AuditLookupIndex<std::int32_t>(sound, committed, probe).has_value(),
          "sound index must pass the audit");

  // Fault injection: a broken rollback indexes ONE rejected draft token
  // (999) as if it had committed. The audit's checks must catch it.
  Lookup corrupted;
  corrupted.BeginRequest();
  corrupted.Extend(committed);
  std::vector<std::int32_t> leaked = committed;
  leaked.push_back(999);  // the rejected draft, wrongly indexed
  corrupted.Extend(leaked);
  Require(corrupted.IndexedTokens() == committed.size() + 1,
          "fault injection must actually corrupt the index");
  const auto caught = audit::AuditLookupIndex<std::int32_t>(corrupted, committed, probe);
  Require(caught.has_value(), "audit must catch the corrupted index");
  Require(caught->find("uncommitted") != std::string::npos,
          "audit report names the uncommitted-token leak");
}

}  // namespace

int main() {
  return gemma4_test::Run([] {
    CheckTable();
    CheckTableFaultInjection();
    CheckLookupIndex();
    std::cout << "ROLLBACK AUDIT GATE PASS\n";
  });
}
