#ifndef GUFO_MEM_PROMISE_CAP_GUARD_HPP_
#define GUFO_MEM_PROMISE_CAP_GUARD_HPP_

#include <cstddef>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

#include "src/mem/ledger.hpp"

namespace gufo::mem {

/// Environment variable that carries the state budget for engine-direct
/// consumers (ctest binaries, benches, probes, resident-direct hosts):
/// a bare decimal byte count, read once at guard-install time. There is
/// no configuration file in this codebase (see src/cli/model_env.hpp),
/// and no default budget anywhere in code: absence means no budget.
inline constexpr std::string_view kStateBudgetEnv =
    "GUFO_STATE_BUDGET_BYTES";

/// Parses a configured state budget: a bare decimal byte count and
/// nothing else (no sign, no suffix, no whitespace), in the house style
/// of src/cli/model_env.hpp -- malformed is a named error, never a
/// silent fallback. Zero is an error, not a budget: at the ledger layer
/// zero already means "uncapped", so a configured zero would silently
/// mean the opposite of what the operator wrote. On failure returns
/// std::nullopt and, when `error` is non-null, fills it with a message
/// naming the offending value. `source` names the channel the value
/// came from (a variable or flag name) and is named in the error too.
[[nodiscard]] inline std::optional<std::size_t> ParseStateBudgetBytes(
    std::string_view value, std::string_view source,
    std::string* error) noexcept {
  const auto fail = [&](const char* reason) -> std::optional<std::size_t> {
    if (error != nullptr) {
      // Filling the error string can allocate; a failure to report must
      // never throw out of the parse (S3): swallow allocation failure and
      // still return the failure verdict with the error left untouched.
      try {
        *error = std::string(source) + " is set to '" + std::string(value) +
                 "' but " + reason +
                 ": the state budget must be a positive bare byte count";
      } catch (...) {
      }
    }
    return std::nullopt;
  };
  if (value.empty()) {
    return fail("it is empty");
  }
  std::size_t parsed = 0;
  for (const char c : value) {
    if (c < '0' || c > '9') {
      return fail("it is not a bare byte count");
    }
    const std::size_t digit = static_cast<std::size_t>(c - '0');
    if (parsed > (std::numeric_limits<std::size_t>::max() - digit) / 10) {
      return fail("it overflows a byte count");
    }
    parsed = parsed * 10 + digit;
  }
  if (parsed == 0) {
    return fail("zero is not a budget (zero means uncapped)");
  }
  return parsed;
}

/// Reads the state budget from GUFO_STATE_BUDGET_BYTES, once. Returns
/// true with `budget` still std::nullopt when the variable is unset or
/// empty (no budget configured: the guard stays inert). Returns true
/// with a positive `budget` when the variable holds a bare byte count.
/// Returns false on a malformed or zero value, with `error` naming the
/// variable and its value -- no silent fallback, exactly the contract of
/// cli::ResolveEffectiveModelPath.
[[nodiscard]] inline bool StateBudgetFromEnv(
    std::optional<std::size_t>* budget, std::string* error) noexcept {
  if (budget == nullptr) {
    // A null out-pointer is a caller error, reported like any other
    // failure -- never dereferenced (S3).
    if (error != nullptr) {
      try {
        *error = "StateBudgetFromEnv called with a null budget pointer";
      } catch (...) {
      }
    }
    return false;
  }
  try {
    budget->reset();
    const char* value = std::getenv(kStateBudgetEnv.data());
    if (value == nullptr || *value == '\0') {
      return true;
    }
    const auto parsed =
        ParseStateBudgetBytes(value, kStateBudgetEnv, error);
    if (!parsed.has_value()) {
      return false;
    }
    *budget = *parsed;
    return true;
  } catch (...) {
    return false;
  }
}

/// Serialises PromiseCapGuard install/release across every guard in the
/// process (S1). The ledger's cap is two separate relaxed atomic ops
/// (load in PromiseCap(), store in SetPromiseCap()) with no CAS-claim, so
/// the check-and-set in Install() and the verify-and-clear in Release()
/// are only atomic as a pair under this lock. The mutex lives here, in
/// the guard header -- the ledger itself is deliberately unchanged. A
/// function-local static in an inline function is a single process-wide
/// instance, and its construction is thread-safe.
inline std::mutex& PromiseCapGuardMutex() noexcept {
  static std::mutex mutex;
  return mutex;
}

/// RAII promise-cap guard for consumers that do not go through the
/// serve runner (engine-direct tests, benches, probes, resident-direct
/// hosts). While it lives, StateAccount charges against the process
/// ledger fail honestly once the charged total would pass the budget;
/// on destruction the cap is removed (SetPromiseCap(0)) -- but only if
/// this guard installed it. The sibling of serve's SharedStateCap
/// (src/cli/serve/text_model_runner.cpp), with two deliberate
/// differences: it never throws (heterogeneous consumers report the
/// Status through their own error channel), and it never overwrites a
/// cap that is already installed (serve's, or another guard's).
///
/// Lifetime rule, mirroring SharedStateCap: declare the guard before
/// the model and destroy it after the last session is gone, so the cap
/// exists from before any session can charge until after they are gone.
///
/// Header-only, like the ledger's cap code itself (ledger.hpp): a
/// consumer needs no extra link unit, and tests/mem's boundary (no
/// serving, model or HIP code) is preserved. The guard logs nothing --
/// logging is the install site's job, in its own idiom.
class PromiseCapGuard {
 public:
  /// Outcome of Install(), reported without exceptions.
  enum class Status {
    /// Budget was positive and no cap was present; cap installed.
    kInstalled,
    /// No budget configured (zero/absent): guard is inert and the
    /// ledger was never touched.
    kNoBudget,
    /// A cap (serve's or another guard's) is already installed: this
    /// guard stood down and did not overwrite it. Its destructor will
    /// not remove that cap either.
    kAlreadyCapped,
  };

  PromiseCapGuard() noexcept = default;

  /// Constructs and installs in one step; exactly Install(budget_bytes).
  explicit PromiseCapGuard(std::size_t budget_bytes) noexcept {
    (void)Install(budget_bytes);
  }

  ~PromiseCapGuard() noexcept { Release(); }

  PromiseCapGuard(const PromiseCapGuard&) = delete;
  PromiseCapGuard& operator=(const PromiseCapGuard&) = delete;
  PromiseCapGuard(PromiseCapGuard&&) = delete;
  PromiseCapGuard& operator=(PromiseCapGuard&&) = delete;

  /// Installs `budget_bytes` as the process ledger's promise cap.
  /// `budget_bytes == 0` means "no budget configured" and is kNoBudget,
  /// NOT an infinite-but-installed cap: the guard makes no ledger call
  /// at all in that case. If a cap installed by ANOTHER owner is already
  /// present, returns kAlreadyCapped and changes nothing. A second
  /// Install() on THIS guard while it is live is a no-op that returns
  /// the guard's current status (kInstalled): it neither rewrites the
  /// status record nor touches the ledger (S4). The check-and-set is
  /// serialised process-wide under PromiseCapGuardMutex(), so two
  /// concurrent installs cannot both observe an empty cap and overwrite
  /// each other (S1). Never throws.
  Status Install(std::size_t budget_bytes) noexcept {
    try {
      const std::lock_guard<std::mutex> lock(PromiseCapGuardMutex());
      if (installed_) {
        return status_;
      }
      budget_bytes_ = budget_bytes;
      if (budget_bytes == 0) {
        status_ = Status::kNoBudget;
        return status_;
      }
      auto& ledger = StateLedger::Process();
      if (ledger.PromiseCap() != 0) {
        status_ = Status::kAlreadyCapped;
        return status_;
      }
      ledger.SetPromiseCap(budget_bytes);
      installed_ = true;
      status_ = Status::kInstalled;
      return status_;
    } catch (...) {
      return status_;
    }
  }

  /// Reads the budget from GUFO_STATE_BUDGET_BYTES once and installs
  /// it. Returns false only on a malformed/zero configured value, with
  /// `error` naming the variable and its value; `status` (when
  /// non-null) then keeps its previous value. An unset/empty variable
  /// is not an error: returns true with status kNoBudget.
  bool InstallFromEnv(std::string* error, Status* status) noexcept {
    try {
      std::optional<std::size_t> budget;
      if (!StateBudgetFromEnv(&budget, error)) {
        return false;
      }
      const Status result =
          Install(budget.has_value() ? *budget : std::size_t{0});
      if (status != nullptr) {
        *status = result;
      }
      return true;
    } catch (...) {
      // No exception may escape a guard entry point (S3). Report the
      // failure as no-budget through both status channels; filling the
      // error string is itself attempted under a catch, since the
      // assignment can allocate.
      status_ = Status::kNoBudget;
      if (status != nullptr) {
        *status = Status::kNoBudget;
      }
      if (error != nullptr) {
        try {
          *error = "InstallFromEnv failed unexpectedly";
        } catch (...) {
        }
      }
      return false;
    }
  }

  /// Removes the cap early, but only if this guard installed it AND the
  /// installed cap is still this guard's budget. Verify-and-clear runs
  /// under the same process-wide lock as Install()'s check-and-set, so
  /// the pair is atomic (S1). If the cap's current value differs from
  /// this guard's budget, someone else has replaced it: the guard
  /// stands down, leaves that cap untouched, and records the stand-down
  /// as kAlreadyCapped in status() (S2). Idempotent; the destructor
  /// calls it. Never throws.
  void Release() noexcept {
    try {
      const std::lock_guard<std::mutex> lock(PromiseCapGuardMutex());
      if (!installed_) {
        return;
      }
      installed_ = false;
      auto& ledger = StateLedger::Process();
      const std::size_t current_cap = ledger.PromiseCap();
      if (current_cap == budget_bytes_) {
        ledger.SetPromiseCap(0);
      } else if (current_cap != 0) {
        status_ = Status::kAlreadyCapped;
      }
    } catch (...) {
    }
  }

  [[nodiscard]] Status status() const noexcept { return status_; }
  [[nodiscard]] bool active() const noexcept { return installed_; }
  /// The budget passed to Install() (0 when none was).
  [[nodiscard]] std::size_t budget_bytes() const noexcept {
    return budget_bytes_;
  }

 private:
  std::size_t budget_bytes_{0};
  Status status_{Status::kNoBudget};
  bool installed_{false};
};

}  // namespace gufo::mem

#endif  // GUFO_MEM_PROMISE_CAP_GUARD_HPP_
